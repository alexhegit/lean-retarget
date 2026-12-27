"""Lean IK keeps a hand the task does not use parked in the reference, without diagnostics."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from leanretarget.artifacts import (
    HumanDemoArtifactWriter,
    PostprocessedHumanDemoArtifactWriter,
    RobotKinematicReferenceArtifactWriter,
    load_human_demo_artifact,
    load_robot_kinematic_reference_artifact,
)
from leanretarget.contracts import (
    ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION,
    KinematicComponentDiagnostics,
    KinematicRetargetingProvenance,
    RobotComponentTrajectory,
    RobotKinematicReference,
)
from leanretarget.contracts.reference import POSE_UNIT
from leanretarget.kinematic_retarget.lean_ik.retargeter import LeanIkRetargeter
from leanretarget.kinematic_retarget.robot_assets import build_configured_robot_asset
from tests.artifacts.test_postprocessed_human_demo_artifact import (
    _canonical,
    _postprocessed,
    _source_fingerprint,
)
from tests.fixtures.h2r import suite_robot_config


def test_single_hand_reference_parks_the_other_hand(tmp_path, monkeypatch):
    asset = build_configured_robot_asset(suite_robot_config("vw_free_sharpa_wave"))
    root = tmp_path / "data"
    demo, assets = _canonical()
    canonical_path = HumanDemoArtifactWriter(root).write(demo, assets)
    overlay = _postprocessed(
        load_human_demo_artifact(canonical_path).demo, _source_fingerprint(canonical_path)
    )
    source_path = PostprocessedHumanDemoArtifactWriter(root).write(overlay, canonical_path)
    source = json.loads((source_path / "manifest.json").read_text(encoding="utf-8"))
    frames = demo.timestamps.size
    right = asset.components["right_hand"]
    assert right.joint_units[0] == POSE_UNIT
    scalars = len(right.joint_units) - 1
    q = np.zeros((frames, 7 + scalars))
    q[:, 3] = 1.0
    # The solved hand, as the solver returns it for a right-hand task.
    solved = RobotKinematicReference(
        schema_version=ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION,
        reference_id="right-only",
        source_postprocessed_demo_id=overlay.postprocessed_demo_id,
        source_artifact_fingerprint=source["artifact_fingerprint"],
        timestamps=demo.timestamps,
        robot_id=asset.robot_id,
        robot_asset_fingerprint=asset.asset_fingerprint,
        components={"right_hand": RobotComponentTrajectory(
            joint_names=right.joint_names, joint_units=right.joint_units, q=q,
            dq=np.zeros((frames, 6 + scalars)), validity=np.ones(frames, dtype=np.bool_),
        )},
        objects=dict(demo.objects),
        diagnostics={"right_hand": KinematicComponentDiagnostics(
            landmark_names=("thumb_tip",),
            wrist_position_error_m=np.zeros(frames),
            wrist_orientation_error_rad=np.zeros(frames),
            landmark_position_error_m=np.zeros((frames, 1)),
            joint_limit_margin=np.ones((frames, scalars)),
            solver_success=np.ones(frames, dtype=np.bool_),
        )},
        provenance=KinematicRetargetingProvenance(retargeter="lean_ik", retargeter_version="4"),
    )
    monkeypatch.setattr(LeanIkRetargeter, "_solve_task_hands", lambda self, request: solved)

    reference = LeanIkRetargeter(None).retarget(SimpleNamespace(robot_asset=asset))

    assert set(reference.components) == set(asset.components)
    assert set(reference.diagnostics) == {"right_hand"}
    left = reference.components["left_hand"]
    parking = asset.configuration["parking_pose"]["left"]
    np.testing.assert_array_equal(left.q[:, :7], np.tile(parking["left_wrist_joint"], (frames, 1)))
    np.testing.assert_array_equal(left.q[:, 7:], 0.0)
    np.testing.assert_array_equal(left.dq, 0.0)
    assert reference.component_validity("left_hand").all()

    output = RobotKinematicReferenceArtifactWriter(root).write(reference, source_path)
    loaded = load_robot_kinematic_reference_artifact(output).reference
    assert set(loaded.components) == set(asset.components)
    assert set(loaded.diagnostics) == {"right_hand"}
    np.testing.assert_array_equal(loaded.components["left_hand"].q, left.q)


def test_parking_pose_must_cover_every_joint_of_its_hand():
    config = suite_robot_config("vw_free_sharpa_wave")
    joint, _ = config["parking_pose"]["left"].popitem()
    with pytest.raises(ValueError, match=rf"missing=\['{joint}'\]"):
        build_configured_robot_asset(config)


def test_whole_body_solver_rejects_single_hand_tasks():
    from leanretarget.kinematic_retarget.lean_ik.scene import solve_whole_body

    with pytest.raises(NotImplementedError, match="single-hand"):
        solve_whole_body(None, None, (object(),), (), {})
