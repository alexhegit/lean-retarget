"""Tests for robot kinematic reference artifact persistence."""

import json
from pathlib import Path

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
from tests.artifacts.test_postprocessed_human_demo_artifact import (
    _canonical,
    _postprocessed,
    _source_fingerprint,
)


def test_reference_round_trip_reuses_verified_postprocessed_object_tracks(
    tmp_path: Path,
) -> None:
    """Verify reference artifacts store robot arrays and source-bound object identity."""
    root = tmp_path / "data"
    demo, assets = _canonical()
    canonical_path = HumanDemoArtifactWriter(root).write(demo, assets)
    loaded_demo = load_human_demo_artifact(canonical_path)
    overlay = _postprocessed(loaded_demo.demo, _source_fingerprint(canonical_path))
    source_path = PostprocessedHumanDemoArtifactWriter(root).write(overlay, canonical_path)
    source_manifest = json.loads((source_path / "manifest.json").read_text(encoding="utf-8"))
    frame_count = demo.timestamps.shape[0]
    reference = RobotKinematicReference(
        schema_version=ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION,
        reference_id="reference",
        source_postprocessed_demo_id=overlay.postprocessed_demo_id,
        source_artifact_fingerprint=source_manifest["artifact_fingerprint"],
        timestamps=demo.timestamps,
        robot_id="test_robot",
        robot_asset_fingerprint="robot-fingerprint",
        robot_representation_id="urdf",
        robot_representation_fingerprint="drake-fingerprint",
        components={
            "right_hand": RobotComponentTrajectory(
                joint_names=("joint",),
                joint_units=("rad",),
                q=np.zeros((frame_count, 1)),
                dq=np.ones((frame_count, 1)),
                validity=np.ones(frame_count, dtype=np.bool_),
            ),
        },
        objects=dict(demo.objects),
        diagnostics={
            "right_hand": KinematicComponentDiagnostics(
                landmark_names=("thumb_tip",),
                wrist_position_error_m=np.zeros(frame_count),
                wrist_orientation_error_rad=np.zeros(frame_count),
                landmark_position_error_m=np.zeros((frame_count, 1)),
                joint_limit_margin=np.ones((frame_count, 1)),
                solver_success=np.ones(frame_count, dtype=np.bool_),
            ),
        },
        provenance=KinematicRetargetingProvenance(
            retargeter="test_kinematic",
            retargeter_version="1",
            configuration={
                "robot_configuration": {
                    "name": "test_robot",
                    "components": {"right_hand": {"wrist_site": "test_palm"}},
                }
            },
        ),
    )

    output = RobotKinematicReferenceArtifactWriter(root).write(reference, source_path)
    loaded = load_robot_kinematic_reference_artifact(output)
    rewritten = RobotKinematicReferenceArtifactWriter(root).write(loaded.reference, source_path)

    assert output.parent == (root / "kinematic_references/arctic_test/s01-box_use_01").resolve()
    assert output.name.split("-", 1)[1].startswith("test_kinematic--test_robot--")
    assert loaded.source_path == source_path
    assert loaded.source.path == source_path
    assert loaded.source.postprocessed is not None
    assert loaded.reference.objects["box"].asset_id == "box"
    assert loaded.reference.robot_representation_id == "urdf"
    assert loaded.reference.robot_representation_fingerprint == "drake-fingerprint"
    assert loaded.reference.provenance.configuration["robot_configuration"] == {
        "name": "test_robot",
        "components": {"right_hand": {"wrist_site": "test_palm"}},
    }
    assert rewritten == output
    np.testing.assert_array_equal(
        loaded.reference.components["right_hand"].dq,
        reference.components["right_hand"].dq,
    )
    assert not (output / "objects.npz").exists()

    path = output / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**manifest, "scene_validation": {"status": "passed"}}))
    with pytest.raises(ValueError, match="scene validation are no longer supported"):
        load_robot_kinematic_reference_artifact(output)
