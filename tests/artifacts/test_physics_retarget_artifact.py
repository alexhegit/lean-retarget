"""Tests for immutable physics-retarget artifacts and source lineage."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from leanretarget.artifacts import (
    HumanDemoArtifactWriter,
    PhysicsRetargetArtifactWriter,
    PostprocessedHumanDemoArtifactWriter,
    RobotKinematicReferenceArtifactWriter,
    load_human_demo_artifact,
    load_physics_retarget_artifact,
    load_robot_kinematic_reference_artifact,
)
from leanretarget.contracts import (
    ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION,
    ControllerCompatibility,
    FeedforwardController,
    KinematicComponentDiagnostics,
    KinematicRetargetingProvenance,
    PhysicsRetargetProduct,
    PhysicsRetargetProvenance,
    PhysicsTrajectory,
    PolicyController,
    PolicySpec,
    RigidObjectTrajectory,
    RobotComponentTrajectory,
    RobotKinematicReference,
)
from tests.artifacts.test_postprocessed_human_demo_artifact import (
    _canonical,
    _postprocessed,
    _source_fingerprint,
)


def _reference_artifact(root: Path) -> Path:
    """Create a complete canonical-to-reference source lineage."""
    demo, assets = _canonical()
    canonical_path = HumanDemoArtifactWriter(root).write(demo, assets)
    loaded_demo = load_human_demo_artifact(canonical_path)
    postprocessed = _postprocessed(loaded_demo.demo, _source_fingerprint(canonical_path))
    postprocessed_path = PostprocessedHumanDemoArtifactWriter(root).write(
        postprocessed, canonical_path
    )
    postprocessed_manifest = json.loads(
        (postprocessed_path / "manifest.json").read_text(encoding="utf-8")
    )
    frame_count = demo.timestamps.size
    reference = RobotKinematicReference(
        schema_version=ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION,
        reference_id="reference",
        source_postprocessed_demo_id=postprocessed.postprocessed_demo_id,
        source_artifact_fingerprint=str(postprocessed_manifest["artifact_fingerprint"]),
        timestamps=demo.timestamps,
        robot_id="test_robot",
        robot_asset_fingerprint="robot-fingerprint",
        robot_representation_id="legacy_model_v1",
        robot_representation_fingerprint="robot-fingerprint",
        components={
            "right_hand": RobotComponentTrajectory(
                joint_names=("joint",),
                joint_units=("rad",),
                q=np.zeros((frame_count, 1)),
                dq=np.zeros((frame_count, 1)),
                validity=np.ones(frame_count, dtype=np.bool_),
            )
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
            )
        },
        provenance=KinematicRetargetingProvenance(
            retargeter="test_kinematic", retargeter_version="1"
        ),
    )
    return RobotKinematicReferenceArtifactWriter(root).write(reference, postprocessed_path)


def _product(reference_path: Path) -> PhysicsRetargetProduct:
    """Create one source-bound physics product."""
    manifest = json.loads((reference_path / "manifest.json").read_text(encoding="utf-8"))
    pose = np.zeros((3, 7), dtype=np.float64)
    pose[:, 3] = 1.0
    validity = np.ones(3, dtype=np.bool_)
    trajectory = PhysicsTrajectory(
        state_timestamps=np.asarray([0.0, 0.1, 0.2]),
        control_timestamps=np.asarray([0.0, 0.1]),
        action_names=("joint_position",),
        action_units=("rad",),
        action_ranges=np.asarray([[-1.0, 1.0]]),
        controls=np.asarray([[0.0], [0.1]]),
        components={
            "right_hand": RobotComponentTrajectory(
                joint_names=("joint",),
                joint_units=("rad",),
                q=np.asarray([[0.0], [0.0], [0.1]]),
                dq=np.zeros((3, 1)),
                validity=validity,
            )
        },
        objects={
            "box": RigidObjectTrajectory(
                root_pose=pose,
                free_joint_velocity=np.zeros((3, 6)),
                validity=validity,
            )
        },
    )
    reference = load_robot_kinematic_reference_artifact(reference_path).reference
    controller = FeedforwardController(
        compatibility=ControllerCompatibility(
            robot_id=reference.robot_id,
            robot_asset_fingerprint=reference.robot_asset_fingerprint,
            robot_representation_id=reference.robot_representation_id,
            robot_representation_fingerprint=reference.robot_representation_fingerprint,
            component_joint_names={
                name: item.joint_names for name, item in trajectory.components.items()
            },
            object_joint_names={name: item.joint_names for name, item in reference.objects.items()},
            control_dt_s=0.1,
            extras={
                "action_names": list(trajectory.action_names),
                "action_units": list(trajectory.action_units),
                "control_mode": trajectory.control_mode,
                "control_interpolation": trajectory.control_interpolation,
            },
        )
    )
    return PhysicsRetargetProduct(
        schema_version="1",
        product_id="test-result",
        source_reference_id="reference",
        source_artifact_fingerprint=str(manifest["artifact_fingerprint"]),
        trajectory=trajectory,
        controller=controller,
        provenance=PhysicsRetargetProvenance(
            method="test_mpc",
            method_family="mpc",
            method_version="1",
            upstream_commit="commit",
            backend="mjwarp",
            backend_version="test-runtime",
            device="cuda:1",
            scene_fingerprint="scene",
            seed=42,
            configuration={"composed": {"seed": 42}},
            compatibility={
                "robot_id": "test_robot",
                "initial_state": {"source": "robot_kinematic_reference", "frame_index": 0},
            },
        ),
        diagnostics={
            "scope": "planning_stage_diagnostic",
            "primary_metric": False,
            "reward": np.asarray([1.0, 2.0]),
            "termination": {
                "count": np.asarray([[0, 2]], dtype=np.int64),
                "final": np.asarray([False, True], dtype=np.bool_),
            },
            "events": [{"tick_index": 1, "recovered": True}],
        },
    )


def test_physics_artifact_round_trip_reuses_content_and_verifies_lineage(
    tmp_path: Path,
) -> None:
    """Verify arrays, diagnostics, parent identity, and deterministic reuse."""
    root = tmp_path / "data"
    reference_path = _reference_artifact(root)
    product = _product(reference_path)
    writer = PhysicsRetargetArtifactWriter(root)

    output = writer.write(product, reference_path)
    reused = writer.write(product, reference_path)
    loaded = load_physics_retarget_artifact(output)

    assert reused == output
    assert output.parent == (root / "physics_retarget/arctic_test/s01-box_use_01").resolve()
    assert output.name.split("-", 1)[1].startswith("test_mpc--test_robot--")
    assert loaded.source_path == reference_path
    assert loaded.product.source_reference_id == "reference"
    assert loaded.product.provenance.configuration["composed"] == {"seed": 42}
    np.testing.assert_array_equal(loaded.product.diagnostics["reward"], np.asarray([1.0, 2.0]))
    termination = loaded.product.diagnostics["termination"]
    assert isinstance(termination, Mapping)
    np.testing.assert_array_equal(termination["count"], np.asarray([[0, 2]], dtype=np.int64))
    np.testing.assert_array_equal(termination["final"], np.asarray([False, True]))
    assert loaded.product.diagnostics["events"] == [{"tick_index": 1, "recovered": True}]
    assert loaded.product.provenance.compatibility["initial_state"] == {
        "source": "robot_kinematic_reference",
        "frame_index": 0,
    }
    np.testing.assert_array_equal(
        loaded.product.trajectory.controls if loaded.product.trajectory is not None else None,
        product.trajectory.controls if product.trajectory is not None else None,
    )


def test_physics_artifact_rejects_tampered_trajectory(tmp_path: Path) -> None:
    """Verify file checksums reject modified planning trajectories."""
    root = tmp_path / "data"
    reference_path = _reference_artifact(root)
    output = PhysicsRetargetArtifactWriter(root).write(_product(reference_path), reference_path)
    trajectory_path = output / "traj/trajectory.npz"
    trajectory_path.write_bytes(trajectory_path.read_bytes() + b"tamper")

    with pytest.raises(ValueError, match="file checksum mismatch"):
        load_physics_retarget_artifact(output)


def _rebuilt_asset_bridge(*, source_fingerprint: str) -> dict[str, object]:
    """Build one passed fingerprint-bound representation bridge record."""
    core: dict[str, object] = {
        "bridge_id": "test_selected_frame_kinematic_v1",
        "schema_version": "1",
        "status": "passed",
        "source": {
            "representation_id": "legacy_model_v1",
            "representation_fingerprint": source_fingerprint,
        },
        "deployment": {
            "representation_id": "mjcf_scene_v1",
            "representation_fingerprint": "scene-representation-fingerprint",
        },
        "scene_manifest_sha256": "4" * 64,
        "selected_frame_checks": {"wrist": {"position_residual_m": 0.0}},
        "non_claims": ["dynamic_equivalence"],
    }
    payload = json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**core, "evidence_fingerprint": hashlib.sha256(payload.encode("utf-8")).hexdigest()}


def _policy_product(
    reference_path: Path, checkpoint: Path, **compatibility: object
) -> PhysicsRetargetProduct:
    """Create a product with an RL policy for a robot that may differ from the reference's."""
    checkpoint.write_bytes(b"policy-checkpoint")
    base = _product(reference_path)
    return replace(
        base,
        trajectory=None,
        provenance=replace(
            base.provenance, method="rl_tracking", method_family="rl", backend="unilab"
        ),
        controller=PolicyController(
            checkpoint_path=checkpoint,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            policy=PolicySpec(
                runtime="torchscript",
                network="rsl_rl_actor_critic",
                observation_names=("obs",),
                observation_shapes={"obs": (8,)},
                action_names=("right_hand/joint",),
                action_units=("normalized",),
                action_ranges=np.asarray([[-1.0, 1.0]]),
                action_semantics={"mode": "residual"},
                normalization={"actor": "empirical"},
            ),
            compatibility=ControllerCompatibility(**{
                "robot_id": "test_robot",
                "robot_asset_fingerprint": "robot-fingerprint",
                "component_joint_names": {"right_hand": ("joint",)},
                "object_joint_names": {"box": ()},
                "control_dt_s": 0.1,
                **compatibility,
            }),
        ),
    )


def _rebuilt_robot(source_fingerprint: str) -> dict[str, object]:
    """Describe a deployment robot that was rebuilt from the given source representation."""
    return {
        "robot_asset_fingerprint": "rebuilt-asset-fingerprint",
        "robot_representation_id": "mjcf_scene_v1",
        "robot_representation_fingerprint": "scene-representation-fingerprint",
        "source_robot_representation_id": "legacy_model_v1",
        "source_robot_representation_fingerprint": source_fingerprint,
        "representation_bridge": _rebuilt_asset_bridge(source_fingerprint=source_fingerprint),
        "representation_consumer_contract": {"planning_training": "mjcf_scene_v1"},
    }


@pytest.mark.parametrize("compatibility", [{}, _rebuilt_robot("robot-fingerprint")])
def test_policy_controller_is_saved_with_its_checkpoint(
    tmp_path: Path, compatibility: dict[str, object]
) -> None:
    """The robot is the one of the reference, or was rebuilt from it with a passed bridge."""
    root = tmp_path / "data"
    reference_path = _reference_artifact(root)
    product = _policy_product(reference_path, tmp_path / "worker.pth", **compatibility)

    output = PhysicsRetargetArtifactWriter(root).write(product, reference_path)
    loaded = load_physics_retarget_artifact(output).product

    assert loaded.trajectory is None
    assert isinstance(loaded.controller, PolicyController)
    assert loaded.controller.checkpoint_path == output / "controller/checkpoint.pth"
    assert loaded.controller.checkpoint_path.read_bytes() == b"policy-checkpoint"
    assert (
        loaded.controller.compatibility.robot_asset_fingerprint
        == product.controller.compatibility.robot_asset_fingerprint
    )


@pytest.mark.parametrize(("compatibility", "message"), [
    ({"robot_asset_fingerprint": "rebuilt-asset-fingerprint"},
     "robot asset fingerprint does not match source"),
    (_rebuilt_robot("other-reference-fingerprint"),
     "source robot representation does not match reference"),
])
def test_policy_for_another_robot_is_rejected(
    tmp_path: Path, compatibility: dict[str, object], message: str
) -> None:
    root = tmp_path / "data"
    reference_path = _reference_artifact(root)
    product = _policy_product(reference_path, tmp_path / "worker.pth", **compatibility)
    with pytest.raises(ValueError, match=message):
        PhysicsRetargetArtifactWriter(root).write(product, reference_path)
