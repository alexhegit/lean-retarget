"""Tests for backend-independent RobotKinematicReference contracts."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from leanretarget.contracts import (
    KinematicComponentDiagnostics,
    KinematicRetargetingProvenance,
    ObjectTrajectory,
    RobotAssetEntry,
    RobotAssetRepresentation,
    RobotComponentSpec,
    RobotComponentTrajectory,
    RobotKinematicReference,
)


def _pose(frame_count: int) -> np.ndarray:
    """Create one identity pose track."""
    pose = np.zeros((frame_count, 7), dtype=np.float64)
    pose[:, 3] = 1.0
    return pose


def _reference() -> RobotKinematicReference:
    """Create one valid named robot reference."""
    frame_count = 3
    return RobotKinematicReference(
        schema_version="2",
        reference_id="reference",
        source_postprocessed_demo_id="postprocessed",
        source_artifact_fingerprint="overlay-fingerprint",
        timestamps=np.asarray([0.0, 0.1, 0.2]),
        robot_id="robot",
        robot_asset_fingerprint="robot-fingerprint",
        components={
            "right_hand": RobotComponentTrajectory(
                joint_names=("finger_joint",),
                joint_units=("rad",),
                q=np.zeros((frame_count, 1)),
                root_pose=_pose(frame_count),
            )
        },
        diagnostics={
            "right_hand": KinematicComponentDiagnostics(
                landmark_names=("index_tip",),
                wrist_position_error_m=np.zeros(frame_count),
                wrist_orientation_error_rad=np.zeros(frame_count),
                landmark_position_error_m=np.zeros((frame_count, 1)),
                joint_limit_margin=np.ones((frame_count, 1)),
                solver_success=np.ones(frame_count, dtype=np.bool_),
            )
        },
        objects={
            "box": ObjectTrajectory(
                asset_id="box",
                root_pose=_pose(frame_count),
                joint_names=(),
                q=np.empty((frame_count, 0)),
            )
        },
        provenance=KinematicRetargetingProvenance(
            retargeter="test", retargeter_version="1"
        ),
    )


def test_robot_asset_representation_resolves_entries_and_native_link_mapping() -> None:
    """Keep component entry selection and native link naming explicit."""
    entry = RobotAssetEntry(
        entry_id="right_hand",
        package_entry_path=Path("robot/right.urdf"),
        model_path=Path("/resolved/right.urdf"),
    )
    representation = RobotAssetRepresentation(
        representation_id="urdf",
        version="1",
        format_family="urdf",
        package="test.assets",
        package_entry_path=entry.package_entry_path,
        model_path=entry.model_path,
        dependency_closure_fingerprint="closure",
        representation_fingerprint="representation",
        consumers=("evaluation",),
        semantics={
            "frame": "robot_base",
            "length_unit": "m",
            "angle_unit": "rad",
            "quaternion_convention": "wxyz",
            "joint_names": ["right_finger"],
            "link_names": ["right_palm"],
            "canonical_link_mapping": {"right_wrist_site": "right_palm"},
        },
        entries={"right_hand": entry},
        default_entry="right_hand",
    )

    assert representation.resolve_entry() is entry
    assert representation.resolve_entry("right_hand") is entry
    with pytest.raises(ValueError, match="has no entry 'left_hand'"):
        representation.resolve_entry("left_hand")
    with pytest.raises(ValueError, match="must be declared in link_names"):
        replace(
            representation,
            semantics={
                **representation.semantics,
                "canonical_link_mapping": {"right_wrist_site": "missing_palm"},
            },
        )


def test_robot_component_poses_name_its_own_joints() -> None:
    component = RobotComponentSpec(
        hand_side="right",
        joint_names=("wrist", "finger"),
        joint_units=("rad", "rad"),
        wrist_site="palm_site",
        landmark_sites={"index_tip": "index_site"},
        finger_joint_groups={"index": ("finger",)},
        open_joint_positions=(None, 0.0),
        rest_joint_positions={"finger": 0.15},
    )
    with pytest.raises(ValueError, match="declared component joints"):
        replace(component, rest_joint_positions={"unknown": 0.1})
    with pytest.raises(ValueError, match="align with joint_names"):
        replace(component, open_joint_positions=(0.0,))


@pytest.mark.parametrize("overrides", [
    {"unknown": {"lower": 0.0}},
    {"finger": {"lower": None, "upper": None}},
    {"finger": {"minimum": 0.0}},
    {"finger": {"lower": float("nan")}},
    {"finger": {"lower": 0.0, "upper": 0.0}},
])
def test_robot_component_rejects_invalid_joint_limit_overrides(overrides: dict) -> None:
    """Reject malformed or contradictory position bounds at the component boundary."""
    with pytest.raises(ValueError, match="joint_limit_overrides"):
        RobotComponentSpec(
            hand_side="right", joint_names=("finger",), joint_units=("rad",),
            wrist_site="palm", landmark_sites={"index_tip": "tip"},
            finger_joint_groups={"index": ("finger",)}, joint_limit_overrides=overrides,
        )


def test_reference_rejects_opaque_or_inconsistent_component_tracks() -> None:
    """Verify component arrays remain aligned to timestamps and named semantics."""
    valid = _reference()
    empty_component = RobotComponentTrajectory(
        joint_names=(), joint_units=(), q=np.empty((3, 0))
    )
    with pytest.raises(ValueError, match="named joints or a root pose"):
        replace(
            valid,
            components={"empty": empty_component},
            diagnostics={
                "empty": KinematicComponentDiagnostics(
                    landmark_names=("index_tip",),
                    wrist_position_error_m=np.zeros(3),
                    wrist_orientation_error_rad=np.zeros(3),
                    landmark_position_error_m=np.zeros((3, 1)),
                    joint_limit_margin=np.empty((3, 0)),
                    solver_success=np.ones(3, dtype=np.bool_),
                )
            },
        )

    root_pose = valid.components["right_hand"].root_pose
    assert root_pose is not None
    invalid_quaternion = root_pose.copy()
    invalid_quaternion[:, 3:] = 0.0
    with pytest.raises(ValueError, match="quaternions"):
        replace(
            valid,
            components={
                "right_hand": replace(
                    valid.components["right_hand"], root_pose=invalid_quaternion
                )
            },
        )

    with pytest.raises(ValueError, match="preserve at least one object"):
        replace(valid, objects={})


def test_pose_joint_takes_seven_position_and_six_velocity_columns() -> None:
    pose = np.tile([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], (3, 1))
    component = RobotComponentTrajectory(
        joint_names=("wrist", "finger"),
        joint_units=("pose_wxyz", "rad"),
        q=np.column_stack([pose, np.zeros(3)]),
        dq=np.zeros((3, 7)),
    )
    component.validate(3, "hand")
    with pytest.raises(ValueError, match="dq must have shape"):
        replace(component, dq=np.zeros((3, 8))).validate(3, "hand")
    with pytest.raises(ValueError, match="pose quaternions must be unit"):
        replace(component, q=np.column_stack([2 * pose, np.zeros(3)])).validate(3, "hand")
    # A pose joint has no limits: the margin covers the scalar joints only.
    diagnostics = KinematicComponentDiagnostics(
        landmark_names=("index_tip",),
        wrist_position_error_m=np.zeros(3),
        wrist_orientation_error_rad=np.zeros(3),
        landmark_position_error_m=np.zeros((3, 1)),
        joint_limit_margin=np.zeros((3, 1)),
        solver_success=np.ones(3, dtype=np.bool_),
    )
    valid = _reference()
    replace(valid, components={"hand": component}, diagnostics={"hand": diagnostics})
