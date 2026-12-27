"""Tests for physics-retarget trajectory contracts."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from leanretarget.contracts import (
    PhysicsTrajectory,
    RigidObjectTrajectory,
    RobotComponentTrajectory,
)


def _trajectory() -> PhysicsTrajectory:
    """Create one minimal valid physics trajectory."""
    pose = np.zeros((3, 7), dtype=np.float64)
    pose[:, 3] = 1.0
    validity = np.ones(3, dtype=np.bool_)
    return PhysicsTrajectory(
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


def test_physics_trajectory_rejects_bad_timeline_ranges_and_object_pose() -> None:
    """Verify boundary arrays fail before artifact persistence."""
    trajectory = _trajectory()
    with pytest.raises(ValueError, match="one more value"):
        replace(
            trajectory,
            state_timestamps=np.asarray([0.0, 0.1]),
        )
    with pytest.raises(ValueError, match="action_ranges"):
        replace(trajectory, action_ranges=np.asarray([[1.0, -1.0]]))

    bad_pose = trajectory.objects["box"].root_pose.copy()
    bad_pose[:, 3:] = 0.0
    with pytest.raises(ValueError, match="quaternions must be unit"):
        replace(
            trajectory,
            objects={
                "box": replace(trajectory.objects["box"], root_pose=bad_pose)
            },
        )
