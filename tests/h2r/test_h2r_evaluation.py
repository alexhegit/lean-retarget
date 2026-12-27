"""Checks of the evaluation client that need no evaluator: initial object state and targets."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from leanretarget.h2r.evaluation import _initial_object_error, _named_targets


def test_initial_object_error_measures_roots_and_joints_against_reference_frame_zero():
    quat = Rotation.from_rotvec([0.2, -0.1, 0.4]).as_quat(scalar_first=True)
    roots = np.array([[[0.1, 0.2, 1.0, *quat], [0.5, 0.0, 1.1, 1, 0, 0, 0]]] * 3)
    program = SimpleNamespace(object_root_pose=roots, object_q=np.array([[0.3]] * 3))
    state = {
        "object_pos": roots[0, :, :3].astype(np.float32)[None],
        "object_quat": -roots[0, :, 3:].astype(np.float32)[None],  # the same rotations
        "object_joint": np.array([[0.3]], dtype=np.float32),
    }
    distance, angle = _initial_object_error(program, state)
    assert distance < 1e-6 and angle < 1e-6
    state["object_pos"] = state["object_pos"] + np.float32([0.0, 0.0, 0.01])
    state["object_joint"] = np.array([[0.35]], dtype=np.float32)
    distance, angle = _initial_object_error(program, state)
    assert distance == pytest.approx(0.01, abs=1e-6) and angle == pytest.approx(0.05, abs=1e-6)


def test_named_targets_send_a_parked_hand_its_constant_parking_targets():
    # The controller drives the right hand; the left hand of the robot is parked.
    program = SimpleNamespace(
        robot_joint_names=("right_wrist", "right_finger"),
        robot_joint_units=("pose_wxyz", "rad"),
        parked_joint_names=("left_wrist", "left_finger"),
        parked_joint_units=("pose_wxyz", "rad"),
        parked_q=np.array([0, 0, 3, 1, 0, 0, 0, 0.0]),
    )
    row = np.array([0.1, 0.2, 0.9, 0, 0, 0, 2, 0.5])
    targets = _named_targets(program, row)
    assert targets == {
        "right_wrist": [0.1, 0.2, 0.9, 0.0, 0.0, 0.0, 1.0],
        "right_finger": 0.5,
        "left_wrist": [0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0],
        "left_finger": 0.0,
    }
