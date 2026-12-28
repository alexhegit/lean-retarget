"""Ignored rotation errors about an object axis, and sequences that start in motion."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

import leanretarget.h2r.evaluation as evaluation
import leanretarget.physics_retarget.tracking.reference as reference
from leanretarget.h2r.validation_metrics import ValidationMetrics
from leanretarget.physics_retarget.tracking.controller import TrackingController
from leanretarget.physics_retarget.tracking.terms.tensor_math import (
    quaternion_rotation_error,
    without_axis_rotation,
)
from leanretarget.physics_retarget.tracking.terms.tensor_observation import wrist_reference_twist
from tests.fixtures.rl_tracking_config import resolved_options

AXIS = (0.6, 0.0, 0.8)


def _poses(count=200):
    """Targets, and the same orientations tilted a little and turned far about the axis."""
    rng = np.random.default_rng(0)
    target = Rotation.random(count, random_state=1)
    tilted = target * Rotation.from_rotvec(rng.normal(0, 0.4, (count, 3)))
    turned = tilted * Rotation.from_rotvec(rng.uniform(-9, 9, count)[:, None] * AXIS)
    return target, tilted, turned


def _tensor(rotation):
    return torch.tensor(rotation.as_quat(scalar_first=True), dtype=torch.float32)


def _angle(first, second):
    return np.arccos(np.clip((first.apply(AXIS) * second.apply(AXIS)).sum(1), -1, 1))


def test_a_rotation_about_the_axis_is_invisible_and_the_tilt_remains():
    target, tilted, turned = _poses()
    axis = torch.tensor(AXIS)
    seen = without_axis_rotation(_tensor(turned), _tensor(target), axis)
    same = without_axis_rotation(_tensor(tilted), _tensor(target), axis)
    np.testing.assert_allclose((seen * same).sum(-1).abs(), 1, atol=1e-5)
    rotation = Rotation.from_quat(seen.numpy(), scalar_first=True)
    np.testing.assert_allclose(_angle(rotation, turned), 0, atol=2e-3)
    error = quaternion_rotation_error(seen, _tensor(target)).norm(dim=-1)
    np.testing.assert_allclose(error, _angle(turned, target), atol=1e-3)


def test_an_axis_that_points_the_other_way_stays_finite():
    target = Rotation.identity(1)
    opposite = Rotation.from_rotvec([[np.pi * 0.8, 0.0, -np.pi * 0.6]])
    seen = without_axis_rotation(_tensor(opposite), _tensor(target), torch.tensor(AXIS))
    np.testing.assert_allclose(seen.norm(dim=-1), 1, atol=1e-6)


def test_validation_scores_the_rotation_that_the_training_sees():
    target, _, turned = _poses(6)
    metrics = ValidationMetrics.__new__(ValidationMetrics)
    metrics.ignored_rotation_axis = AXIS
    metrics.rotation = target.as_matrix().reshape(3, 2, 3, 3)
    scored = metrics._without_axis_rotation(turned.as_matrix().reshape(3, 2, 3, 3))
    seen = without_axis_rotation(_tensor(turned), _tensor(target), torch.tensor(AXIS))
    expected = Rotation.from_quat(seen.numpy(), scalar_first=True).as_matrix()
    np.testing.assert_allclose(scored.reshape(-1, 3, 3), expected, atol=1e-5)


def test_the_deployed_controller_observes_the_state_as_in_training():
    target, _, turned = _poses(4)
    controller = TrackingController.__new__(TrackingController)
    pose = torch.cat((torch.zeros(4, 3), _tensor(target)), dim=-1)
    controller.reference = {"object_root_pose": pose}
    state = {"object_quat": _tensor(turned)[2:3].numpy(), "object_pos": np.zeros((1, 3))}
    controller.program = SimpleNamespace(ignored_rotation_axis=None)
    assert controller._observed(state, 2) is state
    controller.program.ignored_rotation_axis = AXIS
    expected = without_axis_rotation(
        _tensor(turned)[2:3], _tensor(target)[2:3], torch.tensor(AXIS)
    )
    np.testing.assert_array_equal(controller._observed(state, 2)["object_quat"], expected)


def test_a_moving_start_gives_the_first_frame_the_velocity_of_the_second():
    time = np.arange(4) / 10
    values = (time**2)[:, None]
    turn = Rotation.from_rotvec(time[:, None] * [0.0, 0.0, 2.0])
    poses = np.concatenate((values, 2 * values, values, turn.as_quat(scalar_first=True)), axis=1)
    for function, data in (
        (reference._timestamp_derivative, values), (reference._pose_twist, poses),
        (reference._pose_body_velocity, poses),
    ):
        rest, moving = function(data, time), function(data, time, True)
        assert not rest[0].any() and moving[0].any()
        np.testing.assert_array_equal(moving[0], rest[1])
        np.testing.assert_array_equal(moving[1:], rest[1:])
    wrist = torch.tensor(poses)
    moving = wrist_reference_twist(wrist, 10.0, demo_initial_velocity=True)
    torch.testing.assert_close(moving[0], wrist_reference_twist(wrist, 10.0)[1])


def test_reference_options_of_older_controllers_start_at_rest_and_ignore_nothing():
    options = reference.ReferenceOptions.from_mapping({"task_fps": 30.0})
    assert not options.demo_initial_velocity and options.ignored_rotation_axis is None
    options = reference.ReferenceOptions.from_mapping(
        {"task_fps": 30.0, "start_moving": True, "symmetry_axis": [0, 2, 0]}
    )
    assert options.demo_initial_velocity and options.ignored_rotation_axis == (0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="ignored rotation axis"):
        reference.ReferenceOptions.from_mapping({"task_fps": 30.0, "symmetry_axis": [0, 0, 0]})


def test_the_axis_counts_only_when_ignoring_is_enabled():
    key = "rl_train.task.reference.ignore_object_axis_rotation_error"

    def axis(*overrides):
        return resolved_options(*overrides)["task"]["reference"]["symmetry_axis"]

    assert axis() is None
    assert axis(f"{key}.axis=[0,1,0]") is None
    assert axis(f"{key}.enabled=true", f"{key}.axis=[0,1,0]") == [0, 1, 0]
    with pytest.raises(ValueError, match="needs an axis"):
        axis(f"{key}.enabled=true")


def test_the_initial_velocity_is_static_or_that_of_the_demonstration():
    def moving(*overrides):
        return resolved_options(*overrides)["task"]["reference"]["start_moving"]

    assert moving() is False
    assert moving("initial_velocity=static") is False
    assert moving("initial_velocity=demo") is True
    with pytest.raises(ValueError, match="static or demo"):
        moving("initial_velocity=true")


def test_h2r_evaluation_refuses_a_controller_that_starts_moving(monkeypatch):
    monkeypatch.setattr(evaluation, "read_context", lambda path: {"task_spec": "spec.json"})
    monkeypatch.setattr(
        evaluation, "load_task_program", lambda path: SimpleNamespace(demo_initial_velocity=True)
    )
    with pytest.raises(ValueError, match="at rest"):
        evaluation.load_deployment("context.json")
