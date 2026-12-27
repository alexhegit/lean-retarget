"""Row isolation must preserve live physics, legal poses and healthy samples."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from leanretarget.physics_retarget.tracking.backend.numerics import (
    NumericalStep,
    check_physics,
    finite_physics,
)
from tests.fixtures.sampling_task import FakeReader


def test_bad_physics_rows_use_independent_finite_poses():
    identity = torch.tensor([[1., 0., 0., 0.]]).repeat(4, 1)
    values = {
        "robot_q": torch.tensor([[0., 1., 0., 0., 0.]]).repeat(4, 1),
        "robot_dq": torch.zeros(4, 3),
        "object_root_pose": torch.tensor([[0., 0., 0., 1., 0., 0., 0.]]).repeat(4, 1),
        "track_pos_w_object": torch.zeros(4, 3),
        "track_quat_w_object": identity,
    }
    values["robot_dq"][0, 0] = float("inf")
    values["object_root_pose"][1, 3:] = 0
    values["track_quat_w_object"][2, 0] = float("nan")
    numerics = NumericalStep(4, "cpu")
    check_physics(numerics, values)
    assert numerics.bad.tolist() == [True, True, True, False]
    reader = FakeReader(values)
    clean = finite_physics(numerics, values, reader.fallback())
    for name in clean:
        assert torch.isfinite(clean[name]).all()
        torch.testing.assert_close(clean[name][3], values[name][3])
    assert torch.isinf(values["robot_dq"][0, 0])
    assert torch.isnan(values["track_quat_w_object"][2, 0])
    assert (clean["track_quat_w_object"][:, 0] == 1).all()
    assert (clean["object_root_pose"][:, 3] == 1).all()
    # Isolated rows fall back to the robot's default joint positions.
    assert not clean["robot_q"][:3].any() and clean["robot_q"][3, 1] == 1

    with pytest.raises(RuntimeError, match="test"):
        with reader.use_values(clean):
            assert reader.read() is clean
            assert all(torch.isfinite(value).all() for value in reader.body_pose(("object",)))
            raise RuntimeError("test")
    assert reader.values is values and not reader._using_values


def test_bad_mask_survives_cleaning_and_finite_overflow():
    numerics = NumericalStep(3, "cpu")
    residual = torch.tensor([[float("nan")], [0.], [2.]])
    cleaned = numerics.clean("residual", residual)
    numerics.check("cleaned", cleaned)
    total = torch.tensor([0., torch.finfo(torch.float32).max, 2.]) * 2
    assert numerics.clean("reward", total).tolist() == [0., 0., 4.]
    assert numerics.bad.tolist() == [True, True, False]
    with pytest.raises(ValueError, match="batch"):
        numerics.clean("wrong_shape", torch.zeros(2, 1))


def test_video_holds_bad_tile_and_keeps_healthy_frame():
    from leanretarget.physics_retarget.tracking.training.reference_video import ReferenceVideo

    video = ReferenceVideo.__new__(ReferenceVideo)
    raw = np.array([[np.nan, 0.], [4., 5.]])
    video.environment = SimpleNamespace(get_physics_state_snapshot=lambda: raw)
    video._last_physics_state = np.array([[1., 2.], [2., 3.]])
    video._bad_frame_rows = np.array([True, False])
    np.testing.assert_array_equal(video._frame_state(), [[1., 2.], [4., 5.]])
    assert np.isnan(raw[0, 0])
    raw[0] = [6., 7.]  # The next reset frame is real physics again.
    video._bad_frame_rows[:] = False
    np.testing.assert_array_equal(video._frame_state(), raw)


def test_update_restores_the_original_reader_and_publishes_the_bad_mask(sampling_task):
    task = sampling_task
    task._has_contact_sensors = False
    task._numerical_transition_total = task._numerical_bad_total = 0
    task._reset_nonfinite_count = 0
    reader = FakeReader({
        "robot_q": torch.tensor([[0., 1., 0., 0., 0.]]).repeat(4, 1),
        "robot_dq": torch.zeros(4, 3),
        "object_root_pose": torch.tensor([[1., 0., 0., 1., 0., 0., 0.]]).repeat(4, 1),
    })
    reader.values["robot_dq"][0, 0] = float("nan")
    raw = reader.values
    task._reader = reader
    state = SimpleNamespace(info={"log": {}})

    def update(state, numerics, timing):
        assert torch.isfinite(reader.values["robot_dq"]).all()
        return state

    task._update_tracking_state = update
    task._dump_numerical_failure = lambda *args: None
    result = task.update_state(state)
    assert reader.values is raw
    assert result.info["numerical_bad"].tolist() == [True, False, False, False]
