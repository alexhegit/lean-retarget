import pytest
import torch

from leanretarget.physics_retarget.tracking.algos.flashsac.replay import (
    _install_reference_ingress,
)


def buffer():
    from unilab.rl.runtime.ipc.replay_buffer import ReplayBuffer

    return ReplayBuffer(
        capacity=8,
        obs_dim=2,
        action_dim=1,
        device="cpu",
        ingress_slot_rows=2,
        ingress_depth=2,
    )


def add_batch(replay_buffer, rows, reference_steps):
    replay_buffer._reference_pending_steps = reference_steps
    values = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)
    return replay_buffer.add_batch(
        values,
        torch.zeros(rows, 1),
        torch.zeros(rows),
        values,
        torch.zeros(rows),
        torch.zeros(rows),
    )


def test_reference_labels_follow_bounded_ingress_chunks():
    replay_buffer = buffer()
    _install_reference_ingress(replay_buffer, (0, 10))
    assert add_batch(replay_buffer, 3, torch.tensor([2, 4, 6]))
    torch.testing.assert_close(
        replay_buffer._reference_ingress_slots[0][:2], torch.tensor([2.0, 4.0])
    )
    assert replay_buffer._reference_ingress_slots[1][0].item() == 6
    assert type(replay_buffer).__module__ == (
        "leanretarget.physics_retarget.tracking.algos.flashsac.replay"
    )


def test_reference_labels_are_required_and_range_checked():
    replay_buffer = buffer()
    _install_reference_ingress(replay_buffer, (1, 5))
    with pytest.raises(ValueError, match="integer reference step"):
        add_batch(replay_buffer, 1, None)
    with pytest.raises(ValueError, match="integer reference step"):
        add_batch(replay_buffer, 2, torch.tensor([1]))
    with pytest.raises(RuntimeError, match="outside reference_step_range"):
        add_batch(replay_buffer, 1, torch.tensor([5]))
