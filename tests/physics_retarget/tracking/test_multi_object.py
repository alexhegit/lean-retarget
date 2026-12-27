"""Independent rigid objects retain their identity through training and deployment."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from leanretarget.h2r.evaluation import H2rStateAdapter
from leanretarget.physics_retarget.tracking.terms.reward import RewardExtensions, RewardParameters
from leanretarget.physics_retarget.tracking.terms.tensor_observation import NativeObservationBuffer
from leanretarget.physics_retarget.tracking.terms.tensor_reward import compute_tracking_reward
from leanretarget.physics_retarget.tracking.terms.termination import termination_masks


def test_second_object_failure_is_not_hidden_by_first_object():
    points = torch.zeros(1, 30, 3)
    points[:, 20:, 0] = 0.08
    angles = torch.tensor([[0.0, 0.4]])
    velocity = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    weights = {
        name: 0.0
        for name in (
            "object_keypoint",
            "object_linear_velocity",
            "object_angular_velocity",
            "action_l2",
            "action_out_of_bounds",
            "constant_baseline",
        )
    }
    weights.update(object_keypoint=1.0, object_linear_velocity=1.0, object_angular_velocity=1.0)
    params = RewardParameters()
    extension = RewardExtensions(object_orientation_weight=1.0)
    reward = compute_tracking_reward(
        keypoint_residuals=points,
        object_point_counts=(20, 10),
        object_part_counts=(1, 1),
        object_linear_velocity_error=velocity,
        object_angular_velocity_error=velocity,
        object_joint_error_rad=torch.empty(1, 0),
        object_orientation_error_rad=angles,
        raw_action=torch.zeros(1, 2),
        failed=torch.zeros(1, dtype=torch.bool),
        weights=weights,
        parameters=params,
        reward_extensions=extension,
    )
    torch.testing.assert_close(
        reward.object_keypoint,
        (1 + torch.exp(torch.tensor([-0.08 / params.object_keypoint_scale_m]))) / 2,
    )
    torch.testing.assert_close(
        reward.object_orientation,
        (1 + torch.exp(-angles[:, 1] / extension.object_orientation_scale_rad)) / 2,
    )
    assert reward.object_linear_velocity.shape == (1,)
    masks = termination_masks(
        episode_steps=torch.zeros(1),
        max_episode_steps=10,
        keypoint_residuals=points,
        object_point_counts=(20, 10),
        object_orientation_error_rad=angles,
        demo_end=torch.zeros(1, dtype=torch.bool),
        object_joint_error_rad=torch.empty(1, 0),
        object_deviation_threshold=0.05,
    )
    assert masks["object_deviation"].item()
    assert not masks["object_joint"].item()


@pytest.mark.parametrize("joint_count", [0, 1])
def test_multi_object_history_noise_lag_and_partial_reset(joint_count):
    buf = NativeObservationBuffer(
        num_envs=2,
        wrist_indices=[0],
        hand_indices=[1],
        noise_enabled=True,
        object_pos_scale=0.01,
        object_joint_scale=0.0,
        object_orientation_scale=0.01,
        robot_joint_scales=np.zeros(2),
        lag_enabled=True,
        lag_range=(0.5, 0.5),
        rng=torch.Generator().manual_seed(7),
        object_count=2,
        object_joint_count=joint_count,
    )
    initial = dict(
        object_pos=torch.zeros(2, 2, 3),
        object_quat=torch.tensor([1.0, 0, 0, 0]).expand(2, 2, 4),
        object_joint=torch.zeros(2, joint_count),
        robot_q=torch.zeros(2, 2),
    )
    buf.reset(torch.arange(2), **initial)
    current = {**initial, "object_pos": initial["object_pos"].clone()}
    current["object_pos"][:, 1, 0] = 0.2
    buf.update(**current)
    assert buf.actor_object_history.shape == (2, 2, 18 + joint_count)
    assert torch.isfinite(buf.actor_object_history).all()
    assert buf.critic_object_history[0, -1, 9] == 0.2
    saved = buf.actor_object_history[1].clone()
    buf.reset(torch.tensor([0]), **initial)
    torch.testing.assert_close(buf.actor_object_history[1], saved)


@pytest.mark.parametrize("hinge", [False, True])
def test_h2r_adapter_reads_both_roots_in_program_order(tmp_path, hinge):
    manifest = tmp_path / "scene.json"
    manifest.write_text(
        json.dumps(
            {
                "objects": {
                    "cup": {
                        "root_body": "cup_body", "root_part": "cup",
                        "joints": {"hinge": "cup_hinge"} if hinge else {},
                    },
                    "bottle": {"root_body": "bottle_body", "root_part": "bottle", "joints": {}},
                }
            }
        )
    )
    program = SimpleNamespace(
        scene_manifest=manifest,
        robot_joint_names=("joint",),
        robot_joint_units=("rad",),
        parked_joint_names=(),
        parked_joint_units=(),
        object_root_bodies=("cup_body", "bottle_body"),
        object_joint_names=("cup_hinge",) if hinge else (),
        wrist_body_names=("wrist",),
        wrist_local_pose=np.array([[0.0, 0, 0, 1, 0, 0, 0]]),
    )
    hello = dict(
        joint_names=["joint"],
        joint_units=["rad"],
        object={
            # The hinged cup has a fixed root: it is announced as a part, not as a free root.
            "roots": {"bottle": {"body": "b"}, **({} if hinge else {"cup": {"body": "c"}})},
            "parts": {"bottle": "b", "cup": "c"},
            "joints": {"hinge": "eval_hinge"} if hinge else {},
        },
        environment={"table": {}, "plate": {}, "scale": {}},
        observation={"bodies": ["wrist", "c", "b"], "quaternion": "wxyz"},
    )
    adapter = H2rStateAdapter(hello, program)
    pose = [0.0, 0, 0, 1, 0, 0, 0]
    frame = dict(
        bodies={"wrist": pose, "c": pose, "b": [2.0, *pose[1:]]},
        object_q=[0.2] if hinge else [],
        robot_q=[0.3],
    )
    state = adapter.read(frame)
    assert state["object_pos"].shape == (1, 2, 3)
    assert state["object_pos"][0, 1, 0] == 2.0
    assert state["object_joint"].shape == (1, int(hinge))
    if hinge:
        assert state["object_joint"].item() == pytest.approx(0.2)
    hello["environment"]["far_obstacle"] = {}
    other = H2rStateAdapter(hello, program).read(frame)
    for key in state:
        np.testing.assert_array_equal(state[key], other[key])
    assert set(adapter.required_bodies) == {"c", "b"}
