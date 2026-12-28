"""Shared arm-hand observation builder at reset and across independent policy execution."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from leanretarget.physics_retarget.tracking.controller import TrackingController
from leanretarget.physics_retarget.tracking.terms.control import target_low_pass
from leanretarget.physics_retarget.tracking.terms.joint_layout import JointLayout
from leanretarget.physics_retarget.tracking.terms.observation import observation_layout
from leanretarget.physics_retarget.tracking.terms.tensor_observation import (
    NativeObservationBuffer,
    build_joint_group_observation,
)

SHARED = ["object_state_history", "robot_joint_pos_history", "reference_robot_joint_pos",
          "reference_object_state", "current_action_base", "action_history", "phase"]


def _contract(**selection):
    config = OmegaConf.load(
        Path(__file__).resolve().parents[3] / "conf/stage/rl_train.yaml"
    ).rl_train.task.observation
    contract = OmegaConf.to_container(config, resolve=True)
    contract.update(selection)
    contract["layout"] = observation_layout(
        arm_count=1, hand_joint_count=1, fingertip_count=1,
        **{name: contract[name] for name in (
            "object_history_length", "robot_history_length", "reference_future_length",
            "action_history_length", "shared_terms", "actor_terms", "actor_action_history",
            "critic_action_history",
        )},
    )
    return contract


def _rollout(contract, *, target_limited=True, target_lpf_hz=None):
    """Step one buffer through the training builder and the deployment controller."""
    terms = {term["name"] for group in contract["layout"].values() for term in group["terms"]}
    buffer = NativeObservationBuffer(
        num_envs=1, wrist_indices=[0], hand_indices=[1],
        noise_enabled=False, object_pos_scale=0., object_joint_scale=0.,
        object_orientation_scale=0., robot_joint_scales=torch.zeros(2),
        lag_enabled=False, lag_range=(0., 2.), rng=torch.Generator().manual_seed(0),
        action_history_length=contract["action_history_length"],
        track_raw_actions="raw_action_history" in terms,
        track_action_base="action_base_history" in terms,
    )
    snapshot = dict(
        object_pos=torch.zeros(1, 3), object_quat=torch.tensor([[1., 0, 0, 0]]),
        object_joint=torch.zeros(1, 1), robot_q=torch.tensor([[0.05, -0.1]]),
    )
    ids = torch.tensor([0])
    buffer.reset(ids, **snapshot)
    scales = torch.tensor([0.2, 0.4])
    reference = dict(
        robot_q=torch.tensor([[0.8, 0.1], [0.9, 0.2], [0.7, 0.3]]),
        object_root_pose=torch.tensor([[0., 0, 0, 1, 0, 0, 0]]).repeat(3, 1),
        object_q=torch.zeros(3, 1),
    )
    program = SimpleNamespace(
        frame_count=3, observation_contract=contract,
        action_names=("arm", "hand"), action_scales=scales.numpy(), task_fps=30,
        robot_joint_names=("arm", "hand"),
        robot_joint_groups={"wrist": ("arm",), "hand": ("hand",)},
        action_contract={"target_lpf_hz": target_lpf_hz},
        **{key: value.numpy() for key, value in reference.items()},
    )
    program.action_base = lambda indices, **kw: (program.robot_q[indices], None)
    controller = TrackingController.__new__(TrackingController)
    controller.program, controller.buffer = program, buffer
    controller.reference, controller.action_scales = reference, scales
    controller.target_limited = target_limited
    controller.ctrl_range = np.array([[-1., 1.], [-1., 1.]])
    controller.fixed_root_pose = None
    controller.layout = JointLayout(("rad", "rad"))
    controller._target_lpf = target_low_pass(program, controller.layout)
    controller._previous_target = None
    seen = []
    raw = torch.tensor([[2., -0.5]])  # Raw history must survive action/target clipping.

    def actor(observation):
        seen.append(observation.clone())
        return raw

    controller.actor = actor

    def training(group, phase):
        index = torch.tensor([phase])
        return build_joint_group_observation(
            group, contract, buffer, reference, index, reference["robot_q"][index], scales, 3,
        )

    steps = []
    for phase in range(2):
        controller.observation_phase = phase
        steps.append({
            "obs": training("obs", phase), "critic": training("critic", phase),
            "targets": buffer.action_history.clone(),
        })
        controller.action(phase)
        torch.testing.assert_close(seen[-1], steps[-1]["obs"], rtol=0, atol=0)
        buffer.update(**snapshot)
    # The last frame holds the final base; deployment never acts there.
    steps.append({
        "obs": training("obs", 2), "critic": training("critic", 2),
        "targets": buffer.action_history.clone(),
    })
    buffer.reset(ids, **snapshot)
    after_reset = {group: training(group, 0) for group in ("obs", "critic")}
    return buffer, reference, scales, raw, steps, after_reset


HALF_STEP_HZ = 30 * np.log(2) / (2 * np.pi)  # alpha = 0.5 at 30 Hz


@pytest.mark.parametrize(("groups", "expected"), [
    # Unfiltered: arm targets limit(0.8 + 0.2, 0.9 + 0.2) = 1, fingers 0.1 - 0.2, 0.2 - 0.2.
    ({}, [[1., -0.1], [1., 0.]]),
    # Each filter starts at the limited first base and moves halfway to the sent target.
    ({"fingers": HALF_STEP_HZ}, [[1., 0.], [1., 0.]]),
    ({"arm": HALF_STEP_HZ}, [[0.9, -0.1], [0.95, 0.]]),
])
def test_target_filter_smooths_only_its_group(groups, expected):
    _, _, _, raw, steps, _ = _rollout(_contract(), target_lpf_hz=groups)
    for k in (1, 2):
        torch.testing.assert_close(steps[k]["targets"][:, -1], torch.tensor([expected[k - 1]]))
        # The actor's history keeps the unfiltered policy outputs.
        torch.testing.assert_close(steps[k]["obs"][:, -3:-1], raw)


def test_target_filter_moves_pose_wrist_along_its_tangent():
    program = SimpleNamespace(
        task_fps=30, robot_joint_names=("wrist", "finger"),
        robot_joint_groups={"wrist": ("wrist",), "hand": ("finger",)},
        action_contract={"target_lpf_hz": {"arm": HALF_STEP_HZ}},
    )
    lpf = target_low_pass(program, JointLayout(("pose_wxyz", "rad")))
    angle = 0.8
    previous = torch.tensor([[0., 0, 0, 1, 0, 0, 0, 0.3]])
    target = torch.tensor([[0.2, 0, -0.4, np.cos(angle / 2), 0, 0, np.sin(angle / 2), -0.5]],
                          dtype=torch.float32)
    half = angle / 4
    torch.testing.assert_close(
        lpf(target, previous),
        torch.tensor([[0.1, 0, -0.2, np.cos(half), 0, 0, np.sin(half), -0.5]], dtype=torch.float32),
    )


def test_default_hybrid_history_matches_independent_actor():
    contract = _contract()
    assert [t["name"] for t in contract["layout"]["obs"]["terms"]][5] == "raw_action_history"
    buffer, reference, scales, raw, steps, after_reset = _rollout(contract)
    for phase, step in enumerate(steps):
        assert step["obs"].shape == step["critic"].shape
        expected_raw = torch.zeros(1, 2, 2)
        expected_raw[:, 2 - min(phase, 2):] = raw.clone()
        torch.testing.assert_close(step["obs"][:, -5:-1], expected_raw.flatten(1))
        expected = torch.zeros(1, 2, 2)
        if phase:
            expected[:, -phase:] = (
                step["targets"][:, -phase:] - reference["robot_q"][phase]
            ) / scales
        torch.testing.assert_close(step["critic"][:, -5:-1], expected.flatten(1))
    assert torch.count_nonzero(after_reset["obs"][:, -5:-1]) == 0
    assert torch.count_nonzero(after_reset["critic"][:, -5:-1]) == 0


@pytest.mark.parametrize("history", ["target_history", "relative_target_history"])
def test_alternative_actor_histories_match_independent_actor(history):
    _rollout(_contract(actor_action_history=history, critic_action_history=history))


def test_servo_error_and_base_motion_follow_the_sent_target():
    contract = _contract(shared_terms=[*SHARED, "action_base_history"], actor_terms=["servo_error"])
    names = [t["name"] for t in contract["layout"]["obs"]["terms"]]
    assert names[-2:] == ["action_base_history", "servo_error"]
    critic = [t["name"] for t in contract["layout"]["critic"]["terms"]]
    assert critic[-1] == "action_base_history" and "servo_error" not in critic
    buffer, reference, scales, raw, steps, after_reset = _rollout(contract, target_limited=False)
    q = torch.tensor([[0.05, -0.1]])
    # First observation after a reset: no command yet, so the base stands in.
    torch.testing.assert_close(steps[0]["obs"][:, -2:], (reference["robot_q"][0] - q) / scales)
    torch.testing.assert_close(after_reset["obs"][:, -2:], (reference["robot_q"][0] - q) / scales)
    torch.testing.assert_close(steps[0]["obs"][:, -6:-2], torch.zeros(1, 4))
    torch.testing.assert_close(after_reset["obs"][:, -6:-2], torch.zeros(1, 4))
    last = steps[2]
    torch.testing.assert_close(last["obs"][:, -2:], (last["targets"][:, -1] - q) / scales)
    # Without target limits, the clipped residual plus base motion is the relative target.
    relative, motion = last["critic"][:, -9:-5], last["critic"][:, -4:]
    torch.testing.assert_close(motion, last["obs"][:, -6:-2])
    assert torch.count_nonzero(motion)
    residual = last["obs"][:, -11:-7].clamp(-1, 1)
    torch.testing.assert_close(relative, residual + motion)


def test_numpy_step_matches_the_training_buffer_controller_on_a_pose_wrist():
    from leanretarget.physics_retarget.tracking.controller_fast import FastStep, supported

    contract = _contract()
    names = ("object_history_length", "robot_history_length", "reference_future_length",
             "action_history_length", "shared_terms", "actor_terms", "actor_action_history",
             "critic_action_history")
    contract["layout"] = observation_layout(
        arm_count=1, hand_joint_count=1, fingertip_count=1, robot_width=10, action_width=7,
        **{name: contract[name] for name in names},
    )
    layout = JointLayout(("pose_wxyz", "rad"))
    rng = np.random.default_rng(0)
    frames = 6

    def poses(count):
        quaternion = rng.normal(size=(count, 4))
        return np.concatenate(
            (rng.normal(size=(count, 3)), quaternion / np.linalg.norm(quaternion, axis=1)[:, None]),
            axis=1,
        )

    reference = {
        "robot_q": torch.tensor(np.concatenate((poses(frames), rng.normal(size=(frames, 1))), 1),
                                dtype=torch.float32),
        "object_root_pose": torch.tensor(poses(frames), dtype=torch.float32),
        "object_q": torch.tensor(rng.normal(size=(frames, 1)), dtype=torch.float32),
    }
    program = SimpleNamespace(
        frame_count=frames, observation_contract=contract, has_action_reference=False,
        action_names=tuple("abcdefg"), task_fps=30, robot_joint_names=("wrist", "finger"),
        action_scales=np.array([0.02] * 3 + [0.3] * 3 + [0.4], dtype=np.float32),
        ignored_rotation_axis=None, **{key: value.numpy() for key, value in reference.items()},
    )
    program.action_base = lambda indices, **kw: (program.robot_q[indices], None)

    def state():
        # A physical sample near no reference frame, with unnormalized quaternions.
        robot, body = poses(1), poses(1)
        robot[:, 3:] *= 1.7
        body[:, 3:] *= 0.6
        return {
            "object_pos": body[:, :3].astype(np.float32),
            "object_quat": body[:, 3:].astype(np.float32),
            "object_joint": rng.normal(size=(1, 1)).astype(np.float32),
            "robot_q": np.concatenate((robot, rng.normal(size=(1, 1))), 1).astype(np.float32),
        }

    initial = state()
    buffer = NativeObservationBuffer(
        num_envs=1, wrist_indices=list(range(7)), hand_indices=[7],
        noise_enabled=False, object_pos_scale=0., object_joint_scale=0.,
        object_orientation_scale=0., robot_joint_scales=torch.zeros(8),
        lag_enabled=False, lag_range=(0., 2.), rng=torch.Generator().manual_seed(0),
        action_history_length=contract["action_history_length"], track_raw_actions=True,
        action_width=7,
    )
    buffer.reset(torch.tensor([0]), **TrackingController._tensors(initial))
    controller = TrackingController.__new__(TrackingController)
    controller.program, controller.buffer, controller.layout = program, buffer, layout
    controller.reference = reference
    controller.action_scales = torch.tensor(program.action_scales)
    controller.target_limited = True
    controller.ctrl_range = np.array([[-np.inf, np.inf]] * 7 + [[-0.2, 0.2]])
    controller.fixed_root_pose = None
    controller._previous_target = None
    torch.manual_seed(0)
    width = contract["layout"]["obs"]["width"]
    # Large outputs exercise the residual clip, the finger range the target limit.
    linear = torch.nn.Linear(width, 7)
    linear.weight.data *= 20
    controller.actor = torch.jit.trace(linear.eval(), torch.zeros(1, width))
    assert supported(controller)
    fast = FastStep(controller, initial)
    clipped = limited = False
    for index in range(frames - 1):
        if index:
            sample = state()
            controller.update(sample, index - 1)
            fast.update(sample)
        controller.observation_phase = index
        raw, bounded, _, joints = controller.action(index)
        observation, fast_raw, fast_bounded, fast_joints = fast.action(index, index)
        np.testing.assert_allclose(observation, controller.last_observation[0], rtol=0, atol=2e-6)
        np.testing.assert_allclose(fast_raw, raw, rtol=0, atol=1e-5)
        np.testing.assert_allclose(fast_bounded, bounded, rtol=0, atol=1e-5)
        np.testing.assert_allclose(fast_joints, joints[0], rtol=0, atol=2e-6)
        clipped |= bool(np.abs(raw).max() > 1)
        limited |= bool(abs(joints[0, 7]) == np.float32(0.2))
    assert clipped and limited
