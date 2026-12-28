"""Tensor observation history, fractional delays and noise for TRACKING."""

from __future__ import annotations

import math

import torch
from unilab.base.reset_selection import is_reset_selection

from leanretarget.physics_retarget.tracking.backend.state import merge_rows_
from leanretarget.physics_retarget.tracking.terms.tensor_math import (
    quaternion_from_rotvec,
    quaternion_multiply,
    rotate_vectors_wxyz,
)


def quaternion_to_rot6d(quaternion: torch.Tensor, *, check: bool = True) -> torch.Tensor:
    """Convert wxyz quaternions to the first two rotation-matrix columns.

    ``check=False`` skips the raising host reads; a CUDA-graph-captured caller
    owns the deferred verdict on its inputs.
    """
    quat = quaternion
    if check:
        if quat.shape[-1] != 4 or not torch.isfinite(quat).all():
            raise ValueError("quaternion must be finite and end in width four")
        if torch.any(quat.norm(dim=-1) <= torch.finfo(quat.dtype).eps):
            raise ValueError("quaternion must have nonzero norm")
    norm = quat.norm(dim=-1, keepdim=True)
    w, x, y, z = (quat / norm).unbind(-1)
    matrix = torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(quat.shape[:-1] + (3, 3))
    return matrix[..., :, :2].reshape(quat.shape[:-1] + (6,))


def object_state(position, quaternion, joints, *, check: bool = True):
    """Pack all object roots per frame, preserving batch and time dimensions."""
    pose = torch.cat((position, quaternion_to_rot6d(quaternion, check=check)), dim=-1)
    if position.ndim == joints.ndim + 1:
        pose = pose.flatten(-2)
    return torch.cat((pose, joints), dim=-1)


def future_reference_indices(indices, frame_count, future_length):
    """Look ahead from the current physical state, holding the final frame."""
    offsets = torch.arange(1, future_length + 1, device=indices.device)
    return (indices[:, None] + offsets).clamp_max(frame_count - 1)


def _subtract(a, b):
    return a - b


def encode_target_history(targets, base, scales, count, difference=_subtract):
    """Encode sent targets relative to the current base; empty slots read as the base."""
    slots = torch.arange(targets.shape[1], 0, -1, device=targets.device)
    valid = slots[None] <= count[:, None]
    targets = torch.where(valid[:, :, None], targets, base[:, None])
    return difference(targets, base[:, None]) / scales


def build_joint_group_observation(
    group, contract, buffer, reference, indices, action_base, action_scales, frame_count,
    *, recovery=None, privileged=None, layout=None, check=True,
):
    """Build one arm-hand group in its layout order from tensors only.

    Args:
        group: ``"obs"`` reads the actor's sensor histories, ``"critic"`` the clean ones.
        contract: Observation contract whose layout names the group's terms.
        buffer: Observation histories, sent targets and their command count.
        reference: Reference ``robot_q``, ``object_root_pose`` and ``object_q`` per frame.
        indices: Current reference index per row.
        action_base: Nominal joint target for the step from ``indices``.
        action_scales: Residual scale per joint.
        frame_count: Reference frame count.
        recovery: Recovery column per row; zero when omitted.
        privileged: Precomputed critic privileged terms by name.
        layout: ``JointLayout`` of robots with pose joints: robot states are encoded and
            commands compared in its tangent space. Omitted for scalar-only robots.

    Returns:
        Flat ``(B, width)`` observation.
    """
    actor = group == "obs"
    batch = len(indices)
    encode = (lambda values: values) if layout is None else (
        lambda values: layout.encode(values, check=check)
    )
    difference = _subtract if layout is None else layout.difference
    count = buffer.command_count
    future = future_reference_indices(indices, frame_count, contract["reference_future_length"])
    parts = []
    for term in contract["layout"][group]["terms"]:
        name = term["name"]
        if name == "object_state_history":
            value = buffer.actor_object_history if actor else buffer.critic_object_history
        elif name == "robot_joint_pos_history":
            value = encode(buffer.actor_robot_history if actor else buffer.critic_robot_history)
        elif name == "reference_robot_joint_pos":
            value = encode(reference["robot_q"][future])
        elif name == "reference_object_state":
            pose = reference["object_root_pose"][future]
            value = object_state(pose[..., :3], pose[..., 3:], reference["object_q"][future],
                                 check=check)
        elif name == "current_action_base":
            value = encode(action_base)
        elif name == "raw_action_history":
            value = buffer.raw_action_history
        elif name == "relative_target_history":
            value = encode_target_history(
                buffer.action_history, action_base, action_scales, count, difference
            )
        elif name == "target_history":
            value = buffer.action_history
        elif name == "phase":
            value = (indices / frame_count)[:, None]
        elif name == "action_base_history":
            # Past bases relative to the current one, one per action-history slot.
            slots = torch.arange(buffer.base_history.shape[1], 0, -1, device=indices.device)
            valid = (slots[None] <= count[:, None])[:, :, None]
            value = torch.where(
                valid, difference(buffer.base_history, action_base[:, None]) / action_scales, 0.0
            )
        elif name == "servo_error":
            sent = torch.where((count > 0)[:, None], buffer.action_history[:, -1], action_base)
            value = difference(sent, buffer.actor_robot_history[:, -1]) / action_scales
        elif name in ("recovery_remaining", "is_reset_recovery"):
            value = (
                torch.zeros(batch, device=indices.device) if recovery is None else recovery
            )[:, None]
        else:
            value = privileged[name]
        parts.append(value.reshape(batch, -1))
    return torch.cat(parts, dim=1)


def _append_history(history, current):
    history[:, :-1] = history[:, 1:].clone()
    history[:, -1] = current


def body_frame_pose(positions, quaternions, local_pose):
    """Compose a physical body pose and the configured local wrist frame."""
    from leanretarget.physics_retarget.tracking.terms.tensor_math import quaternion_multiply

    local = torch.as_tensor(local_pose, dtype=positions.dtype, device=positions.device)
    return torch.cat(
        (
            positions + rotate_vectors_wxyz(quaternions, local[..., :3]),
            quaternion_multiply(quaternions, local[..., 3:].expand_as(quaternions)),
        ),
        dim=-1,
    )


def body_frame_twist(quaternions, linear, angular, local_pose):
    """World linear and frame angular velocity of the local wrist frames of moving bodies.

    ``linear`` and ``angular`` are the world velocities of the body origins.
    """
    from leanretarget.physics_retarget.tracking.terms.joint_layout import conjugate

    offset = rotate_vectors_wxyz(quaternions, local_pose[..., :3].expand_as(linear))
    frame = quaternion_multiply(quaternions, local_pose[..., 3:].expand_as(quaternions))
    return torch.cat((
        linear + torch.linalg.cross(angular, offset),
        rotate_vectors_wxyz(conjugate(frame), angular),
    ), dim=-1)


def wrist_reference_twist(poses, fps, *, demo_initial_velocity=False):
    """Backward-difference twist of ``(frames, 7 * wrists)`` poses, as ``body_frame_twist``.

    The convention of the reference ``robot_dq``; frame 0 has none and gets zero, or that of
    frame 1 with ``demo_initial_velocity``.
    """
    from leanretarget.contracts.reference import POSE_UNIT
    from leanretarget.physics_retarget.tracking.terms.joint_layout import JointLayout

    layout = JointLayout((POSE_UNIT,) * (poses.shape[-1] // 7), device=poses.device)
    twist = layout.difference(poses[1:], poses[:-1]) * fps
    first = twist[:1] if demo_initial_velocity else torch.zeros_like(twist[:1])
    return torch.cat((first, twist)).unflatten(-1, (-1, 6))


def uniform_observation_noise(values, scale, rng, *, enabled):
    if not enabled:
        return values.clone()
    noise = torch.rand(values.shape, dtype=values.dtype, device=values.device, generator=rng)
    return values + (2 * noise - 1) * scale


def lagged_history(samples, lag, *, quaternion=False):
    positions = samples.shape[1] - 1 - lag
    lower = positions.floor().long().clamp(0, samples.shape[1] - 2)
    alpha = (positions - lower).reshape(-1, *([1] * (samples.ndim - 2)))
    rows = torch.arange(len(samples), device=samples.device)
    first, second = samples[rows, lower], samples[rows, lower + 1]
    if quaternion:
        return quaternion_slerp(first, second, positions - lower)
    return first * (1 - alpha) + second * alpha


def quaternion_slerp(first, second, alpha):
    a = first / first.norm(dim=-1, keepdim=True)
    b = second / second.norm(dim=-1, keepdim=True)
    dot = (a * b).sum(-1, keepdim=True)
    b = torch.where(dot < 0, -b, b)
    theta = dot.abs().clamp(0, 1).acos()
    sine = theta.sin()
    t = alpha.reshape(-1, *([1] * (first.ndim - 1)))
    regular = (torch.sin((1 - t) * theta) * a + torch.sin(t * theta) * b) / sine.clamp_min(1e-7)
    out = torch.where(sine < 1e-7, a * (1 - t) + b * t, regular)
    return out / out.norm(dim=-1, keepdim=True)


def perturb_quaternion(quaternion, angle_scale, rng, *, enabled):
    quat = quaternion / quaternion.norm(dim=-1, keepdim=True)
    if not enabled:
        return quat
    axes = torch.randn((*quat.shape[:-1], 3), dtype=quat.dtype, device=quat.device, generator=rng)
    axes = axes / axes.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(quat.dtype).eps)
    angles = (
        2 * torch.rand((*quat.shape[:-1], 1), dtype=quat.dtype, device=quat.device, generator=rng)
        - 1
    ) * angle_scale
    result = quaternion_multiply(quaternion_from_rotvec(axes * angles), quat)
    return result / result.norm(dim=-1, keepdim=True)


class NativeObservationBuffer:
    """Own actor corruption/lag/history and an independent clean critic history."""

    def __init__(
        self,
        *,
        num_envs: int,
        wrist_indices: torch.Tensor,
        hand_indices: torch.Tensor,
        noise_enabled: bool,
        object_pos_scale: float,
        object_joint_scale: float,
        object_orientation_scale: float,
        robot_joint_scales: torch.Tensor,
        lag_enabled: bool,
        lag_range: tuple[float, float],
        rng: torch.Generator,
        device: str | torch.device = "cpu",
        lag_groups: tuple[str, ...] = ("object", "wrist", "hand"),
        lag_schedule: str = "reset",
        object_joint_count: int = 1,
        object_count: int = 1,
        object_history_length: int = 2,
        robot_history_length: int = 2,
        action_history_length: int = 1,
        track_raw_actions: bool = False,
        track_action_base: bool = False,
        bias_enabled: bool = False,
        object_position_bias: float = 0.0,
        object_orientation_bias: float = 0.0,
        object_joint_bias: float = 0.0,
        robot_joint_bias_scales: torch.Tensor | None = None,
        action_width: int | None = None,
        pose_quaternion_columns: torch.Tensor | None = None,
    ) -> None:
        """Robot histories and sent targets are q-layout (``robot_joint_scales`` wide); raw
        actions have ``action_width``, one per tangent dof. ``pose_quaternion_columns`` lists
        each pose joint's quaternion columns, which a lagged reading interpolates by slerp.
        """
        self.device = torch.device(device)
        self.joint_count = joint_count = len(robot_joint_scales)
        history_capacity = max(2, math.ceil(lag_range[1]) + 1)
        self.num_envs = num_envs
        self.wrist_indices = torch.as_tensor(wrist_indices, dtype=torch.long, device=self.device)
        self.hand_indices = torch.as_tensor(hand_indices, dtype=torch.long, device=self.device)
        if set(self.wrist_indices.tolist()) & set(self.hand_indices.tolist()) or sorted(
            torch.cat((self.wrist_indices, self.hand_indices)).tolist()
        ) != list(range(joint_count)):
            raise ValueError("wrist and hand groups must cover all joints exactly once")
        self.noise_enabled = noise_enabled
        self.object_pos_scale = object_pos_scale
        self.object_joint_scale = object_joint_scale
        self.object_orientation_scale = object_orientation_scale
        self.robot_joint_scales = torch.as_tensor(
            robot_joint_scales, dtype=torch.float32, device=self.device
        )
        if self.robot_joint_scales.shape != (joint_count,):
            raise ValueError("robot joint observation noise must match the joint count")
        self.lag_enabled = lag_enabled
        self.lag_range = lag_range
        self.lag_groups = lag_groups
        if lag_schedule not in {"init", "reset"}:
            raise ValueError("observation_lag.schedule must be init or reset")
        self.lag_schedule = lag_schedule
        self.rng = rng
        self.object_lag = torch.zeros(num_envs, device=self.device)
        self.wrist_lag = torch.zeros(num_envs, device=self.device)
        self.hand_lag = torch.zeros(num_envs, device=self.device)
        action_width = joint_count if action_width is None else action_width
        self.pose_quaternion_columns = pose_quaternion_columns
        self.last_action = torch.zeros((num_envs, action_width), device=self.device)
        self.actor_robot_history = torch.zeros(
            (num_envs, robot_history_length, joint_count), device=self.device
        )
        self.critic_robot_history = torch.zeros_like(self.actor_robot_history)
        self.actor_object_history = torch.zeros(
            (num_envs, object_history_length, 9 * object_count + object_joint_count),
            device=self.device,
        )
        self.critic_object_history = torch.zeros_like(self.actor_object_history)
        self.action_history = torch.zeros(
            (num_envs, action_history_length, joint_count), device=self.device
        )
        self.raw_action_history = (
            torch.zeros((num_envs, action_history_length, action_width), device=self.device)
            if track_raw_actions else None
        )
        # The base each sent target was built on, and how many slots hold real commands.
        self.base_history = torch.zeros_like(self.action_history) if track_action_base else None
        self.command_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        shape = (num_envs, history_capacity) + ((object_count,) if object_count > 1 else ())
        self._object_pos = torch.zeros((*shape, 3), device=self.device)
        self._object_quat = torch.zeros((*shape, 4), device=self.device)
        self._object_joint = torch.zeros(
            (num_envs, history_capacity, object_joint_count), device=self.device
        )
        self._robot_q = torch.zeros((num_envs, history_capacity, joint_count), device=self.device)
        # Per-episode constant errors under the step noise: a world-frame object pose
        # offset, object joint offsets and encoder zero offsets (actor only).
        self.bias_enabled = bias_enabled
        self.object_position_bias = object_position_bias
        self.object_orientation_bias = object_orientation_bias
        self.object_joint_bias = object_joint_bias
        self.robot_joint_bias_scales = torch.as_tensor(
            torch.zeros(joint_count) if robot_joint_bias_scales is None
            else robot_joint_bias_scales, dtype=torch.float32, device=self.device,
        )
        if self.robot_joint_bias_scales.shape != (joint_count,):
            raise ValueError("robot joint observation bias must match the joint count")
        object_shape = (num_envs,) + ((object_count,) if object_count > 1 else ())
        self.object_pos_bias = torch.zeros((*object_shape, 3), device=self.device)
        self.object_quat_bias = torch.zeros((*object_shape, 4), device=self.device)
        self.object_quat_bias[..., 0] = 1
        self.object_joint_bias_values = torch.zeros(
            (num_envs, object_joint_count), device=self.device
        )
        self.robot_q_bias = torch.zeros((num_envs, joint_count), device=self.device)
        if self.lag_schedule == "init":
            self._sample_lag(torch.arange(num_envs, device=self.device))

    def _sample_lag(self, env_ids) -> None:
        for group, lag in (
            ("object", self.object_lag), ("wrist", self.wrist_lag), ("hand", self.hand_lag)
        ):
            if is_reset_selection(env_ids):
                value = 0.0
                if self.lag_enabled and group in self.lag_groups:
                    lo, hi = self.lag_range
                    value = lo + torch.rand(
                        self.num_envs, device=self.device, generator=self.rng
                    ) * (hi - lo)
                merge_rows_(lag, env_ids, value)
                continue
            lag[env_ids] = 0.0
            if self.lag_enabled and group in self.lag_groups:
                lo, hi = self.lag_range
                lag[env_ids] = lo + torch.rand(
                    len(env_ids), device=self.device, generator=self.rng
                ) * (hi - lo)

    def reset(
        self,
        env_ids,
        *,
        object_pos: torch.Tensor,
        object_quat: torch.Tensor,
        object_joint: torch.Tensor,
        robot_q: torch.Tensor,
        check: bool = True,
    ) -> None:
        """Reset only selected environments and fill every history with one sample.

        ``env_ids`` is int64 environment ids or UniLab's fixed-shape
        ``ResetSelection``. The masked form draws every row and merges through
        the mask: fixed shapes and no host read, so a captured reset can run it.
        """
        selection = is_reset_selection(env_ids)
        ids = env_ids if selection else torch.as_tensor(
            env_ids, dtype=torch.long, device=self.device,
        )
        if not selection:
            object_pos, object_quat, object_joint, robot_q = (
                value[ids] for value in (object_pos, object_quat, object_joint, robot_q)
            )
        if self.lag_schedule == "reset":
            self._sample_lag(ids)
        if self.bias_enabled:
            self._sample_bias(ids)
        pos, quat, joint, noisy_q = self._corrupt(
            object_pos, object_quat, object_joint, robot_q, None if selection else ids,
        )
        actor_object = object_state(pos, quat, joint, check=check)[:, None]
        critic_object = object_state(object_pos, object_quat, object_joint, check=check)[:, None]
        merge_rows_(self._object_pos, ids, pos[:, None, :])
        merge_rows_(self._object_quat, ids, quat[:, None, :])
        merge_rows_(self._object_joint, ids, joint[:, None, :])
        merge_rows_(self._robot_q, ids, noisy_q[:, None, :])
        merge_rows_(self.actor_robot_history, ids, noisy_q[:, None, :])
        merge_rows_(self.critic_robot_history, ids, robot_q[:, None, :])
        merge_rows_(self.actor_object_history, ids, actor_object)
        merge_rows_(self.critic_object_history, ids, critic_object)
        merge_rows_(self.action_history, ids, 0)
        if self.raw_action_history is not None:
            merge_rows_(self.raw_action_history, ids, 0)
        if self.base_history is not None:
            merge_rows_(self.base_history, ids, 0)
        merge_rows_(self.command_count, ids, 0)
        merge_rows_(self.last_action, ids, 0.0)

    def update(
        self,
        *,
        object_pos: torch.Tensor,
        object_quat: torch.Tensor,
        object_joint: torch.Tensor,
        robot_q: torch.Tensor,
        check: bool = True,
    ) -> None:
        """Insert one noisy actor sample before lag and one clean critic sample."""
        pos, quat, joint, noisy_q = self._corrupt(object_pos, object_quat, object_joint, robot_q)
        for history, current in (
            (self._object_pos, pos),
            (self._object_quat, quat),
            (self._object_joint, joint),
            (self._robot_q, noisy_q),
        ):
            _append_history(history, current)
        _append_history(self.actor_robot_history, self._delayed_robot_q())
        _append_history(self.critic_robot_history, robot_q)
        _append_history(
            self.actor_object_history, object_state(*self.actor_object(), check=check)
        )
        _append_history(
            self.critic_object_history,
            object_state(object_pos, object_quat, object_joint, check=check),
        )

    def record_action(self, targets, base=None):
        """Remember sent joint targets before execution lag, once per control interval."""
        _append_history(self.action_history, targets)
        if self.raw_action_history is not None:
            _append_history(self.raw_action_history, self.last_action)
        if self.base_history is not None:
            _append_history(self.base_history, base)
        self.command_count.add_(1).clamp_(max=self.action_history.shape[1])

    def actor_object(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the three object terms at their shared per-environment lag."""
        return (
            lagged_history(self._object_pos, self.object_lag),
            lagged_history(self._object_quat, self.object_lag, quaternion=True),
            lagged_history(self._object_joint, self.object_lag),
        )

    def _delayed_robot_q(self) -> torch.Tensor:
        wrist = lagged_history(self._robot_q[:, :, self.wrist_indices], self.wrist_lag)
        hand = lagged_history(self._robot_q[:, :, self.hand_indices], self.hand_lag)
        result = torch.empty((self.num_envs, self.joint_count), device=self.device)
        result[:, self.wrist_indices] = wrist
        result[:, self.hand_indices] = hand
        columns = self.pose_quaternion_columns
        if self.lag_enabled and columns is not None and len(columns):
            result[:, columns] = lagged_history(
                self._robot_q[:, :, columns], self.wrist_lag, quaternion=True
            )
        return result

    def _sample_bias(self, env_ids) -> None:
        def uniform(shape, scale):
            values = torch.rand(shape, device=self.device, generator=self.rng)
            return (2 * values - 1) * scale

        selection = is_reset_selection(env_ids)
        count = self.num_envs if selection else len(env_ids)
        shape = self.object_pos_bias.shape[1:-1]
        position = uniform((count, *shape, 3), self.object_position_bias)
        identity = torch.zeros((count, *shape, 4), device=self.device)
        identity[..., 0] = 1
        orientation = perturb_quaternion(
            identity, self.object_orientation_bias, self.rng, enabled=True
        )
        joint = uniform(
            (count, self.object_joint_bias_values.shape[1]), self.object_joint_bias
        )
        robot = uniform((count, self.joint_count), self.robot_joint_bias_scales)
        merge_rows_(self.object_pos_bias, env_ids, position)
        merge_rows_(self.object_quat_bias, env_ids, orientation)
        merge_rows_(self.object_joint_bias_values, env_ids, joint)
        merge_rows_(self.robot_q_bias, env_ids, robot)

    def _corrupt(
        self,
        object_pos: torch.Tensor,
        object_quat: torch.Tensor,
        object_joint: torch.Tensor,
        robot_q: torch.Tensor,
        ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.bias_enabled:
            rows = slice(None) if ids is None else ids
            object_pos = object_pos + self.object_pos_bias[rows]
            object_quat = quaternion_multiply(self.object_quat_bias[rows], object_quat)
            object_joint = object_joint + self.object_joint_bias_values[rows]
            robot_q = robot_q + self.robot_q_bias[rows]
        return (
            uniform_observation_noise(
                object_pos, self.object_pos_scale, self.rng, enabled=self.noise_enabled
            ),
            perturb_quaternion(
                object_quat,
                self.object_orientation_scale,
                self.rng,
                enabled=self.noise_enabled,
            ),
            uniform_observation_noise(
                object_joint,
                self.object_joint_scale,
                self.rng,
                enabled=self.noise_enabled,
            ),
            uniform_observation_noise(
                robot_q,
                self.robot_joint_scales,
                self.rng,
                enabled=self.noise_enabled,
            ),
        )
