"""Method-owned policy inference and action decoding for external deployment."""

from __future__ import annotations

import numpy as np

from leanretarget.physics_retarget.tracking.terms.control import (
    residual_position_targets,
    target_low_pass,
)
from leanretarget.physics_retarget.tracking.terms.tensor_math import without_axis_rotation
from leanretarget.physics_retarget.tracking.terms.tensor_observation import (
    NativeObservationBuffer,
    build_joint_group_observation,
)


class TrackingController:
    """Complete policy state and action decoding, independent of a physics backend."""

    _target_lpf = None
    _fast = None

    def __init__(
        self, program, context, actor_path, ctrl_range, target_limited, initial_state, *,
        seed=0, fast=True,
    ):
        """``initial_state`` holds one row per field; ``fast=False`` keeps the training buffer
        and builder on configurations the NumPy step also covers."""
        import torch

        from leanretarget.physics_retarget.tracking.controller_fast import FastStep, supported
        from leanretarget.physics_retarget.tracking.terms.joint_layout import JointLayout

        self.program = p = program
        # Pose arms hang from servo-driven free joints and have no fixed installation pose; a
        # fixed-mount robot has one per arm, and a dual-arm robot mounts its arms apart.
        self.fixed_root_pose = None
        if p.fixed_root_pose is not None:
            self.fixed_root_pose = p.fixed_root_pose.reshape(-1, 7)
        self.layout = JointLayout(p.robot_joint_units)
        width = p.observation_contract["layout"]["obs"]["width"]
        if context["network"]["observation_width"] != width:
            raise ValueError("saved actor and deployment dimensions differ")
        policy = context["policy"]
        self.target_limited = target_limited
        if policy["action_semantics"].get("actuator_ctrl_limited", True) != target_limited:
            raise ValueError("saved policy and evaluation target-limit modes differ")
        expected_base = "action_reference" if p.has_action_reference else "kinematic"
        if policy["action_semantics"].get("action_base_source", "kinematic") != expected_base:
            raise ValueError("saved policy action base differs from deployment task arrays")
        if tuple(policy["action_names"]) != p.action_names:
            raise ValueError("saved PolicySpec action names differ from task program")
        if tuple(policy["observation_shapes"]["obs"]) != (width,):
            raise ValueError("saved PolicySpec observation shape differs from task program")
        self.actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
        columns = {name: i for i, name in enumerate(p.robot_joint_names)}
        layout = self.layout
        self._target_lpf = target_low_pass(p, layout)
        self._previous_target = None
        self.hand_indices = np.array(
            layout.q_indices([columns[n] for n in p.robot_joint_groups["hand"]]), dtype=int
        )
        self.arm_indices = np.array(
            layout.q_indices([columns[n] for n in p.robot_joint_groups["wrist"]]), dtype=int
        )
        self.ctrl_range = np.asarray(ctrl_range)
        actor_terms = {term["name"] for term in p.observation_contract["layout"]["obs"]["terms"]}
        self.buffer = NativeObservationBuffer(
            num_envs=1,
            wrist_indices=self.arm_indices,
            hand_indices=self.hand_indices,
            noise_enabled=False,
            object_pos_scale=0.0,
            object_joint_scale=0.0,
            object_orientation_scale=0.0,
            robot_joint_scales=np.zeros(layout.nq),
            lag_enabled=False,
            lag_range=(0.0, 2.0),
            rng=torch.Generator().manual_seed(seed),
            object_joint_count=len(p.object_joint_names),
            object_count=len(p.object_root_bodies),
            track_raw_actions="raw_action_history" in actor_terms,
            track_action_base="action_base_history" in actor_terms,
            action_width=layout.nv,
            **{
                name: p.observation_contract[name]
                for name in (
                    "object_history_length",
                    "robot_history_length",
                    "action_history_length",
                )
            },
        )
        # The training task's float32 reference tensors, converted once.
        self.reference = {
            name: torch.tensor(getattr(p, name), dtype=torch.float32)
            for name in ("robot_q", "object_root_pose", "object_q")
        }
        initial_state = self._observed(initial_state, 0)
        self.buffer.reset(np.array([0]), **self._tensors(initial_state))
        self.observation_phase = 0
        self.action_scales = torch.tensor(p.action_scales, dtype=torch.float32)
        if fast and supported(self):
            self._fast = FastStep(self, initial_state)

    @staticmethod
    def _tensors(state):
        import torch

        return {
            name: torch.as_tensor(value, dtype=torch.float32) for name, value in state.items()
        }

    def _observed(self, state, frame):
        """The state as in training: without the rotation error about the ignored axis."""
        if self.program.ignored_rotation_axis is None:
            return state
        import torch

        current = torch.as_tensor(state["object_quat"], dtype=torch.float32)
        rotation = without_axis_rotation(
            current, self.reference["object_root_pose"][frame][..., 3:],
            torch.tensor(self.program.ignored_rotation_axis, dtype=torch.float32),
        )
        return {**state, "object_quat": rotation.numpy()}

    def action(self, index: int) -> tuple:
        """Infer raw residuals and resolve this interval's reference targets.

        Args:
            index: Current action/reference index.

        Returns:
            Raw policy action, bounded policy action, fixed root pose, and joint targets.
        """
        import torch

        if self._fast is not None:
            observation, raw, bounded, joints = self._fast.action(index, self.observation_phase)
            self.last_observation = observation[None]
            return raw, bounded, self.fixed_root_pose, joints[None]
        p, buf, phase = self.program, self.buffer, self.observation_phase
        base_q = p.action_base(np.array([index]))[0]
        # The training builder; recovery columns read zero outside assisted training.
        observation = build_joint_group_observation(
            "obs", p.observation_contract, buf, self.reference, torch.tensor([phase]),
            torch.tensor(
                p.action_base(np.array([phase]), terminal_observation=True)[0],
                dtype=torch.float32,
            ),
            self.action_scales, p.frame_count,
            layout=self.layout if self.layout.has_pose else None,
        )
        self.last_observation = observation.detach().clone()
        with torch.inference_mode():
            raw = self.actor(torch.as_tensor(observation, dtype=torch.float32)).numpy()
        if raw.shape != (1, len(p.action_names)) or not np.isfinite(raw).all():
            raise ValueError("actor produced invalid residual actions")
        # The base this interval's target is built on, as recorded in training.
        step_base = None if buf.base_history is None else torch.tensor(
            base_q, dtype=torch.float32
        )
        # Both training observations and targets refer to the upcoming interval.
        command = torch.from_numpy(raw)
        buf.last_action.copy_(command)
        bounded = command.clamp(-1, 1)
        if self.layout.has_pose:
            # As the training action term: the base moved by the clipped residual in its tangent
            # space; actuator ranges bound the scalar columns, a pose target is unbounded.
            targets = self.layout.integrate(
                torch.as_tensor(base_q, dtype=torch.float32),
                bounded * self.action_scales,
            )
            if self.target_limited:
                bounds = torch.as_tensor(self.ctrl_range, dtype=torch.float32)
                targets = targets.clamp(bounds[:, 0], bounds[:, 1])
            joints = targets.numpy()
        else:
            joints = residual_position_targets(
                bounded.numpy(), base_q, self.ctrl_range, p.action_scales,
                target_limited=self.target_limited,
            )
        if self._target_lpf is not None:
            # As training: the filter starts at the limited base of the first interval.
            if self._previous_target is None:
                self._previous_target = torch.as_tensor(base_q, dtype=torch.float32)
                if self.target_limited:
                    bounds = torch.as_tensor(self.ctrl_range, dtype=torch.float32)
                    self._previous_target = self._previous_target.clamp(bounds[:, 0], bounds[:, 1])
            self._previous_target = self._target_lpf(
                torch.as_tensor(joints, dtype=torch.float32), self._previous_target
            )
            joints = self._previous_target.numpy().copy()
        buf.record_action(torch.as_tensor(joints, dtype=torch.float32), step_base)
        # The model root is fixed; this is its actual installation pose,
        # never an end-effector target disguised as a free-root command.
        return raw[0], bounded[0].numpy(), self.fixed_root_pose, joints

    def update(self, state, index):
        """Append exactly one physical sample after a completed control interval."""
        self.observation_phase = min(index + 1, self.program.frame_count - 1)
        state = self._observed(state, self.observation_phase)
        if self._fast is not None:
            self._fast.update(state)
        else:
            self.buffer.update(**self._tensors(state))
