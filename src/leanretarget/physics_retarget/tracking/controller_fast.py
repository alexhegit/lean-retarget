"""One deployed episode's control step in NumPy.

``TrackingController`` steps the training observation buffer and builder, whose small Torch
operations cost a few milliseconds per step on a CPU. Deployment has one row, no noise, no
lag and no bias, so the same numbers follow from two cheaper parts: the observation columns
that depend only on the reference, tabulated per frame by the training builder at
construction, and the state histories, encoded here one physical sample at a time.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from leanretarget.physics_retarget.tracking.terms.tensor_observation import (
    build_joint_group_observation,
)

# Terms the builder derives from the reference frame alone.
_TABULATED = {
    "reference_robot_joint_pos", "reference_object_state", "current_action_base", "phase",
    "recovery_remaining", "is_reset_recovery",
}
_HISTORIES = ("object_state_history", "robot_joint_pos_history", "raw_action_history",
              "target_history")


def supported(controller) -> bool:
    """Residual control of pose-wrist robots with unfiltered targets and plain histories."""
    terms = {term["name"] for term in
             controller.program.observation_contract["layout"]["obs"]["terms"]}
    return (
        controller.layout.has_pose
        and controller._target_lpf is None
        and terms <= _TABULATED | set(_HISTORIES)
    )


def _unit(quaternion):
    return quaternion / np.sqrt((quaternion * quaternion).sum(axis=-1, keepdims=True))


def _rot6d(quaternion):
    """The first two rotation-matrix columns of ``(N, 4)`` wxyz quaternions."""
    w, x, y, z = _unit(quaternion).T
    out = np.empty((len(quaternion), 6), dtype=np.float32)
    out[:, 0] = 1 - 2 * (y * y + z * z)
    out[:, 1] = 2 * (x * y - z * w)
    out[:, 2] = 2 * (x * y + z * w)
    out[:, 3] = 1 - 2 * (x * x + z * z)
    out[:, 4] = 2 * (x * z - y * w)
    out[:, 5] = 2 * (y * z + x * w)
    return out


def _append(history, sample):
    history[:-1] = history[1:]
    history[-1] = sample


class FastStep:
    """Histories and frame tables of one episode; ``TrackingController`` owns the checks."""

    def __init__(self, controller, initial_state) -> None:
        import torch

        self.program = p = controller.program
        self.actor = torch.jit.freeze(controller.actor)
        layout, buffer = controller.layout, controller.buffer
        contract = p.observation_contract
        frames = p.frame_count
        # The builder reads histories from the buffer; a frame-wide stand-in gives every
        # reference-only column of every frame. History columns are rewritten per step.
        stand_in = SimpleNamespace(
            actor_object_history=torch.zeros((frames, *buffer.actor_object_history.shape[1:])),
            actor_robot_history=torch.zeros((frames, *buffer.actor_robot_history.shape[1:])),
            action_history=torch.zeros((frames, *buffer.action_history.shape[1:])),
            raw_action_history=torch.zeros(
                (frames, buffer.action_history.shape[1], buffer.last_action.shape[1])
            ),
            command_count=torch.zeros(frames, dtype=torch.long),
        )
        indices = np.arange(frames)
        self.table = build_joint_group_observation(
            "obs", contract, stand_in, controller.reference, torch.arange(frames),
            torch.tensor(p.action_base(indices, terminal_observation=True)[0],
                         dtype=torch.float32),
            controller.action_scales, frames, layout=layout, check=False,
        ).numpy()
        self.slices, start = {}, 0
        for term in contract["layout"]["obs"]["terms"]:
            width = term["shape"][0]
            if term["name"] in _HISTORIES:
                self.slices[term["name"]] = slice(start, start + width)
            start += width
        # An action reference has no control for the terminal state.
        bases = frames - 1 if p.has_action_reference else frames
        self.base_q = np.asarray(p.action_base(np.arange(bases))[0], dtype=np.float32)
        self.scales = controller.action_scales.numpy()
        self.bounds = np.asarray(controller.ctrl_range, dtype=np.float32)
        self.target_limited = controller.target_limited
        self.scalar_q, self.scalar_v, self.scalar_e, self.pose_q, self.pose_v, self.pose_e = (
            index.numpy() for index in (
                layout.scalar_q, layout.scalar_v, layout.scalar_e,
                layout.pose_q, layout.pose_v, layout.pose_e,
            )
        )
        self.encoded_width = layout.encoded_width
        # A reset fills every state history with its one sample and clears the actions.
        self.object_history = np.tile(
            self._object(initial_state), (contract["object_history_length"], 1)
        )
        self.robot_history = np.tile(
            self._encode(self._row(initial_state["robot_q"])),
            (contract["robot_history_length"], 1),
        )
        length = contract["action_history_length"]
        self.raw_history = np.zeros((length, layout.nv), dtype=np.float32)
        self.target_history = np.zeros((length, layout.nq), dtype=np.float32)
        # TorchScript specializes a module during its first calls; that belongs to setup.
        with torch.inference_mode():
            for _ in range(3):
                self.actor(torch.zeros((1, self.table.shape[1])))

    @staticmethod
    def _row(value):
        return np.asarray(value, dtype=np.float32).reshape(-1)

    def _object(self, state):
        position = np.asarray(state["object_pos"], dtype=np.float32).reshape(-1, 3)
        quaternion = np.asarray(state["object_quat"], dtype=np.float32).reshape(-1, 4)
        pose = np.concatenate((position, _rot6d(quaternion)), axis=-1)
        return np.concatenate((pose.reshape(-1), self._row(state["object_joint"])))

    def _encode(self, q):
        out = np.empty(self.encoded_width, dtype=np.float32)
        out[self.scalar_e] = q[self.scalar_q]
        pose = q[self.pose_q]
        out[self.pose_e] = np.concatenate((pose[:, :3], _rot6d(pose[:, 3:])), axis=-1)
        return out

    def update(self, state) -> None:
        _append(self.object_history, self._object(state))
        _append(self.robot_history, self._encode(self._row(state["robot_q"])))

    def action(self, index: int, phase: int) -> tuple:
        import torch

        if not 0 <= index < len(self.base_q):
            raise ValueError("action reference has no control for the terminal state")
        observation = self.table[phase].copy()
        for name, history in (
            ("object_state_history", self.object_history),
            ("robot_joint_pos_history", self.robot_history),
            ("raw_action_history", self.raw_history),
            ("target_history", self.target_history),
        ):
            if name in self.slices:
                observation[self.slices[name]] = history.reshape(-1)
        if not np.isfinite(observation).all():
            raise ValueError("observed state is not finite or holds a zero quaternion")
        with torch.inference_mode():
            raw = self.actor(torch.from_numpy(observation[None])).numpy()[0]
        if raw.shape != self.scales.shape or not np.isfinite(raw).all():
            raise ValueError("actor produced invalid residual actions")
        bounded = np.clip(raw, -1, 1)
        # As JointLayout.integrate: the base moved by the residual in its tangent space.
        step = bounded * self.scales
        base = self.base_q[index]
        joints = base.copy()
        joints[self.scalar_q] = base[self.scalar_q] + step[self.scalar_v]
        pose = base[self.pose_q]
        joints[self.pose_q[:, :3]] = pose[:, :3] + step[self.pose_v[:, :3]]
        rotation = step[self.pose_v[:, 3:]]
        angle = np.sqrt((rotation * rotation).sum(axis=-1, keepdims=True))
        w2 = np.cos(angle / 2)[:, 0]
        x2, y2, z2 = (rotation * (0.5 * np.sinc(angle / (2 * np.pi)))).T
        w1, x1, y1, z1 = pose[:, 3:].T
        orientation = np.empty_like(pose[:, 3:])
        orientation[:, 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        orientation[:, 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        orientation[:, 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        orientation[:, 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        joints[self.pose_q[:, 3:]] = _unit(orientation)
        if self.target_limited:
            joints = np.clip(joints, self.bounds[:, 0], self.bounds[:, 1])
        _append(self.raw_history, raw)
        _append(self.target_history, joints)
        return observation, raw, bounded, joints
