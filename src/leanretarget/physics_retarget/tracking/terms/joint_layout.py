"""Robot joint coordinates of TRACKING: scalar joints and pose (free) joints.

A pose joint (unit ``pose_wxyz``) has seven position columns ``[x, y, z, qw, qx, qy, qz]``
and six tangent columns: the world translation and the body-frame rotation vector, as
MuJoCo's free joint qvel. Scalar joints have one column of each. ``difference`` and
``integrate`` follow ``mj_differentiatePos`` / ``mj_integratePos`` (see
``action_retarget/layout.py``); on scalar-only robots they are plain subtraction and addition.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from leanretarget.contracts.reference import POSE_UNIT
from leanretarget.physics_retarget.tracking.terms.tensor_math import (
    quaternion_from_rotvec,
    quaternion_multiply,
)

POSE_DOF_SUFFIXES = ("x", "y", "z", "rx", "ry", "rz")
ENCODED_POSE_WIDTH = 9  # position and the first two rotation-matrix columns


def dof_names(joint_names: Sequence[str], joint_units: Sequence[str]) -> tuple[str, ...]:
    """One name per tangent column: a scalar joint keeps its name, a pose joint has six."""
    names = []
    for name, unit in zip(joint_names, joint_units, strict=True):
        if unit == POSE_UNIT:
            names.extend(f"{name}/{suffix}" for suffix in POSE_DOF_SUFFIXES)
        else:
            names.append(name)
    return tuple(names)


def model_columns(model, joint_names: Sequence[str]) -> tuple[list[int], list[int]]:
    """qpos and qvel addresses of named joints of a compiled MuJoCo model, in that order."""
    import mujoco

    widths = {int(mujoco.mjtJoint.mjJNT_FREE): (7, 6), int(mujoco.mjtJoint.mjJNT_BALL): (4, 3)}
    qpos, qvel = [], []
    for name in joint_names:
        joint = model.joint(name)
        width_q, width_v = widths.get(int(joint.type[0]), (1, 1))
        qpos.extend(range(int(joint.qposadr[0]), int(joint.qposadr[0]) + width_q))
        qvel.extend(range(int(joint.dofadr[0]), int(joint.dofadr[0]) + width_v))
    return qpos, qvel


class JointLayout:
    """Column maps of robot joint tensors in q layout, tangent (v) layout and encoded layout.

    The encoded layout is the observation form: a scalar value, or a pose's position plus
    the first two columns of its rotation matrix. All three keep the robot joint order.
    """

    def __init__(self, joint_units: Sequence[str], device: str | torch.device = "cpu") -> None:
        self.joint_units = tuple(joint_units)
        self.q_columns: list[range] = []
        self.v_columns: list[range] = []
        scalar, pose = ([], [], []), ([], [], [])
        q = v = e = 0
        for unit in self.joint_units:
            if unit == POSE_UNIT:
                for table, start, width in zip(pose, (q, v, e), (7, 6, ENCODED_POSE_WIDTH)):
                    table.append(list(range(start, start + width)))
                self.q_columns.append(range(q, q + 7))
                self.v_columns.append(range(v, v + 6))
                q, v, e = q + 7, v + 6, e + ENCODED_POSE_WIDTH
            else:
                for table, start in zip(scalar, (q, v, e)):
                    table.append(start)
                self.q_columns.append(range(q, q + 1))
                self.v_columns.append(range(v, v + 1))
                q, v, e = q + 1, v + 1, e + 1
        self.nq, self.nv, self.encoded_width = q, v, e
        self.has_pose = bool(pose[0])

        def index(values, width=None):
            tensor = torch.as_tensor(values, dtype=torch.long, device=device)
            return tensor if width is None else tensor.reshape(-1, width)

        self.scalar_q, self.scalar_v, self.scalar_e = (index(values) for values in scalar)
        self.pose_q, self.pose_v, self.pose_e = (
            index(values, width) for values, width in zip(pose, (7, 6, ENCODED_POSE_WIDTH))
        )

    def q_indices(self, joints: Sequence[int]) -> list[int]:
        """q-layout columns of the given joint positions, in that order."""
        return [column for joint in joints for column in self.q_columns[joint]]

    def v_indices(self, joints: Sequence[int]) -> list[int]:
        """Tangent columns of the given joint positions, in that order."""
        return [column for joint in joints for column in self.v_columns[joint]]

    def per_dof(self, translation, rotation, scalar) -> list[float]:
        """A tangent-layout vector: ``scalar(unit)`` per scalar joint, a pose's two values."""
        result = []
        for unit in self.joint_units:
            if unit == POSE_UNIT:
                result.extend([translation] * 3 + [rotation] * 3)
            else:
                result.append(scalar(unit))
        return result

    def difference(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Tangent ``a ⊖ b`` of two q-layout tensors."""
        if not self.has_pose:
            return a - b
        a, b = torch.broadcast_tensors(a, b)
        out = a.new_empty((*a.shape[:-1], self.nv))
        out[..., self.scalar_v] = a[..., self.scalar_q] - b[..., self.scalar_q]
        pose_a, pose_b = a[..., self.pose_q], b[..., self.pose_q]
        out[..., self.pose_v[:, :3]] = pose_a[..., :3] - pose_b[..., :3]
        out[..., self.pose_v[:, 3:]] = rotation_log(
            quaternion_multiply(conjugate(pose_b[..., 3:]), pose_a[..., 3:])
        )
        return out

    def integrate(self, q: torch.Tensor, dv: torch.Tensor) -> torch.Tensor:
        """``q ⊕ dv``: add translations, right-multiply ``Exp(dv)`` onto pose orientations."""
        if not self.has_pose:
            return q + dv
        q = q.expand(*dv.shape[:-1], self.nq)
        out = q.clone()
        out[..., self.scalar_q] = q[..., self.scalar_q] + dv[..., self.scalar_v]
        pose = q[..., self.pose_q]
        out[..., self.pose_q[:, :3]] = pose[..., :3] + dv[..., self.pose_v[:, :3]]
        orientation = quaternion_multiply(
            pose[..., 3:], quaternion_from_rotvec(dv[..., self.pose_v[:, 3:]])
        )
        out[..., self.pose_q[:, 3:]] = orientation / orientation.norm(dim=-1, keepdim=True)
        return out

    def encode(self, q: torch.Tensor, *, check: bool = True) -> torch.Tensor:
        """Observation form of q-layout values; unchanged without pose joints.

        ``check=False`` skips the raising host reads; a captured caller owns the deferred
        verdict on the wrist quaternions.
        """
        if not self.has_pose:
            return q
        from leanretarget.physics_retarget.tracking.terms.tensor_observation import (
            quaternion_to_rot6d,
        )

        out = q.new_empty((*q.shape[:-1], self.encoded_width))
        out[..., self.scalar_e] = q[..., self.scalar_q]
        pose = q[..., self.pose_q]
        out[..., self.pose_e] = torch.cat(
            (pose[..., :3], quaternion_to_rot6d(pose[..., 3:], check=check)), dim=-1
        )
        return out


def conjugate(quaternion: torch.Tensor) -> torch.Tensor:
    return torch.cat((quaternion[..., :1], -quaternion[..., 1:]), dim=-1)


def rotation_log(quaternion: torch.Tensor) -> torch.Tensor:
    """Rotation vector of the shortest rotation a (not necessarily unit) quaternion represents."""
    quaternion = torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)
    vector = quaternion[..., 1:]
    norm = vector.norm(dim=-1, keepdim=True)
    # atan2(|v|, w) / |v| stays accurate as |v| -> 0; a zero rotation gives zero.
    angle = 2 * torch.atan2(norm, quaternion[..., :1])
    return vector * (angle / norm.clamp_min(torch.finfo(quaternion.dtype).tiny))
