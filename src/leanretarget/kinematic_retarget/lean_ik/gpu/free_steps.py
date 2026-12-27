"""Optimized free bodies: a base pose among the locked positions plus six optimized steps.

The pose of such a body is ``p = p_base + d``, ``R = R_base Exp(r)`` (see ``model.kinematics``).
The solvers treat d and r as ordinary scalar columns. They stay exact coordinates of the motion
since the base as long as the base is the pose the steps are measured from: the previous frame in
the sequential solve, the frame's own pose in the trajectory solve. ``fold`` moves steps into the
base; ``difference`` measures the displacement between two poses in the same six coordinates.
"""

import numpy as np
import torch


def _multiply(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def _exp(r):
    """Unit wxyz quaternion of a rotation vector."""
    angle = r.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    # sin(angle/2)/angle, with its series near zero.
    scale = torch.where(
        angle < 1e-6, 0.5 - angle.square() / 48, torch.sin(half) / angle.clamp_min(1e-12)
    )
    return torch.cat([torch.cos(half), scale * r], dim=-1)


def _log(q):
    """Rotation vector of a wxyz quaternion, along the shortest arc."""
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    vector = q[..., 1:]
    sine = vector.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sine, q[..., :1])
    near_zero = 2 / q[..., :1].clamp_min(1e-12)
    scale = torch.where(sine < 1e-9, near_zero, angle / sine.clamp_min(1e-12))
    return scale * vector


class FreeSteps:
    """Positions of every optimized free body of an exported model."""

    def __init__(self, exported, device):
        steps = exported.get("stepindex")
        bodies = np.flatnonzero(steps >= 0) if steps is not None else np.empty(0, int)
        base = exported["qindex"][bodies][:, None] + np.arange(7)  # wxyz, xyz
        columns = exported["optindex"][bodies][:, None] + np.arange(6)  # d, r
        self.base = torch.as_tensor(base, device=device, dtype=torch.int64)
        self.columns = torch.as_tensor(columns, device=device, dtype=torch.int64)

    def __bool__(self):
        return bool(len(self.base))

    def poses(self, locked, x):
        """Orientation (..., bodies, 4) and position (..., bodies, 3) of the stepped bodies."""
        base, step = locked[..., self.base], x[..., self.columns]
        return _multiply(base[..., :4], _exp(step[..., 3:])), base[..., 4:] + step[..., :3]

    def fold(self, locked, x):
        """Make the stepped poses the new base, in place, and reset the steps to zero."""
        orientation, position = self.poses(locked, x)
        orientation = orientation / orientation.norm(dim=-1, keepdim=True)
        locked[..., self.base] = torch.cat([orientation, position], dim=-1)
        x[..., self.columns] = 0

    def replace(self, displacement, locked, x, other_locked, other_x):
        """Put the motion from the other poses to these into the step columns of ``displacement``."""
        orientation, position = self.poses(locked, x)
        other_orientation, other_position = self.poses(other_locked, other_x)
        inverse = other_orientation * other_orientation.new_tensor([1.0, -1.0, -1.0, -1.0])
        turn = _log(_multiply(inverse, orientation))
        displacement = displacement.clone()
        displacement[..., self.columns] = torch.cat([position - other_position, turn], dim=-1)
        return displacement
