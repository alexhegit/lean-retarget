"""Device-local quaternion operations for the TRACKING runtime."""

import torch


def quaternion_multiply(first, second):
    w1, x1, y1, z1 = first.unbind(-1)
    w2, x2, y2, z2 = second.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def rotate_vectors_wxyz(quaternion, vectors):
    unit = quaternion / quaternion.norm(dim=-1, keepdim=True)
    xyz, values = torch.broadcast_tensors(unit[..., 1:], vectors)
    twice = 2 * torch.linalg.cross(xyz, values)
    return values + unit[..., :1] * twice + torch.linalg.cross(xyz, twice)


def quaternion_rotation_error(current, target):
    current = current / current.norm(dim=-1, keepdim=True)
    target = target / target.norm(dim=-1, keepdim=True)
    inverse = torch.cat((current[..., :1], -current[..., 1:]), dim=-1)
    relative = quaternion_multiply(target, inverse)
    relative = torch.where(relative[..., :1] < 0, -relative, relative)
    norm = relative[..., 1:].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(norm, relative[..., :1].clamp(0, 1))
    return relative[..., 1:] * angle / norm.clamp_min(torch.finfo(current.dtype).eps)


def without_axis_rotation(current, target, axis):
    """``current`` with its rotation about the body ``axis``, relative to ``target``, taken out.

    The axis keeps its direction, and the remaining angle to the target is the angle between
    the two axes. For objects that look the same when they turn about this axis.
    """
    current = current / current.norm(dim=-1, keepdim=True)
    target = target / target.norm(dim=-1, keepdim=True)
    current, target = torch.broadcast_tensors(current, target)
    relative = quaternion_multiply(
        torch.cat((target[..., :1], -target[..., 1:]), dim=-1), current
    )
    # Swing-twist: relative = swing * twist, and the twist is about the axis.
    along = (relative[..., 1:] * axis).sum(-1, keepdim=True)
    norm = torch.sqrt(relative[..., :1].square() + along.square())
    # An axis that points the other way has no defined twist; the pose stays as it is.
    defined = norm > 1e-4
    norm = torch.where(defined, norm, torch.ones_like(norm))
    inverse_twist = torch.cat((
        torch.where(defined, relative[..., :1] / norm, torch.ones_like(norm)),
        torch.where(defined, -along / norm, torch.zeros_like(norm)) * axis,
    ), dim=-1)
    return quaternion_multiply(current, inverse_twist)


def quaternion_from_rotvec(vector):
    angle = vector.norm(dim=-1, keepdim=True)
    return torch.cat(
        (torch.cos(angle / 2), vector * (0.5 * torch.sinc(angle / (2 * torch.pi)))), -1
    )


def reference_indices(steps, count, starts):
    """Reference frame of each environment, held at the last one."""
    return (steps + starts).clamp(0, count - 1)
