"""Per-step isolation of numerical failures in the method's training task."""

from __future__ import annotations

import torch


class NumericalStep:
    """Accumulate bad rows without changing simulator state or batch ordering."""

    def __init__(self, num_envs, device):
        self.bad = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.fields = {}
        # The packed physics table scanned by ``check_physics`` and its columns.
        self.packed = None
        self.columns = {}

    def check(self, name, value, *, quaternion=False):
        if value is None:
            return
        if value.shape[0] != len(self.bad):
            raise ValueError(f"{name} must match environment batch")
        invalid = ~torch.isfinite(value).reshape(len(self.bad), -1).all(1)
        if quaternion:
            norm = value.norm(dim=-1)
            valid = torch.isfinite(norm) & (norm > torch.finfo(value.dtype).eps)
            invalid |= ~valid.reshape(len(self.bad), -1).all(1)
        self.bad |= invalid
        self.fields[name] = invalid

    def field_masks(self):
        """Per-name invalid-row masks of every check, the packed physics scan included."""
        masks = dict(self.fields)
        if self.packed is not None:
            invalid = ~torch.isfinite(self.packed)
            for name, (start, stop, shape) in self.columns.items():
                columns = self.packed[:, start:stop]
                mask = invalid[:, start:stop].any(1)
                if name == "object_root_pose" or name.startswith("track_quat_w_"):
                    pose = columns.unflatten(1, shape) if shape else columns
                    norm = pose[..., 3:].norm(dim=-1)
                    invalid_quat = ~(torch.isfinite(norm) & (norm > torch.finfo(norm.dtype).eps))
                    invalid_quat = invalid_quat.reshape(len(self.bad), -1).any(1)
                    if name == "object_root_pose":
                        masks["object_root_quat"] = invalid_quat
                    else:
                        mask |= invalid_quat
                masks[name] = mask
        return masks

    def replace(self, value, fallback=0.0):
        if value is None:
            return None
        mask = self.bad.reshape((-1,) + (1,) * (value.ndim - 1))
        return torch.where(mask, fallback, value)

    def clean(self, name, value, *, fallback=0.0, quaternion=False):
        self.check(name, value, quaternion=quaternion)
        return self.replace(value, fallback)


def check_physics(numerics, values):
    """Flag non-finite state, poses and sensors, plus invalid tracked quaternions.

    Every value is scanned through one packed ``[rows, width]`` table: one
    ``isfinite`` row reduction for all names and one norm check for all tracked
    quaternions, instead of four kernels per name. The table stays on
    ``numerics`` for ``finite_physics`` and the failure dump.
    """
    rows = len(numerics.bad)
    if not values:
        return
    packed, columns, quaternions = [], {}, []
    offset = 0
    for name, value in values.items():
        width = value[0].numel()
        columns[name] = (offset, offset + width, tuple(value.shape[1:]))
        packed.append(value.reshape(rows, width))
        offset += width
        if name == "object_root_pose" or name.startswith("track_quat_w_"):
            quat = value[..., 3:] if name == "object_root_pose" else value
            quaternions.append(quat.reshape(rows, -1, 4))
    table = torch.cat(packed, dim=1)
    numerics.bad |= ~torch.isfinite(table).all(1)
    if quaternions:
        norm = torch.linalg.vector_norm(torch.cat(quaternions, dim=1), dim=-1)
        numerics.bad |= ~(torch.isfinite(norm) & (norm > torch.finfo(norm.dtype).eps)).all(1)
    numerics.packed, numerics.columns = table, columns


_IDENTITY_QUATERNION = {}


def identity_quaternion(value):
    """Unit wxyz quaternion on ``value``'s device and dtype (one host upload per kind)."""
    key = (value.device, value.dtype)
    quat = _IDENTITY_QUATERNION.get(key)
    if quat is None:
        quat = _IDENTITY_QUATERNION[key] = value.new_tensor([1, 0, 0, 0])
    return quat


def _fallback_value(name, value, fallback):
    """Entity default when ``fallback`` lists the name, else a unit quaternion or zero."""
    if name in fallback:
        return fallback[name]
    return identity_quaternion(value) if name.startswith("track_quat_w_") else 0.0


def physics_fallbacks(values, fallback):
    """Legal replacement for every read value: entity defaults, unit quaternions or zero."""
    return {name: _fallback_value(name, value, fallback) for name, value in values.items()}


def finite_physics(numerics, values, fallback):
    """Use legal temporary states from ``fallback``; leave live backend tensors untouched.

    One ``where`` on the packed table replaces every value of the bad rows; the
    returned names are views into that table.
    """
    rows = len(numerics.bad)
    if not values:
        return {}
    if numerics.packed is None or list(numerics.columns) != list(values):
        check_physics(numerics, values)
    table, columns = numerics.packed, numerics.columns
    replacement = torch.zeros_like(table)
    destinations, sources = [], []
    for name, (start, stop, shape) in columns.items():
        default = _fallback_value(name, values[name], fallback)
        if isinstance(default, torch.Tensor):
            destinations.append(replacement[:, start:stop])
            sources.append(default.expand(rows, *shape).reshape(rows, stop - start))
    torch._foreach_copy_(destinations, sources)
    finite = torch.where(numerics.bad[:, None], replacement, table)
    return {
        name: _unpack(finite[:, start:stop], shape)
        for name, (start, stop, shape) in columns.items()
    }


def _unpack(columns, shape):
    """The view of one packed value with its original per-row shape."""
    if len(shape) > 1:
        return columns.unflatten(1, shape)
    return columns if shape else columns[:, 0]
