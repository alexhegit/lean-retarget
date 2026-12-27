"""Hand tracking reward configuration: wrist SE(3) and finger joints against the reference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import radians

import numpy as np

# Tracked quantity -> (Hydra scale field, reward input with its error).
_POSITION = {
    "wrist_position": ("scale_m", "wrist_position_error"),
    "wrist_orientation": ("scale_deg", "wrist_orientation_error"),
    "finger_joint": ("scale_rad", "finger_joint_error"),
}
_VELOCITY = {
    "wrist_linear": ("scale_m_s", "wrist_linear_velocity_error"),
    "wrist_angular": ("scale_rad_s", "wrist_angular_velocity_error"),
    "finger_joint": ("scale_rad_s", "finger_velocity_error"),
}
HAND_KERNELS = {
    "position_exp": _POSITION, "position_quadratic": _POSITION, "velocity": _VELOCITY,
}


@dataclass(frozen=True, slots=True)
class HandTrackingTerm:
    """One enabled term, in [0, 1] before weighting; ``scale`` is in m, rad or per second."""

    kernel: str
    quantity: str
    weight: float
    scale: float

    @property
    def name(self) -> str:
        return f"hand_{self.kernel}_{self.quantity}"

    @property
    def error(self) -> str:
        """The reward input this term scores."""
        return HAND_KERNELS[self.kernel][self.quantity][1]


def _exact(value: object, keys, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != set(keys):
        raise ValueError(f"{label} requires exactly {sorted(keys)}")
    return value


def _number(value: object, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not np.isfinite(float(value)) or float(value) < 0.0 or (
        positive and float(value) == 0.0
    ):
        raise ValueError(f"{label} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def hand_tracking_from_mapping(value: Mapping[str, object]) -> tuple[HandTrackingTerm, ...]:
    """Parse ``reward.hand_tracking``; terms with weight 0 are left out."""
    label = "reward.hand_tracking"
    value = _exact(value, ("position", "velocity"), label)
    position = _exact(value["position"], ("exp", "quadratic"), f"{label}.position")
    terms = []
    for kernel, key, block in (
        ("position_exp", "position.exp", position["exp"]),
        ("position_quadratic", "position.quadratic", position["quadratic"]),
        ("velocity", "velocity", value["velocity"]),
    ):
        quantities = HAND_KERNELS[kernel]
        block = _exact(block, quantities, f"{label}.{key}")
        for quantity, (scale_field, _error) in quantities.items():
            path = f"{label}.{key}.{quantity}"
            term = _exact(block[quantity], ("weight", scale_field), path)
            weight = _number(term["weight"], f"{path}.weight")
            scale = _number(term[scale_field], f"{path}.{scale_field}", positive=True)
            if scale_field == "scale_deg":
                scale = radians(scale)
            if weight > 0.0:
                terms.append(HandTrackingTerm(kernel, quantity, weight, scale))
    return tuple(terms)


def joint_target_acceleration_from_mapping(value: Mapping[str, object]) -> dict[str, float]:
    """Weights of the enabled ``reward.joint_target_acceleration`` costs, by name."""
    label = "reward.joint_target_acceleration"
    value = _exact(value, ("absolute", "relative"), label)
    weights = {name: _number(value[name], f"{label}.{name}") for name in ("absolute", "relative")}
    return {name: weight for name, weight in weights.items() if weight > 0.0}
