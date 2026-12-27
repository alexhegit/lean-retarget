"""Options of the iLQR planner."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ILQROptions:
    iterations: int = 2
    # Position tracking per finger joint and rad^2; robot scales weigh the other DOFs.
    joint_position_weight: float = 0.02 / 22
    # Velocity tracking per finger joint and (rad/s)^2; robot scales weigh the other DOFs.
    joint_velocity_weight: float = 1e-5 / 56
    terminal_weight: float = 1.0  # Multiplier on the final tracking sample.
    control_acceleration_weight: float = 0.0
    regularization: float = 1e-4
    min_regularization: float = 1e-8
    max_regularization: float = 1e8
    regularization_retries: int = 6
    line_search_steps: int = 8
    relative_tolerance: float = 1e-6
    # hand: keep each robot tree coupled; finger: separate blocks per finger, an approximation.
    backward_blocks: str = "hand"

    def __post_init__(self):
        if self.backward_blocks not in {"hand", "finger"}:
            raise ValueError("backward_blocks must be hand or finger")
        for name in ("iterations", "regularization_retries", "line_search_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "regularization",
            "min_regularization",
            "max_regularization",
            "relative_tolerance",
        ):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not self.min_regularization <= self.regularization <= self.max_regularization:
            raise ValueError("initial regularization must be within its limits")
        for name in (
            "joint_position_weight",
            "joint_velocity_weight",
            "terminal_weight",
            "control_acceleration_weight",
        ):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
