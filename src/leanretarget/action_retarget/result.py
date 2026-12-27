"""Action-stage results and planner statistics."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ActionRetargetResult:
    timestamps: np.ndarray
    controls: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    diagnostics: dict


@dataclass
class PlanStats:
    iterations: int = 0
    linearizations: int = 0
    linearization_seconds: float = 0.0
    accepted_updates: int = 0
    rejected_updates: int = 0
    regularization_retries: int = 0
    backward_failures: int = 0
    updates: list = field(default_factory=list)
    planning_seconds: float = 0.0


@dataclass
class RunResult:
    """Nominal and optimized replays of one action-retarget run."""

    nominal: ActionRetargetResult
    result: ActionRetargetResult
    replay_qpos_max_abs_error: float
    replay_qvel_max_abs_error: float
    options: dict
