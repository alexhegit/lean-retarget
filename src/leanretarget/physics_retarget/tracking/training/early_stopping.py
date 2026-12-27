"""Per-sequence FlashSAC checkpoint selection, independent of the simulator.

Training applies one rule while it runs. The same rule can be replayed on the recorded
validations of a longer training to find where it would have stopped and what it would have
delivered (``scripts/select_checkpoints.py``).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

RATES = ("sr_mean", "sr_max", "sr_obj_mean", "sr_obj_max")


@dataclass(frozen=True)
class Candidate:
    iteration: int
    checkpoint: str
    auc10_all: float
    # The lowest of the four success rates over the validation rollouts.
    success_rate: float

    @classmethod
    def from_row(cls, row: dict) -> Candidate:
        """One line of ``validation.jsonl``."""
        rate = min(row["success_counts"][name] for name in RATES) / row["num_rollouts"]
        return cls(row["iteration"], row["checkpoint"], row["auc10_all"], rate)


@dataclass(frozen=True, kw_only=True)
class StoppingRule:
    """Stop once the best AUC gained at most ``max_auc_gain_pp`` over the last ``window``
    validations, not before ``min_iterations``. ``window=0`` ignores the gain.

    ``qualify`` names the checkpoint that must meet the success rate for training to stop: the
    ``"current"`` one or ``"any"`` so far. Either way the delivered checkpoint is the one with
    the highest AUC among those that met it, or among all when none did.

    ``consecutive`` validations in a row must each meet all of this for training to stop.
    """

    required_success_rate: float
    window: int
    max_auc_gain_pp: float
    min_iterations: int
    qualify: str
    consecutive: int

    def __post_init__(self):
        for name in ("window", "min_iterations"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"early_stopping.{name} must be a nonnegative integer")
        if type(self.consecutive) is not int or self.consecutive < 1:
            raise ValueError("early_stopping.consecutive must be a positive integer")
        for name in ("required_success_rate", "max_auc_gain_pp"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"early_stopping.{name} must be finite")
        if not 0 <= self.required_success_rate <= 1 or self.max_auc_gain_pp < 0:
            raise ValueError("early_stopping requires a rate in [0, 1] and nonnegative gain")
        if self.qualify not in ("current", "any"):
            raise ValueError("early_stopping.qualify must be current or any")

    def qualified(self, candidate: Candidate) -> bool:
        return candidate.success_rate >= self.required_success_rate

    def _met(self, history: Sequence[Candidate]) -> bool:
        """Whether the latest validation meets the criterion, apart from ``consecutive``."""
        if len(history) <= self.window or history[-1].iteration < self.min_iterations:
            return False
        earlier = history[: len(history) - self.window]
        if _best(history).auc10_all - _best(earlier).auc10_all > self.max_auc_gain_pp:
            return False
        return any(map(self.qualified, history[-1:] if self.qualify == "current" else history))

    def _streak(self, history: Sequence[Candidate], count: int) -> bool:
        """Whether each of the latest ``count`` validations met the criterion when it ran."""
        return len(history) >= count and all(
            self._met(history[: len(history) - back]) for back in range(count)
        )

    def delivery(self, history: Sequence[Candidate]) -> Candidate | None:
        """The checkpoint delivered if training stops at the latest validation, else None."""
        return self.choose(history) if self._streak(history, self.consecutive) else None

    def may_stop_next(self, history: Sequence[Candidate]) -> bool:
        """Whether the next validation is likely to stop training, so its verdict is awaited."""
        return self.qualified(history[-1]) and self._streak(history, self.consecutive - 1)

    def choose(self, history: Sequence[Candidate]) -> Candidate | None:
        """The highest AUC among the qualified checkpoints, or among all when none is."""
        return _best([c for c in history if self.qualified(c)] or history)

    def replay(self, history: Sequence[Candidate]) -> tuple[Candidate, Candidate, bool]:
        """Where the rule stops, what it delivers, and whether it stopped before the end."""
        for count in range(1, len(history) + 1):
            if (chosen := self.delivery(history[:count])) is not None:
                return history[count - 1], chosen, True
        chosen = self.choose(history)
        if chosen is None:
            raise ValueError("No validated checkpoint")
        return history[-1], chosen, False


def _best(candidates: Sequence[Candidate]) -> Candidate | None:
    """The highest AUC, the earliest of equals."""
    return max(candidates, key=lambda c: c.auc10_all, default=None)


@dataclass(frozen=True, kw_only=True)
class EarlyStopping(StoppingRule):
    enabled: bool
    asynchronous: bool
    interval: int
    start_iteration: int
    physics_hz: int
    num_rollouts: int
    # Amplitudes of the held object disturbance during validation; None validates without it.
    disturbance: Mapping[str, float] | None

    def __post_init__(self):
        super().__post_init__()
        if self.disturbance is not None:
            from ..terms.randomization import DISTURBANCE_AMPLITUDES, disturbance_amplitudes

            if set(self.disturbance) != set(DISTURBANCE_AMPLITUDES):
                raise ValueError(f"early_stopping.disturbance requires {DISTURBANCE_AMPLITUDES}")
            object.__setattr__(self, "disturbance", disturbance_amplitudes(self.disturbance))
        for name in ("enabled", "asynchronous"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"early_stopping.{name} must be boolean")
        for name in ("interval", "start_iteration", "physics_hz", "num_rollouts"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"early_stopping.{name} must be a positive integer")

    def iterations(self, budget: int) -> set[int]:
        return {*range(self.start_iteration, budget, self.interval), budget}


@dataclass
class Selection:
    options: EarlyStopping
    history: list[Candidate] = field(default_factory=list)
    # The checkpoint to deliver once the rule has stopped training.
    delivered: Candidate | None = None

    @property
    def best(self) -> Candidate | None:
        return _best(self.history)

    def remember(self, candidate: Candidate) -> None:
        """Append a restored or newly evaluated candidate without applying the rule."""
        if not 0 <= candidate.auc10_all <= 100:
            raise ValueError("Validation requires a finite AUC10-All in [0, 100]")
        self.history.append(candidate)

    def observe(self, candidate: Candidate) -> float | None:
        """Apply the rule to a new candidate; return its AUC gain over the previous best."""
        if self.delivered is not None:
            raise RuntimeError("Checkpoint selection already stopped")
        gain = candidate.auc10_all - self.best.auc10_all if self.history else None
        self.remember(candidate)
        self.delivered = self.options.delivery(self.history)
        return gain

    def summary(self, stop_iteration: int) -> dict:
        chosen = self.delivered or self.options.choose(self.history)
        if chosen is None:
            raise RuntimeError("FlashSAC completed without a validated checkpoint")
        return {
            "stop_iteration": stop_iteration,
            "selected_iteration": chosen.iteration,
            "selected_checkpoint": chosen.checkpoint,
            "selected_auc10_all": chosen.auc10_all,
            "selection_reason": "early_stopping" if self.delivered else "best_auc_at_budget",
            "validation_count": len(self.history),
        }


def milestone_name(iteration: int) -> str:
    return f"iter-{iteration}"


def report_milestone(candidate: Candidate) -> None:
    """Tell h2r-bench ``time-stage`` that training could have stopped at this validation."""
    if events := os.environ.get("H2R_BUILD_EVENTS"):
        event = {"name": milestone_name(candidate.iteration), "artifact": candidate.checkpoint}
        with open(events, "a") as stream:
            stream.write(json.dumps(event) + "\n")
