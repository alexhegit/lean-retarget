"""Outcomes of ended training episodes, counted until the next log window."""

from __future__ import annotations

import torch

# Terminations on the robot hand's deviation from the kinematic reference.
HAND_FAILURES = ("fingertip_deviation", "wrist_deviation", "wrist_orientation")
FAILURE_REASONS = (
    "object_deviation", "object_orientation", "object_joint", "fingertip_table_contact",
    *HAND_FAILURES, "non_finite_observation",
)
OUTCOMES = (
    *FAILURE_REASONS, "success_at_horizon", "success_at_demo_end", "failure", "censored",
)
# Entries of ``count_outcomes``, in order.
OUTCOME_COUNTS = (
    "ended", *OUTCOMES, "full", "full_success", "full_failure", "full_censored", "completion",
)


def count_outcomes(
    masks, *, done, training, full_sequence, failed, steps, unassisted_steps, horizon,
    control_steps,
) -> torch.Tensor:
    """Reduce the rows that end with this step to one vector of ``OUTCOME_COUNTS``.

    Ordinary episodes succeed at the demonstration end or at the collector ``horizon``,
    full-sequence episodes only at the end; a failure in the same step wins. ``completion``
    sums the tracked fraction of the completed full-sequence episodes. Nothing is read on the
    host, so a captured step can run it.
    """
    ordinary = done & training & ~full_sequence & (steps > 0)
    full = done & full_sequence
    success = ~failed & masks["demo_end"]
    if horizon is not None:
        success = ~failed & (masks["demo_end"] | (unassisted_steps >= horizon))
    outcomes = {
        **{name: masks[name] for name in FAILURE_REASONS if name in masks},
        "fingertip_table_contact": masks["table_contact"],
        "success_at_horizon": success & ~masks["demo_end"],
        "success_at_demo_end": success & masks["demo_end"],
        "failure": failed,
        "censored": ~success & ~failed,
    }
    full_success = full & outcomes["success_at_demo_end"]
    full_failure = full & failed
    observed = full_success | full_failure
    completion = torch.where(
        observed, (unassisted_steps - failed.to(torch.int64)) / control_steps, 0.0,
    ).clamp(0, 1).sum()
    counts = torch.stack((
        ordinary, *(ordinary & outcomes[name] for name in OUTCOMES),
        full, full_success, full_failure, full & ~observed,
    )).count_nonzero(dim=1)
    return torch.cat((counts.to(torch.float32), completion[None]))


class EpisodeLog:
    """Host counters behind the episode tags; ``pop`` starts a new window."""

    def __init__(self) -> None:
        self.episodes = dict.fromkeys(("ended", *OUTCOMES), 0)
        # Full sequences: this window, and since the start of the training.
        self.full = dict.fromkeys(("success", "failure", "censored", "completion_sum"), 0)
        self.full_totals = dict.fromkeys(("success", "failure", "censored"), 0)
        self.mixture = dict.fromkeys(
            ("full_reset", "recipe_reset", "full_transition", "recipe_transition"), 0
        )
        self.roll_in = dict.fromkeys(
            ("ended_attempt", "reached_target", "roll_in_failure", "post_target_success",
             "post_target_failure", "censored"), 0,
        )

    def record(self, values) -> int:
        """Add one step's ``count_outcomes``, read on the host; return the full sequences ended."""
        counts = dict(zip(OUTCOME_COUNTS, values, strict=True))
        for name in self.episodes:
            self.episodes[name] += int(counts[name])
        for name in self.full_totals:
            self.full[name] += int(counts[f"full_{name}"])
            self.full_totals[name] += int(counts[f"full_{name}"])
        self.full["completion_sum"] += counts["completion"]
        return int(counts["full"])

    def record_roll_in(self, *, ended, reached, success, failed) -> None:
        """Split ended episodes by whether they reached the sampled target frame."""
        for name, mask in (
            ("ended_attempt", ended),
            ("reached_target", ended & reached),
            ("roll_in_failure", ended & ~reached & failed),
            ("post_target_success", ended & reached & success),
            ("post_target_failure", ended & reached & failed),
            ("censored", ended & ~success & ~failed),
        ):
            self.roll_in[name] += int(mask.sum())

    def censor_full(self, count: int) -> None:
        """Count full sequences that were interrupted without an outcome."""
        self.full["censored"] += count
        self.full_totals["censored"] += count

    def pop(self, *, full_active: int | None = None, roll_in: bool = False) -> dict:
        """Counts and episode-weighted rates of this window.

        ``full_active`` is the number of running full sequences, ``None`` without them.
        """
        counts, self.episodes = self.episodes, dict.fromkeys(self.episodes, 0)
        success = counts["success_at_horizon"] + counts["success_at_demo_end"]
        observed = success + counts["failure"]
        result = {
            "Diagnostics/Episode/ended_count": counts["ended"],
            "Episode/completed_count": observed,
            **{f"Diagnostics/Episode/{name}_count": counts[name] for name in
               ("success_at_horizon", "success_at_demo_end", "failure", "censored")},
            **{f"Diagnostics/Episode/failure_reason/{name}_count": counts[name]
               for name in FAILURE_REASONS},
        }
        if observed:
            result["Episode/success_rate"] = success / observed
            result["Diagnostics/Episode/failure_rate"] = counts["failure"] / observed
            for name in FAILURE_REASONS:
                result[f"Diagnostics/Episode/failure_reason/{name}_rate"] = counts[name] / observed
        if full_active is not None:
            # Separate from ordinary episodes, whose tags are the same without a horizon.
            counts, self.full = self.full, dict.fromkeys(self.full, 0)
            completed = counts["success"] + counts["failure"]
            for name in ("success", "failure", "censored"):
                result[f"Diagnostics/Episode/full_{name}_count"] = counts[name]
            result["Episode/full_completed_count"] = completed
            result["Diagnostics/Episode/full_active_count"] = full_active
            if completed:
                result["Episode/full_success_rate"] = counts["success"] / completed
                result["Episode/full_completion_fraction"] = counts["completion_sum"] / completed
            for name, count in self.mixture.items():
                result[f"Sampling/{name}_count"] = count
            self.mixture = dict.fromkeys(self.mixture, 0)
        if roll_in:
            counts, self.roll_in = self.roll_in, dict.fromkeys(self.roll_in, 0)
            result.update({f"RollIn/{name}_count": count for name, count in counts.items()})
            if counts["ended_attempt"]:
                result["RollIn/reached_target_rate"] = (
                    counts["reached_target"] / counts["ended_attempt"]
                )
            post_target = counts["post_target_success"] + counts["post_target_failure"]
            if post_target:
                result["RollIn/post_target_success_rate"] = (
                    counts["post_target_success"] / post_target
                )
            if observed := post_target + counts["roll_in_failure"]:
                result["RollIn/attempt_success_rate"] = counts["post_target_success"] / observed
        return result
