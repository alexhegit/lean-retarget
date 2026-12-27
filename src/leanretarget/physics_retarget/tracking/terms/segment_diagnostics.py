"""Windowed training outcomes by reset frame and failures by reward target frame."""

from __future__ import annotations

import numpy as np
import torch

FAILURE_REASONS = (
    "object_deviation", "object_orientation", "object_joint",
    "table_contact", "fingertip_deviation", "wrist_deviation", "wrist_orientation",
    "non_finite_observation",
)


class SegmentDiagnostics:
    """Keep integer counts on the task device; copy only at log boundaries.

    Start outcomes follow the sampler's short-episode horizon. Transition counts split
    short and full episodes, and use the reward target before autoreset.
    """

    def __init__(self, frame_count: int, task_fps: float, horizon: int | None, device):
        self.task_fps = task_fps
        self.horizon = horizon
        self.frame_count = frame_count
        self.start_counts = torch.zeros((3, frame_count - 1), dtype=torch.int64, device=device)
        self.transition_counts = torch.zeros(
            (2 + len(FAILURE_REASONS), 2 * frame_count), dtype=torch.int64, device=device,
        )

    def record_starts(self, starts, success, failure, censored):
        weights = torch.stack((success, failure, censored)).to(torch.int64)
        # The final frame is a valid validation target but has no outgoing control step.
        indices = torch.where(success | failure | censored, starts, 0)
        self.start_counts.scatter_add_(1, indices[None].expand_as(weights), weights)

    def record_transitions(self, indices, training, full, failed, reasons):
        weights = torch.stack((training, training & failed, *(
            training & reasons[name] for name in FAILURE_REASONS
        ))).to(torch.int64)
        # Flatten the role/frame axes, without selecting a variable-size batch.
        target = full.to(torch.int64) * self.frame_count + indices
        self.transition_counts.scatter_add_(1, target[None].expand_as(weights), weights)

    def pop(self, sampler) -> dict[str, np.ndarray]:
        starts = self.start_counts.cpu().numpy().copy()
        transitions = self.transition_counts.cpu().numpy().copy().reshape(-1, 2, self.frame_count)
        self.start_counts.zero_()
        self.transition_counts.zero_()
        counts = sampler.counts.copy()
        rates = sampler.success_rates().copy()
        rates[counts == 0] = np.nan
        return {
            "reference_time_s": np.arange(transitions.shape[-1]) / self.task_fps,
            "success_horizon_steps": np.asarray(-1 if self.horizon is None else self.horizon),
            "start_success_count": starts[0],
            "start_failure_count": starts[1],
            "start_censored_count": starts[2],
            "success_guided_sampling_success_rate": rates,
            "success_guided_sampling_sample_count": counts,
            "episode_roles": np.asarray(["short", "full"]),
            "visit_count": transitions[0],
            "failure_count": transitions[1],
            "failure_reason_count": transitions[2:].transpose(1, 0, 2),
            "failure_reasons": np.asarray(FAILURE_REASONS),
        }
