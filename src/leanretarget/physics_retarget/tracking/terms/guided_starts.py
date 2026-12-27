"""Success-guided starts of a vectorized task: who started where, and how each window ended."""

from __future__ import annotations

import numpy as np
import torch


class GuidedStartWindows:
    """Attribute each ordinary episode's local window to its start frame, exactly once.

    A window succeeds at the demonstration end or after ``horizon`` unassisted steps (``None``:
    only at the end). With a horizon the episode may go on; its window is recorded when the
    horizon is reached and ignored afterwards.
    """

    def __init__(self, sampler, num_envs: int, horizon: int | None, device, diagnostics=None):
        self.sampler = sampler
        self.horizon = horizon
        self.diagnostics = diagnostics  # SegmentDiagnostics, or None.
        self.active = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.starts = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.skipped_truncations = 0
        self._resets = dict.fromkeys(("count", "zero_count", "frame_sum"), 0)
        self._windows = dict.fromkeys(("outcome", "success", "horizon_success", "censored"), 0)

    def assign(self, ids, starts, ordinary) -> None:
        """Start new windows at the sampled target frames, also when roll-in starts earlier."""
        self.starts[ids] = starts
        self.active[ids] = ordinary

    def count_resets(self, frames) -> None:
        """Count the physical reset frames, which roll-in moves before the sampled target."""
        frames = frames.cpu().numpy()
        self._resets["count"] += len(frames)
        self._resets["zero_count"] += int(np.count_nonzero(frames == 0))
        self._resets["frame_sum"] += int(frames.sum())

    def record_ended(self, *, done, truncated, demo_end, failed, steps, unassisted_steps) -> None:
        """Record the windows of episodes that end with this step, before their reset."""
        eligible = done & self.active & (steps > 0)
        if self.horizon is not None:
            # Nonterminal successes were already recorded at the boundary.
            eligible = eligible & (unassisted_steps <= self.horizon)
            horizon_reached = unassisted_steps == self.horizon
            success = ~failed & (demo_end | horizon_reached)
            observed = eligible & (failed | success)
            censored = eligible & ~observed
            for name, mask in (
                ("outcome", observed), ("success", observed & success),
                ("horizon_success", observed & success & horizon_reached & ~demo_end),
                ("censored", censored),
            ):
                self._windows[name] += int(torch.count_nonzero(mask))
        else:
            success = ~failed & demo_end
            censored = eligible & truncated & ~demo_end & ~failed
            observed = eligible & ~censored
        self._record(observed, success, censored)
        self.skipped_truncations = int(torch.count_nonzero(censored & truncated))

    def record_reached_horizon(self, *, ended, failed, unassisted_steps) -> None:
        """Record windows completed by episodes that go on; ended ones are recorded already."""
        if self.horizon is None:
            return
        reached = self.active & (unassisted_steps == self.horizon) & ~(ended | failed)
        count = self._record(reached, reached, torch.zeros_like(reached))
        for name in ("outcome", "success", "horizon_success"):
            self._windows[name] += count

    def _record(self, observed, success, censored) -> int:
        if self.diagnostics is not None:
            self.diagnostics.record_starts(
                self.starts, observed & success, observed & ~success, censored,
            )
        ids = observed.nonzero().flatten()
        self.sampler.finish(self.starts[ids].cpu().numpy(), success[ids].cpu().numpy())
        return len(ids)

    def pop_log(self, full_sequence_probability: float) -> dict:
        """Reset, window and distribution tags; starts a new window."""
        resets, self._resets = self._resets, dict.fromkeys(self._resets, 0)
        result = {
            "Sampling/reset_count": resets["count"],
            "Sampling/reset_zero_count": resets["zero_count"],
        }
        if resets["count"]:
            result["Sampling/reset_frame_mean"] = resets["frame_sum"] / resets["count"]
            result["Sampling/reset_zero_fraction"] = resets["zero_count"] / resets["count"]
        p, q = self.sampler.success_rates(), self.sampler.probabilities()
        if full_sequence_probability:
            result["Sampling/success_guided_sampling_start_zero_probability"] = float(q[0])
            q = (1 - full_sequence_probability) * q
            q[0] += full_sequence_probability
        visited = self.sampler.counts > 0
        result.update({
            "Sampling/visited_frame_fraction": float(visited.mean()),
            "Sampling/visited_success_mean": float(p[visited].mean()) if visited.any() else 0.0,
            "Sampling/effective_start_count": float(1.0 / np.sum(q * q)),
            "Sampling/max_start_probability": float(q.max()),
            "Sampling/start_zero_probability": float(q[0]),
            "Sampling/start_zero_success_rate": float(p[0]),
            "Sampling/moderate_success_mass": float(q[visited & (p >= 0.2) & (p <= 0.8)].sum()),
        })
        if self.horizon is not None:
            windows, self._windows = self._windows, dict.fromkeys(self._windows, 0)
            result.update({
                f"Sampling/window_{name}_count": count for name, count in windows.items()
            })
            if windows["outcome"]:
                result["Sampling/window_success_rate"] = windows["success"] / windows["outcome"]
        return result
