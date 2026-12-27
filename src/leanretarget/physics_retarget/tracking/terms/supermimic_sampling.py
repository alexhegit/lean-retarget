"""SuperMimic return-based reset sampling for the native tracking task.

Port of the official ``ReturnSampler`` (HybridRobotics/supermimic@5fb9229,
``runners/reset_sampling.py``) and the motion command's bin mapping
(mjlab_research@379c55e, ``tasks/tracking/mdp/commands.py``). The reference is
cut into time bins; V[b] is the discounted return measured from bin b along real
training rollouts. The reset distribution mixes a uniform share, a softmax focus
on low-return bins, and a keep share proportional to the focus each bin has
accumulated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import torch

SUPERMIMIC_SAMPLING_FIELDS = frozenset({
    "bin_duration_s", "gamma", "update_horizon_steps", "memory", "steepness",
    "uniform_ratio", "keep_ratio",
})


def validate_supermimic_sampling(options: Mapping[str, object], label: str) -> dict:
    """Validate the lifecycle options; the episode duration is resolved separately."""
    if set(options) != SUPERMIMIC_SAMPLING_FIELDS:
        raise ValueError(f"{label} requires exactly: {sorted(SUPERMIMIC_SAMPLING_FIELDS)}")
    result = dict(options)
    for key in ("update_horizon_steps", "memory"):
        if type(result[key]) is not int or result[key] <= 0:
            raise ValueError(f"{label}.{key} must be a positive integer")
    for key in ("bin_duration_s", "gamma", "steepness", "uniform_ratio", "keep_ratio"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{label}.{key} must be numeric")
        if not math.isfinite(value):
            raise ValueError(f"{label}.{key} must be finite")
        result[key] = float(value)
    if result["bin_duration_s"] <= 0:
        raise ValueError(f"{label}.bin_duration_s must be positive")
    if not 0.0 < result["gamma"] < 1.0:
        raise ValueError(f"{label}.gamma must be in (0, 1)")
    if result["steepness"] < 0:
        raise ValueError(f"{label}.steepness must be non-negative")
    if result["uniform_ratio"] < 0 or result["keep_ratio"] < 0:
        raise ValueError(f"{label}.uniform_ratio and keep_ratio must be non-negative")
    if result["uniform_ratio"] + result["keep_ratio"] >= 1.0:
        raise ValueError(f"{label}.uniform_ratio + keep_ratio must be below one")
    return result


def supermimic_bin_count(frame_count: int, task_fps: float, bin_duration_s: float) -> int:
    """Official ``floor(F / (bin_duration / dt)) + 1``, capped to keep draw intervals nonempty."""
    if frame_count < 2:
        raise ValueError("supermimic_sampling requires at least one reference transition")
    steps = bin_duration_s / (1.0 / task_fps)
    nearest = round(steps)
    if math.isclose(steps, nearest, rel_tol=0, abs_tol=1e-9):
        steps = nearest
    return min(int(frame_count // steps) + 1, frame_count - 1)


def reward_step_ceiling(
    weights: Mapping[str, float], extensions, *, control_dt: float,
) -> float:
    """Upper bound of one ``state.reward``: positive bounded terms times control dt.

    Mirrors ``compute_tracking_reward``: every positive term lies in [0, 1] before
    weighting. Acceleration cost and failure penalty are nonpositive.
    """
    names = [
        "object_keypoint", "object_linear_velocity", "object_angular_velocity",
        "constant_baseline", "action_l2", "action_out_of_bounds",
    ]
    terms = [float(weights[name]) for name in names]
    terms += [
        extensions.object_joint_weight, extensions.object_orientation_weight,
        extensions.contact_event_weight, extensions.contact_distance_weight,
        *(term.weight for term in extensions.hand_tracking),
    ]
    ceiling = sum(max(float(term), 0.0) for term in terms) * control_dt
    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("supermimic_sampling requires a finite positive per-step reward ceiling")
    return ceiling


class SuperMimicReturnSampler:
    """Device-resident return estimator and per-bin reset distribution.

    ``record`` takes one vector step of real transitions; every
    ``update_horizon_steps`` calls it folds the window into V and republishes the
    cached distribution. Invalid transitions never enter V and split their
    environment's return sequence like a manual ``split``.
    """

    def __init__(
        self,
        *,
        frame_count: int,
        task_fps: float,
        num_envs: int,
        max_step_reward: float,
        options: Mapping[str, object],
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
        bin_count: int | None = None,
    ) -> None:
        options = validate_supermimic_sampling(options, "supermimic_sampling")
        self.options = options
        self.frame_count = int(frame_count)
        self.bin_count = (
            supermimic_bin_count(frame_count, task_fps, options["bin_duration_s"])
            if bin_count is None else int(bin_count)
        )
        if not 1 <= self.bin_count <= self.frame_count - 1:
            raise ValueError("supermimic_sampling bin count must be in [1, frame_count - 1]")
        self.device = torch.device(device)
        self.generator = generator
        self.gamma = options["gamma"]
        self.horizon = options["update_horizon_steps"]
        self.v_max = float(max_step_reward) / (1.0 - self.gamma)
        bins = self.bin_count
        self.value = torch.full((bins,), self.v_max, device=self.device)
        self.count = torch.zeros(bins, device=self.device)
        # Summed over the whole run, so float64 keeps the small per-bin terms exact.
        self.effort = torch.zeros(bins, dtype=torch.float64, device=self.device)
        self.focus = torch.full((bins,), 1.0 / bins, device=self.device)
        self.probabilities = torch.full((bins,), 1.0 / bins, device=self.device)
        self.update_count = 0
        shape = (num_envs, self.horizon)
        self._frames = torch.zeros(shape, dtype=torch.long, device=self.device)
        self._rewards = torch.zeros(shape, device=self.device)
        self._failed = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self._clip_end = torch.zeros_like(self._failed)
        self._truncated = torch.zeros_like(self._failed)
        self._valid = torch.zeros_like(self._failed)
        self._cut = torch.zeros_like(self._failed)
        self._cursor = 0
        total = self.frame_count - 1
        edges = torch.arange(bins + 1, device=self.device) * total // bins
        self._low, self._high = edges[:-1], edges[1:]

    def bins(self, frames: torch.Tensor) -> torch.Tensor:
        """Visited frame -> bin, as the motion command bins its failures."""
        return frames * self.bin_count // self.frame_count

    def record(
        self,
        frames: torch.Tensor,
        rewards: torch.Tensor,
        failed: torch.Tensor,
        clip_end: torch.Tensor,
        truncated: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> bool:
        """Buffer one vector step; return True when it published a new distribution.

        ``frames`` is each env's reference frame before the step. Simultaneous flags
        follow the native precedence: failure, then clean reference end, then
        truncation (timeout or local cutoff).
        """
        col = self._cursor
        valid = torch.ones_like(failed) if valid is None else valid
        if col:
            # A valid step followed by an invalid one ends its fragment there.
            self._cut[:, col - 1] |= self._valid[:, col - 1] & ~valid
        self._frames[:, col] = frames
        self._rewards[:, col] = rewards
        self._failed[:, col] = failed
        self._clip_end[:, col] = clip_end & ~failed
        self._truncated[:, col] = truncated & ~failed & ~clip_end
        self._valid[:, col] = valid
        self._cursor += 1
        if self._cursor < self.horizon:
            return False
        self._cursor = 0
        published = bool(self._valid.any())
        if published:
            self._update()
            self._publish()
        self._cut.zero_()
        return published

    def split(self, env_ids: torch.Tensor) -> None:
        """End the pending sequence of manually reset envs at their last recorded step."""
        if self._cursor:
            self._cut[env_ids, self._cursor - 1] = True

    def _returns(self, boundary: torch.Tensor) -> torch.Tensor:
        next_frames = (self._frames + 1).clamp(max=self.frame_count - 1)
        next_value = torch.where(
            self._failed,
            0.0,
            torch.where(
                self._clip_end, self.value.mean(), self.value[self.bins(next_frames)]
            ),
        )
        returns = torch.empty_like(self._rewards)
        next_return = next_value[:, -1]
        for t in reversed(range(self.horizon)):
            next_return = torch.where(boundary[:, t], next_value[:, t], next_return)
            returns[:, t] = self._rewards[:, t] + self.gamma * next_return
            next_return = returns[:, t]
        return returns

    def _update(self) -> None:
        boundary = self._failed | self._clip_end | self._truncated | self._cut
        returns = self._returns(boundary)
        num_envs, horizon = boundary.shape
        episode = torch.cumsum(boundary.long(), dim=1) - boundary.long()
        envs = torch.arange(num_envs, device=self.device).unsqueeze(1)
        key = (envs * horizon + episode) * self.bin_count + self.bins(self._frames)
        valid = self._valid
        keys, inverse, visits = torch.unique(key[valid], return_inverse=True, return_counts=True)
        samples = torch.zeros(keys.numel(), device=self.device)
        samples.scatter_add_(0, inverse, returns[valid])
        samples /= visits
        bins = keys % self.bin_count
        new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
        total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        # Every table keeps its address: a captured reset samples from ``probabilities``.
        old = self.count.clamp_(max=self.options["memory"])
        # (old * V + S) / (old + n) with old = min(count, memory).
        self.value.copy_(torch.where(
            new > 0, self.value + (total - new * self.value) / (old + new), self.value,
        ))
        self.count.add_(new)

    def _publish(self) -> None:
        options = self.options
        self.focus.copy_(torch.softmax(-options["steepness"] * self.value / self.v_max, dim=0))
        self.effort += self.focus.double().square()
        keep = (self.effort / self.effort.sum()).float()
        explore = options["uniform_ratio"]
        self.probabilities.copy_(
            explore / self.bin_count
            + (1.0 - explore - options["keep_ratio"]) * self.focus
            + options["keep_ratio"] * keep
        )
        self.update_count += 1

    def sample(self, count: int) -> torch.Tensor:
        """Draw starts from the cached distribution; read-only for the estimator."""
        bins = torch.multinomial(
            self.probabilities, count, replacement=True, generator=self.generator,
        )
        low, high = self._low[bins], self._high[bins]
        jitter = torch.rand(count, device=self.device, generator=self.generator)
        return torch.minimum(low + (jitter * (high - low)).long(), high - 1)

    def frame_probabilities(self) -> torch.Tensor:
        """Local probability of each start frame in [0, F - 2]."""
        widths = (self._high - self._low).to(self.probabilities.dtype)
        return torch.repeat_interleave(self.probabilities / widths, self._high - self._low)

    def normalized_effort(self) -> torch.Tensor:
        total = self.effort.sum()
        if total <= 0:
            return torch.zeros_like(self.effort)
        return self.effort / total

    def snapshot(self) -> dict[str, np.ndarray]:
        """Read-only diagnostic view of the estimator and the cached mixture."""
        return {
            "supermimic_sampling_value": self.value.cpu().numpy(),
            "supermimic_sampling_count": self.count.cpu().numpy(),
            "supermimic_sampling_focus": self.focus.cpu().numpy(),
            "supermimic_sampling_effort": self.normalized_effort().cpu().numpy(),
            "supermimic_sampling_probabilities": self.probabilities.cpu().numpy(),
            "supermimic_sampling_bin_start_frames": self._low.cpu().numpy(),
            "supermimic_sampling_v_max": np.asarray(self.v_max),
            "supermimic_sampling_update_count": np.asarray(self.update_count),
        }

    def log(self, full_sequence_probability: float = 0.0) -> dict[str, float]:
        q = self.probabilities
        frame_zero = float(self.frame_probabilities()[0])
        full = float(full_sequence_probability)
        return {
            "Sampling/supermimic_sampling_update_count": float(self.update_count),
            "Sampling/supermimic_sampling_visited_bin_fraction": float(
                (self.count > 0).float().mean()
            ),
            "Sampling/supermimic_sampling_effective_bin_count": float(1.0 / (q * q).sum()),
            "Sampling/supermimic_sampling_max_local_bin_probability": float(q.max()),
            # Total frame-zero target probability, including the outer full-sequence branch.
            "Sampling/start_zero_probability": (1 - full) * frame_zero + full,
        }
