"""Pure NumPy reset and task-clock helpers for TRACKING UniLab tasks."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class LifecycleOptions:
    """Reset state and frame sampling choices for one task."""

    rsi_enabled: bool = True
    rsi_bin_sampling: str = "random"
    failure_sampling: Mapping[str, object] = None  # type: ignore[assignment]
    reference_noise: Mapping[str, object] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not isinstance(self.rsi_enabled, bool):
            raise TypeError("rsi.enabled must be boolean")
        if self.rsi_bin_sampling not in {"first", "random"}:
            raise ValueError("rsi.bin_sampling must be first or random")

    def to_mapping(self) -> dict[str, object]:
        return {
            "rsi": {"enabled": self.rsi_enabled, "bin_sampling": self.rsi_bin_sampling},
            "failure_sampling": dict(self.failure_sampling or DEFAULT_FAILURE_SAMPLING),
            "reference_noise": dict(self.reference_noise or DEFAULT_REFERENCE_NOISE),
        }


DEFAULT_FAILURE_SAMPLING: dict[str, object] = {
    "enabled": False,
    "uniform_ratio": 0.1,
    "kernel_size": 1,
    "decay": 0.8,
    "ema_alpha": 0.001,
}
DEFAULT_SUCCESS_GUIDED_SAMPLING: dict[str, object] = {
    "history_size": 100,
    "min_count": 0,
    "success_horizon_steps": None,
    "uniform_ratio": 0.0,
    "target_success": 0.5,
    "concentration": 1.0,
    "temperature": 2.0,
    "epsilon": 1.0e-4,
}
RESET_RECIPES = frozenset({"uniform_sampling", "success_guided_sampling", "supermimic_sampling"})
# Saved configurations still carry the settings of these removed recipes; none can be selected.
_REMOVED_RECIPES = frozenset({
    "zhang_success_guided_sampling", "backward_sampling", "bottleneck_sampling",
})
# Saved task specs without reference_noise keep exact reference resets.
DEFAULT_REFERENCE_NOISE: dict[str, object] = {
    "enabled": False,
    "position_half_range_m": 1.0e-4,
    "angle_half_range_rad": 1.0e-3,
}


def _full_sequence_probability(value: object) -> float:
    probability = _finite_number(value, "full_sequence_probability")
    if not 0 <= probability <= 1:
        raise ValueError("full_sequence_probability must be in [0, 1]")
    return probability


def _segment_diagnostics_flag(selected: Mapping, label: str) -> bool:
    logs = _mapping(selected["diagnostics"], f"{label}.diagnostics")
    if set(logs) != {"segment_diagnostics"} or type(logs["segment_diagnostics"]) is not bool:
        raise ValueError(f"{label}.diagnostics requires boolean segment_diagnostics")
    return logs["segment_diagnostics"]


def _seconds_to_control_steps(value, fps, label, *, round_up=False):
    """Quantize a positive task duration, allowing roundoff at integer grid points."""
    seconds = _finite_number(value, label)
    if seconds <= 0:
        raise ValueError(f"{label} must be positive")
    steps = seconds * fps
    nearest = round(steps)
    if math.isclose(steps, nearest, rel_tol=0, abs_tol=1e-9):
        steps = nearest
    return max(1, math.ceil(steps) if round_up else round(steps))


def resolve_reset_recipe(
    profile: Mapping, training: Mapping, voc_curriculum: Mapping | None = None,
) -> tuple[dict, dict]:
    """Validate ``reset.*`` options and convert durations to control steps.

    The first returned mapping uses the persisted ``task_spec.json`` lifecycle
    vocabulary: ``full_sequence_probability``, ``rsi``, ``failure_sampling``,
    ``reference_noise`` and ``recovery_observation``.  The second collects the
    collector-side settings derived from the same recipe; those exist only on
    the training runtime and are not part of the persisted task spec.  Neither
    input mapping is modified.
    """
    legacy = {"rsi", "failure_sampling"} & set(profile)
    legacy |= {"reset_sampling", "collector_horizon_steps", "segment_diagnostics",
               "adaptive_checkpoint", "reset_stabilization"} & set(training)
    if legacy:
        raise ValueError(
            f"legacy reset fields {sorted(legacy)} are resolved from the reset.* options"
        )
    reset = _mapping(profile.get("reset"), "reset")
    frames = _mapping(reset["frame_sampling"], "reset.frame_sampling")
    state = reset["state_initialization"]
    if (set(frames) - RESET_RECIPES - _REMOVED_RECIPES - {"recipe"}
            or frames.get("recipe") not in RESET_RECIPES):
        raise ValueError(f"reset.frame_sampling.recipe must be one of {sorted(RESET_RECIPES)}")
    recipe = frames["recipe"]
    label = f"reset.frame_sampling.{recipe}"
    selected = _mapping(frames.get(recipe), label)
    probability = _full_sequence_probability(reset["full_sequence_probability"])
    # Reference construction preserves this frequency, including saved action references.
    fps = _finite_number(profile["reference"]["task_fps"], "reference.task_fps")
    if fps <= 0:
        raise ValueError("reference.task_fps must be positive")
    noise_label = "reset.state_initialization.reference_noise"
    noise = _validate_mapping(
        state["reference_noise"], noise_label, set(DEFAULT_REFERENCE_NOISE),
    )
    if not isinstance(noise["enabled"], bool):
        raise TypeError(f"{noise_label}.enabled must be boolean")
    for key in ("position_half_range_m", "angle_half_range_rad"):
        noise[key] = _nonnegative_number(noise[key], f"{noise_label}.{key}")
    from leanretarget.physics_retarget.tracking.terms.object_recovery import (
        stabilization_options,
        voc_curriculum_options,
    )

    stabilization = stabilization_options(state["stabilization"])
    voc_curriculum = voc_curriculum_options(voc_curriculum, training.get("max_iterations"))
    if voc_curriculum is not None:
        if training.get("algorithm") != "flashsac":
            raise ValueError("curriculum.voc requires FlashSAC")
        if stabilization is not None:
            # One controller and one set of gains serve tracking and the reset hold.
            raise ValueError(
                "curriculum.voc requires "
                "reset.state_initialization.stabilization.enabled=false; "
                "use curriculum.voc.reset_hold instead"
            )
        if voc_curriculum["hold_duration_s"] is not None:
            stabilization = {
                "enabled": True, "mode": "frozen_reference",
                "duration_s": voc_curriculum["hold_duration_s"],
                "disable_object_tracking_reward": False,
                "voc": dict(voc_curriculum["voc"]),
            }
        voc_curriculum = {
            key: voc_curriculum[key] for key in ("schedule", "voc", "finger_openness")
        }
    recovery_observation = None
    if stabilization is not None:
        if training.get("algorithm") != "flashsac":
            raise ValueError("reset.state_initialization.stabilization requires FlashSAC")
        # The policy observes its recovery phase; evaluation feeds zero.
        recovery_observation = (
            "is_reset_recovery" if stabilization["mode"] == "voc_roll_in"
            else "recovery_remaining"
        )
    failure = dict(DEFAULT_FAILURE_SAMPLING)
    horizon = None
    diagnostics = False
    if recipe == "uniform_sampling":
        if set(selected) - {"success_horizon_s"}:
            raise ValueError(f"{label} accepts only success_horizon_s")
        # Saved uniform_sampling: {} recipes followed the reference to its end.
        seconds = selected.get("success_horizon_s")
        if seconds is not None:
            horizon = _seconds_to_control_steps(
                seconds, fps, f"{label}.success_horizon_s", round_up=True,
            )
    elif recipe == "success_guided_sampling":
        fields = (set(DEFAULT_SUCCESS_GUIDED_SAMPLING) - {"success_horizon_steps"}) | {
            "success_horizon_s", "truncate_at_success_horizon", "diagnostics",
        }
        if set(selected) != fields:
            raise ValueError(f"{label} requires exactly: {sorted(fields)}")
        options = {
            key: selected[key] for key in DEFAULT_SUCCESS_GUIDED_SAMPLING
            if key != "success_horizon_steps"
        }
        seconds = selected["success_horizon_s"]
        options["success_horizon_steps"] = (
            None if seconds is None else _seconds_to_control_steps(
                seconds, fps, f"{label}.success_horizon_s", round_up=True,
            )
        )
        _validate_success_guided(options, label)
        failure.update(enabled=True, mode=recipe, success_guided_sampling=options)
        diagnostics = _segment_diagnostics_flag(selected, label)
        truncate = selected["truncate_at_success_horizon"]
        if type(truncate) is not bool:
            raise TypeError(f"{label}.truncate_at_success_horizon must be boolean")
        if truncate:
            horizon = options["success_horizon_steps"]
            if horizon is None and probability < 1:
                raise ValueError(f"{label} truncation requires a success_horizon_s")
    else:
        from leanretarget.physics_retarget.tracking.terms.supermimic_sampling import (
            SUPERMIMIC_SAMPLING_FIELDS,
            validate_supermimic_sampling,
        )

        fields = SUPERMIMIC_SAMPLING_FIELDS | {"episode_duration_s"}
        if set(selected) != fields:
            raise ValueError(f"{label} requires exactly: {sorted(fields)}")
        options = validate_supermimic_sampling(
            {key: selected[key] for key in SUPERMIMIC_SAMPLING_FIELDS}, label,
        )
        seconds = selected["episode_duration_s"]
        horizon = None if seconds is None else _seconds_to_control_steps(
            seconds, fps, f"{label}.episode_duration_s", round_up=True,
        )
        failure.update(enabled=True, mode=recipe, supermimic_sampling=options)
        if training.get("resume_checkpoint") is not None:
            raise ValueError(
                "supermimic_sampling resume is unsupported: sampler state is not saved"
            )
    lifecycle = {
        "full_sequence_probability": probability,
        "recovery_observation": recovery_observation,
        "rsi": {"enabled": True, "bin_sampling": "random"},
        "failure_sampling": failure,
        "reference_noise": noise,
    }
    collector = {
        "collector_horizon_steps": horizon,
        "segment_diagnostics": diagnostics,
        "reset_stabilization": stabilization,
        "voc_curriculum": voc_curriculum,
    }
    return lifecycle, collector


def lifecycle_contract_from_profile(profile: Mapping[str, object]) -> dict[str, object]:
    """Validate and detach the stage-five lifecycle profile."""
    required = {"rsi", "failure_sampling"}
    if not required.issubset(profile):
        raise ValueError("method profile must define the stage-five lifecycle groups")
    rsi = _mapping(profile["rsi"], "rsi")
    if (
        not {"enabled"} <= set(rsi) <= {"enabled", "bin_sampling"}
        or not isinstance(rsi["enabled"], bool)
    ):
        raise ValueError("rsi requires boolean enabled and optional bin_sampling")
    bin_sampling = rsi.get("bin_sampling", "random")
    if bin_sampling not in {"first", "random"}:
        raise ValueError("rsi.bin_sampling must be first or random")
    failure = _mapping(profile["failure_sampling"], "failure_sampling")
    use_library = failure.get("use_physical_state_library", False)
    if not isinstance(use_library, bool):
        raise TypeError("failure_sampling.use_physical_state_library must be boolean")
    if use_library:
        raise NotImplementedError(
            "failure_sampling.use_physical_state_library=true is not implemented; "
            "use false to reset from reference states"
        )
    if not set(DEFAULT_FAILURE_SAMPLING) <= set(failure) <= (
        set(DEFAULT_FAILURE_SAMPLING)
        | {"mode", "use_physical_state_library", "success_guided_sampling", "supermimic_sampling"}
    ):
        raise ValueError("failure_sampling fields changed")
    mode = failure.get("mode", "tracking")
    if mode not in {"tracking", "success_guided_sampling", "supermimic_sampling"}:
        raise ValueError(
            "failure_sampling.mode must be tracking, success_guided_sampling or "
            "supermimic_sampling"
        )
    if mode == "tracking" and failure["enabled"] is True:
        raise ValueError("failure-adaptive start sampling was removed")
    if mode == "success_guided_sampling" or "success_guided_sampling" in failure:
        label = "failure_sampling.success_guided_sampling"
        options = _mapping(failure.get("success_guided_sampling", {}), label)
        if not set(options) <= set(DEFAULT_SUCCESS_GUIDED_SAMPLING):
            raise ValueError(f"{label} fields changed")
        validated = _validate_success_guided(
            {**DEFAULT_SUCCESS_GUIDED_SAMPLING, **options}, label,
        )
        failure["success_guided_sampling"] = validated if mode == "success_guided_sampling" else {
            key: validated[key] for key in options
        }
    if mode == "supermimic_sampling" or "supermimic_sampling" in failure:
        from leanretarget.physics_retarget.tracking.terms.supermimic_sampling import (
            validate_supermimic_sampling,
        )

        label = "failure_sampling.supermimic_sampling"
        failure["supermimic_sampling"] = validate_supermimic_sampling(
            _mapping(failure.get("supermimic_sampling"), label), label,
        )
    legacy = profile.get("reset_perturbation")
    if legacy is not None and _mapping(legacy, "reset_perturbation").get("enabled") is not False:
        raise ValueError(
            "reset_perturbation was removed; use reset.state_initialization.reference_noise"
        )
    noise = profile.get("reference_noise")
    noise = dict(DEFAULT_REFERENCE_NOISE) if noise is None else _validate_mapping(
        noise, "reference_noise", set(DEFAULT_REFERENCE_NOISE),
    )
    if not isinstance(failure["enabled"], bool) or not isinstance(noise["enabled"], bool):
        raise TypeError("failure_sampling.enabled and reference_noise.enabled must be boolean")
    for key in ("uniform_ratio", "decay", "ema_alpha"):
        failure[key] = _finite_number(failure[key], f"failure_sampling.{key}")
    if not 0.0 <= float(failure["uniform_ratio"]) <= 1.0:
        raise ValueError("failure_sampling.uniform_ratio must be in [0, 1]")
    if not 0.0 <= float(failure["decay"]) <= 1.0:
        raise ValueError("failure_sampling.decay must be in [0, 1]")
    if not 0.0 <= float(failure["ema_alpha"]) <= 1.0:
        raise ValueError("failure_sampling.ema_alpha must be in [0, 1]")
    if (
        not isinstance(failure["kernel_size"], int)
        or isinstance(failure["kernel_size"], bool)
        or failure["kernel_size"] <= 0
    ):
        raise ValueError("failure_sampling.kernel_size must be a positive integer")
    for key in ("position_half_range_m", "angle_half_range_rad"):
        noise[key] = _nonnegative_number(noise[key], f"reference_noise.{key}")
    recovery = profile.get("recovery_observation")
    if recovery not in (None, "recovery_remaining", "is_reset_recovery"):
        raise ValueError(
            "recovery_observation must be null, recovery_remaining or is_reset_recovery"
        )
    return {
        "full_sequence_probability": _full_sequence_probability(
            profile.get("full_sequence_probability", 0.0)
        ),
        "recovery_observation": recovery,
        "rsi": {"enabled": bool(rsi["enabled"]), "bin_sampling": bin_sampling},
        "failure_sampling": failure,
        "reference_noise": noise,
    }


def _validate_success_guided(options: dict, label: str) -> dict:
    """Validate the settings of the success-guided sampler in place."""
    history_size = options["history_size"]
    if isinstance(history_size, bool) or not isinstance(history_size, int) or history_size <= 0:
        raise ValueError(f"{label}.history_size must be a positive integer")
    min_count = options["min_count"]
    if (
        isinstance(min_count, bool) or not isinstance(min_count, int)
        or not 0 <= min_count <= history_size
    ):
        raise ValueError(f"{label}.min_count must be in [0, history_size]")
    horizon = options["success_horizon_steps"]
    if horizon is not None and (
        isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0
    ):
        raise ValueError(f"{label}.success_horizon_steps must be positive or None")
    for key in ("uniform_ratio", "target_success", "concentration", "temperature", "epsilon"):
        options[key] = _finite_number(options[key], f"{label}.{key}")
    if not 0 <= options["uniform_ratio"] <= 1:
        raise ValueError(f"{label}.uniform_ratio must be in [0, 1]")
    if not 0.0 <= options["target_success"] <= 1.0:
        raise ValueError(f"{label}.target_success must be in [0, 1]")
    if options["concentration"] < 0.0:
        raise ValueError(f"{label}.concentration must be non-negative")
    if options["temperature"] <= 0.0:
        raise ValueError(f"{label}.temperature must be positive")
    if not 0.0 < options["epsilon"] < 1.0:
        raise ValueError(f"{label}.epsilon must be in (0, 1)")
    return options


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return dict(value)


def _validate_mapping(value: object, label: str, fields: set[str]) -> dict[str, object]:
    result = _mapping(value, label)
    if set(result) != fields:
        raise ValueError(f"{label} fields changed")
    return result


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _nonnegative_number(value: object, label: str) -> float:
    result = _finite_number(value, label)
    if result < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return result


class SuccessStartSampler:
    """Success-guided starts: a Beta kernel with a weight floor (arXiv:2610.12465, §3.2/B.2).

    The task defines success over the full suffix or a local collector window. Only real
    outcomes enter the rolling window of each start; unvisited starts use p=0.5.
    """

    def __init__(
        self,
        frame_count: int,
        config: Mapping[str, object],
        rng: np.random.Generator,
        *,
        task_fps: float,
    ) -> None:
        if frame_count < 2:
            raise ValueError("start sampling requires at least one reference transition")
        self.frame_count = frame_count
        self.config = dict(config)
        self.rng = rng
        self.bin_count = int(frame_count // task_fps) + 1
        self.history = np.zeros((frame_count - 1, int(config["history_size"])), dtype=bool)
        self.counts = np.zeros(frame_count - 1, dtype=np.int64)
        self._cursor = np.zeros_like(self.counts)
        self._successes = np.zeros_like(self.counts)

    def finish(self, start_ids: np.ndarray, successes: np.ndarray) -> None:
        """Append in caller order, including repeated IDs and batches larger than H."""
        size = self.history.shape[1]
        for start, success in zip(start_ids, successes, strict=True):
            cursor = self._cursor[start]
            self._successes[start] += int(success) - int(self.history[start, cursor])
            self.history[start, cursor] = success
            self._cursor[start] = (cursor + 1) % size
            self.counts[start] = min(self.counts[start] + 1, size)

    def success_rates(self) -> np.ndarray:
        return np.divide(
            self._successes,
            self.counts,
            out=np.full(self.frame_count - 1, 0.5),
            where=self.counts > 0,
        )

    def probabilities(self) -> np.ndarray:
        """Kernel softmax over the starts with enough outcomes plus a uniform mixture."""
        p = self.success_rates()
        uniform = np.full(len(p), 1.0 / len(p))
        eligible = self.counts >= int(self.config.get("min_count", 0))
        if not eligible.any():
            return uniform
        target = float(self.config["target_success"])
        epsilon = float(self.config["epsilon"])
        # Work in log space; logaddexp implements the paper's additive epsilon.
        log_weight = float(self.config["concentration"]) * (
            target * np.log(p + epsilon) + (1.0 - target) * np.log(1.0 - p + epsilon)
        )
        log_epsilon = np.log(epsilon)
        logits = np.logaddexp(np.maximum(log_weight, log_epsilon), log_epsilon)
        logits /= max(float(self.config["temperature"]), 1.0)
        probability = np.exp(np.where(eligible, logits, -np.inf) - logits[eligible].max())
        probability /= probability.sum()
        ratio = float(self.config.get("uniform_ratio", 0.0))
        return ratio * uniform + (1.0 - ratio) * probability

    def sample(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        starts = self.rng.choice(self.frame_count - 1, size=count, p=self.probabilities())
        bins = starts * self.bin_count // self.frame_count
        return starts, bins


class UniformStartSampler:
    """Uniform reference starts, excluding the last frame: a time bin, then a point in it."""

    def __init__(self, frame_count: int, rng: np.random.Generator, *, task_fps: float) -> None:
        if frame_count <= 0:
            raise ValueError("frame_count must be positive")
        self.frame_count = frame_count
        self.rng = rng
        self.bin_count = int(frame_count // task_fps) + 1

    def sample(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        uniform = np.full(self.bin_count, 1.0 / self.bin_count)
        bins = self.rng.choice(self.bin_count, size=count, p=uniform)
        starts = (bins + self.rng.random(count)) / self.bin_count * (self.frame_count - 1)
        return starts.astype(np.intp), bins
