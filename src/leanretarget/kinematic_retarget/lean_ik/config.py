"""Options of Lean IK, as given by conf/stage/kinematic/lean_ik.yaml."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from leanretarget.contracts import HAND_KEYPOINT_NAMES
from leanretarget.tabletop import validate_table_height

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _require_fields(value: Any, fields: set[str], name: str) -> None:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{name} requires {', '.join(sorted(fields))}")


def _require_nonnegative(value: Any, name: str) -> None:
    if (
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not np.isfinite(value) or value < 0
    ):
        raise ValueError(f"{name} must be finite and >= 0")


def frame_motion_weights(smoothing, timestamps, frames):
    """Weight of each frame's temporal term: frame 0's start-pose anchor, then each later frame's
    squared displacement from its predecessor.

    ``velocity`` (s^2) weighs squared joint velocity, which is velocity / h^2 on a displacement
    over an interval h.
    """
    weights = np.full(frames, float(smoothing["first_frame"]))
    clock = None if timestamps is None else np.asarray(timestamps, dtype=np.float64)
    if clock is None or clock.shape != (frames,) or np.any(np.diff(clock) <= 0):
        raise ValueError("temporal_smoothing.velocity needs one increasing timestamp per frame")
    weights[1:] = smoothing["velocity"] / np.diff(clock) ** 2
    return weights


def _validate_group_weights(weights, name):
    if not isinstance(weights, Mapping) or set(weights) - {"body", "arm", "fingers"}:
        raise ValueError(f"{name} must map joint groups (body, arm, fingers) to weights")
    for group, weight in weights.items():
        _require_nonnegative(weight, f"{name}.{group}")


@dataclass(frozen=True, slots=True, kw_only=True)
class LeanIkConfig:
    """Objective parameters are supplied by the lean_ik Hydra configuration."""

    supported_solvers: ClassVar[tuple[str, ...]] = ("cuda_active",)
    cost_weights: dict[str, Any]
    geometry_cost: dict[str, Any]
    joint_optimization: dict[str, Any]
    posture_weights: dict[str, float]
    joint_limit_penalty: dict[str, Any] | None = None
    base_pose: dict[str, Any] | None = None
    lock_torso: bool = False
    target_fps: float = 120.0
    interpolate_input: bool = True
    penetration_tolerance_m: float = 0.002
    collision_detection_threshold_m: float = 0.1
    first_frame_iterations: int = 50
    later_frame_iterations: int = 10
    table: dict[str, object] = field(default_factory=lambda: {
        "enabled": True, "table_height_m": None,
    })
    # Infer selected hands and representation from the input when unspecified.
    component_names: tuple[str, ...] | list[str] | None = None
    representation_entry: str = "auto"
    solver: str = "cuda_active"
    gpu_device: str = "cuda:0"
    gpu_feasibility_iterations: int = 30
    gpu_feasibility_tolerance_m: float = 1e-7
    native_penetration_check: bool = False
    native_penetration_slack_ratio: float = 0.0
    first_frame_two_stage: bool = False
    first_frame_trust_region: dict[str, Any] | None = None

    @classmethod
    def from_options(cls, options: Mapping[str, Any]) -> "LeanIkConfig":
        """Map the Hydra objective terms to the solver fields."""
        options = dict(options)
        objective = dict(options.pop("objective"))
        _require_fields(
            objective, {"geometry", "posture", "temporal_smoothing", "joint_limit_penalty"},
            "objective",
        )
        posture = objective["posture"]
        _require_fields(posture, {"weights"}, "objective.posture")
        geometry = objective["geometry"]
        _require_fields(
            geometry, {"weight", "node_weighting", "term_weighting"}, "objective.geometry",
        )
        return cls(
            **options,
            posture_weights=posture["weights"],
            joint_limit_penalty=objective["joint_limit_penalty"],
            cost_weights={
                "geometry": geometry["weight"],
                "temporal_smoothing": objective["temporal_smoothing"],
            },
            geometry_cost={key: geometry[key] for key in ("node_weighting", "term_weighting")},
        )

    @property
    def native_penetration_limit_m(self) -> float:
        slack = self.penetration_tolerance_m * self.native_penetration_slack_ratio
        return self.penetration_tolerance_m + max(1e-7, slack)

    def __post_init__(self) -> None:
        if not isinstance(self.interpolate_input, bool):
            raise ValueError("interpolate_input must be a boolean")
        if not isinstance(self.table, Mapping) or set(self.table) != {
            "enabled", "table_height_m"
        }:
            raise ValueError("table requires enabled and table_height_m")
        if not isinstance(self.table["enabled"], bool):
            raise ValueError("table.enabled must be boolean")
        validate_table_height(self.table["table_height_m"])
        for name, value in (
            ("target_fps", self.target_fps),
            ("penetration_tolerance_m", self.penetration_tolerance_m),
            ("collision_detection_threshold_m", self.collision_detection_threshold_m),
        ):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.solver not in self.supported_solvers:
            raise ValueError(f"solver must be one of {self.supported_solvers}")
        if not isinstance(self.representation_entry, str) or not self.representation_entry.strip():
            raise ValueError("representation_entry must be non-empty")
        if self.component_names is not None:
            names = tuple(self.component_names)
            if (
                not names
                or len(set(names)) != len(names)
                or any(not isinstance(name, str) or not name.strip() for name in names)
            ):
                raise ValueError("component_names must contain unique non-empty names")
            object.__setattr__(self, "component_names", names)
        for name, value in (
            ("first_frame_iterations", self.first_frame_iterations),
            ("later_frame_iterations", self.later_frame_iterations),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.native_penetration_check, bool):
            raise ValueError("native_penetration_check must be boolean")
        _require_nonnegative(self.native_penetration_slack_ratio, "native_penetration_slack_ratio")
        _validate_group_weights(self.posture_weights, "objective.posture.weights")
        limits = self.joint_limit_penalty
        if limits is not None:
            _require_fields(limits, {"enabled", "range_fraction", "max_margin_rad", "weights"},
                            "objective.joint_limit_penalty")
            _validate_group_weights(limits["weights"], "objective.joint_limit_penalty.weights")
            if not isinstance(limits["enabled"], bool):
                raise ValueError("joint_limit_penalty.enabled must be boolean")
            for key in ("range_fraction", "max_margin_rad"):
                _require_nonnegative(limits[key], f"joint_limit_penalty.{key}")
            if not 0 < limits["range_fraction"] <= 0.5 or limits["max_margin_rad"] == 0:
                raise ValueError("joint_limit_penalty requires range_fraction in (0, 0.5] "
                                 "and positive max_margin_rad")
        _require_fields(self.cost_weights, {"geometry", "temporal_smoothing"}, "cost_weights")
        smoothing = self.cost_weights["temporal_smoothing"]
        _require_fields(
            smoothing, {"first_frame", "velocity", "acceleration"}, "temporal_smoothing"
        )
        _require_nonnegative(self.cost_weights["geometry"], "cost_weights.geometry")
        for name, value in smoothing.items():
            _require_nonnegative(value, f"temporal_smoothing.{name}")
        _require_fields(self.geometry_cost, {"node_weighting", "term_weighting"}, "geometry_cost")
        nodes = self.geometry_cost["node_weighting"]
        _require_fields(
            nodes,
            {
                "enabled",
                "mode",
                "decay_per_m",
                "min_multiplier",
                "manual_weights",
            },
            "node_weighting",
        )
        if not isinstance(nodes["enabled"], bool):
            raise ValueError("node_weighting.enabled must be boolean")
        if nodes["mode"] not in ("distance_weighting", "manual"):
            raise ValueError("node_weighting.mode must be distance_weighting or manual")
        _require_nonnegative(nodes["decay_per_m"], "node_weighting.decay_per_m")
        _require_nonnegative(nodes["min_multiplier"], "node_weighting.min_multiplier")
        if not 0 < nodes["min_multiplier"] <= 1:
            raise ValueError("node_weighting.min_multiplier must be in (0, 1]")
        manual = nodes["manual_weights"]
        _require_fields(manual, set(HAND_KEYPOINT_NAMES), "node_weighting.manual_weights")
        for name, value in manual.items():
            _require_nonnegative(value, f"node_weighting.manual_weights.{name}")
        if not any(manual.values()):
            raise ValueError("node_weighting.manual_weights requires at least one positive weight")
        terms = self.geometry_cost["term_weighting"]
        _require_fields(terms, {"wrist", *FINGERS}, "term_weighting")
        for group, values in terms.items():
            prefix = f"term_weighting.{group}"
            _require_fields(values, {"a", "b", "c", "x_thres_m", "sigma_m"}, prefix)
            for name, value in values.items():
                _require_nonnegative(value, f"{prefix}.{name}")
            if values["a"] == values["b"] == 0:
                raise ValueError(f"{prefix} requires a+b > 0")
            if values["x_thres_m"] == 0 or values["sigma_m"] == 0:
                raise ValueError(f"{prefix} requires positive x_thres_m and sigma_m")
        if self.first_frame_trust_region is not None:
            options = self.first_frame_trust_region
            _require_fields(
                options,
                {
                    "enabled",
                    "translation_step_m",
                    "angular_step_rad",
                    "max_radius",
                    "max_iterations",
                    "collision_penalty",
                    "step_tolerance",
                    "cost_tolerance",
                },
                "first_frame_trust_region",
            )
            if not isinstance(options["enabled"], bool):
                raise ValueError("first_frame_trust_region.enabled must be boolean")
            for key in set(options) - {"enabled", "max_iterations"}:
                _require_nonnegative(options[key], f"first_frame_trust_region.{key}")
                if options[key] == 0:
                    raise ValueError(f"first_frame_trust_region.{key} must be positive")
            if options["max_radius"] < 1:
                raise ValueError("first_frame_trust_region.max_radius must be >= 1")
            if (
                isinstance(options["max_iterations"], bool)
                or not isinstance(options["max_iterations"], int)
                or options["max_iterations"] < 1
            ):
                raise ValueError("first_frame_trust_region.max_iterations must be positive integer")
        options = self.joint_optimization
        _require_fields(
            options,
            {
                "enabled",
                "serial_iterations",
                "max_iterations",
                "cost_tolerance",
                "batch_size",
                "trust_region",
            },
            "joint_optimization",
        )
        if not isinstance(options["enabled"], bool):
            raise ValueError("joint_optimization.enabled must be boolean")
        for key in ("serial_iterations", "max_iterations", "batch_size"):
            if (
                isinstance(options[key], bool)
                or not isinstance(options[key], int)
                or options[key] < 1
            ):
                raise ValueError(f"joint_optimization.{key} must be a positive integer")
        _require_nonnegative(options["cost_tolerance"], "joint_optimization.cost_tolerance")
        region = options["trust_region"]
        prefix = "joint_optimization.trust_region"
        _require_fields(region, {
            "initial_radius", "min_radius", "max_radius",
            "expand_ratio", "boundary_fraction", "expand_factor", "shrink_ratio", "shrink_factor",
            "rejection_factor",
        }, prefix)
        for key, value in region.items():
            _require_nonnegative(value, f"{prefix}.{key}")
        if not 0 < region["min_radius"] <= region["initial_radius"] <= region["max_radius"]:
            raise ValueError(f"{prefix} requires 0 < min_radius <= initial_radius <= max_radius")
        if region["shrink_ratio"] >= region["expand_ratio"]:
            raise ValueError(f"{prefix} requires shrink_ratio < expand_ratio")
        if not 0 < region["boundary_fraction"] <= 1:
            raise ValueError(f"{prefix}.boundary_fraction must be in (0, 1]")
        if region["expand_factor"] < 1 or not 0 < region["shrink_factor"] <= 1:
            raise ValueError(f"{prefix} requires expand_factor >= 1 and shrink_factor in (0, 1]")
        if not 0 < region["rejection_factor"] < 1:
            raise ValueError(f"{prefix}.rejection_factor must be in (0, 1)")
        if not self.gpu_device.startswith("cuda:"):
            raise ValueError("gpu_device must select a CUDA device")
        if (
            isinstance(self.gpu_feasibility_iterations, bool)
            or not isinstance(self.gpu_feasibility_iterations, int)
            or self.gpu_feasibility_iterations < 1
        ):
            raise ValueError("gpu_feasibility_iterations must be a positive integer")
        if not 0 < self.gpu_feasibility_tolerance_m <= 1e-5:
            raise ValueError("gpu_feasibility_tolerance_m must be in (0, 1e-5]")
        if not isinstance(self.first_frame_two_stage, bool):
            raise ValueError("first_frame_two_stage must be boolean")
