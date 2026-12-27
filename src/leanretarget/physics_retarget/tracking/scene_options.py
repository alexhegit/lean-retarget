"""Scene choices of the rl_tracking options, and loading them without a training run."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from leanretarget.fields import (
    finite_float,
    mapping,
    positive_int,
)
from leanretarget.physics_retarget.tracking.reference import (
    ReferenceOptions,
    SourceWindow,
)
from leanretarget.physics_retarget.tracking.terms.control import (
    ActionScaleOptions,
)
from leanretarget.scene.mujoco_scene import (
    TableSceneOptions,
)


@dataclass(frozen=True, slots=True)
class EnvironmentOptions:
    """Simulator timing choices independent of observation randomization."""

    sim_dt_s: float = 1.0 / 120.0
    control_decimation: int = 4
    episode_seconds: float | None = None

    def __post_init__(self) -> None:
        """Validate the lightweight environment profile used by the native task.

        Args:
            None.

        Returns:
            None.
        """
        if not math.isfinite(float(self.sim_dt_s)) or self.sim_dt_s <= 0.0:
            raise ValueError("environment.sim_dt_s must be finite and positive")
        if isinstance(self.control_decimation, bool) or self.control_decimation <= 0:
            raise ValueError("environment.control_decimation must be positive")
        if self.episode_seconds is not None and (
            not math.isfinite(float(self.episode_seconds)) or self.episode_seconds <= 0.0
        ):
            raise ValueError("environment.episode_seconds must be finite and positive or null")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "EnvironmentOptions":
        """Build one explicit environment profile from the task recipe.

        Args:
            value: Mapping containing simulator timing and randomization choices.

        Returns:
            Validated environment options.
        """
        expected = {"sim_dt_s", "control_decimation", "episode_seconds"}
        if set(value) != expected:
            raise ValueError(
                f"rl_tracking environment options must contain exactly {sorted(expected)}"
            )
        return cls(
            sim_dt_s=finite_float(value["sim_dt_s"], "environment.sim_dt_s"),
            control_decimation=positive_int(
                value["control_decimation"], "environment.control_decimation"
            ),
            episode_seconds=(
                None if value["episode_seconds"] is None
                else finite_float(value["episode_seconds"], "environment.episode_seconds")
            ),
        )


def scene_options_from_mapping(
    options: Mapping[str, object],
) -> tuple[SourceWindow, ReferenceOptions, TableSceneOptions, EnvironmentOptions]:
    """Parse the method-owned task recipe without loading Hydra itself.

    The table geometry and its robot/object collision follow the h2r task, so the
    returned table options are always the defaults.
    """
    expected = {"source_window", "reference", "environment"}
    allowed = expected | {
        "robot_id",
        "robot_contract",
        "control",
        "observation",
        "domain_randomization",
        "reward",
        "termination",
        "reset",
    }
    if set(options) - allowed or expected - set(options):
        raise ValueError(
            "rl_tracking task_recipe must contain source_window, reference, and environment"
        )
    if "control" in options:
        action_scale_options_from_mapping(options)
    if (
        not isinstance(options["source_window"], Mapping)
        or not isinstance(options["reference"], Mapping)
        or not isinstance(options["environment"], Mapping)
    ):
        raise TypeError(
            "rl_tracking source_window, reference, and environment must be mappings"
        )
    return (
        SourceWindow.from_mapping(options["source_window"]),
        ReferenceOptions.from_mapping(options["reference"]),
        TableSceneOptions(),
        EnvironmentOptions.from_mapping(options["environment"]),
    )


def action_scale_options_from_mapping(options: Mapping[str, object]) -> ActionScaleOptions:
    """Parse the method-private shared residual scales from a task recipe."""
    control = options.get("control")
    if not isinstance(control, Mapping):
        raise ValueError("rl_tracking task_recipe requires a control mapping")
    return ActionScaleOptions.from_mapping(control)


def scene_visuals_from_mapping(value: Mapping[str, object]) -> dict[str, object]:
    """Validate the method-local light and material settings before assembly.

    Args:
        value: Resolved Hydra scene_visuals mapping.

    Returns:
        Validated settings, independent of the physical table configuration.
    """
    fields = {
        "headlight": {"ambient": 3, "diffuse": 3, "specular": 3},
        "key_light": {"direction": 3, "diffuse": 3, "castshadow": 0},
        "fill_light": {"direction": 3, "diffuse": 3, "castshadow": 0},
        "table": {"rgba": 4, "specular": 1, "shininess": 1, "reflectance": 1},
    }
    if set(value) != set(fields) | {"shadow_clip"}:
        raise ValueError(
            "scene_visuals requires shadow_clip, headlight, key_light, fill_light, table"
        )
    shadow_clip = finite_float(value["shadow_clip"], "scene_visuals.shadow_clip")
    if shadow_clip <= 0:
        raise ValueError("scene_visuals.shadow_clip must be positive")
    result = {"shadow_clip": shadow_clip}
    for section, sizes in fields.items():
        settings = mapping(value[section], f"scene_visuals.{section}")
        if set(settings) != set(sizes):
            raise ValueError(f"scene_visuals.{section} requires {sorted(sizes)}")
        result[section] = dict(settings)
        for name, size in sizes.items():
            item = settings[name]
            label = f"scene_visuals.{section}.{name}"
            if name == "castshadow":
                if not isinstance(item, bool):
                    raise TypeError(f"{label} must be boolean")
                continue
            if size == 1:
                numbers = [finite_float(item, label)]
            else:
                if not isinstance(item, (list, tuple)) or len(item) != size:
                    raise ValueError(f"{label} requires {size} numbers")
                numbers = [finite_float(x, label) for x in item]
            if name == "direction":
                if not any(numbers):
                    raise ValueError(f"{label} must be nonzero")
            elif any(x < 0 or x > 1 for x in numbers):
                raise ValueError(f"{label} must be in [0, 1]")
            result[section][name] = numbers[0] if size == 1 else numbers
    return result
