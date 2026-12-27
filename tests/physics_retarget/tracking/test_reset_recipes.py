"""Reset selection changes sampling without changing the shared training task."""

import copy

import numpy as np
import pytest

from leanretarget.physics_retarget.rl_tracking import RLTracking
from leanretarget.physics_retarget.tracking.reference import SourceWindow, saved_reference_window
from leanretarget.physics_retarget.tracking.terms.reset import lifecycle_contract_from_profile
from tests.fixtures.rl_tracking_config import resolved_options

_SETTINGS = resolved_options()


def options(recipe=None) -> dict:
    """The composed options, free to change, optionally with another sampling recipe."""
    value = copy.deepcopy(_SETTINGS)
    if recipe is not None:
        value["reset"]["frame_sampling"]["recipe"] = recipe
    return value


@pytest.mark.parametrize("recipe", [
    "uniform_sampling", "success_guided_sampling", "supermimic_sampling",
])
def test_the_task_spec_keeps_the_resolved_recipe(recipe):
    value = options(recipe)
    value["reset"]["full_sequence_probability"] = 0.3
    lifecycle = RLTracking.from_mapping(value).lifecycle
    assert lifecycle["full_sequence_probability"] == 0.3
    sampling = lifecycle["failure_sampling"]
    assert sampling["enabled"] == (recipe != "uniform_sampling")
    assert sampling.get("mode") == (None if recipe == "uniform_sampling" else recipe)
    assert lifecycle_contract_from_profile(lifecycle) == lifecycle


def test_stabilization_is_part_of_any_recipe_and_is_observed():
    value = options("success_guided_sampling")
    value["reset"]["state_initialization"]["stabilization"].update(
        enabled=True, mode="voc_roll_in",
    )
    method = RLTracking.from_mapping(value)
    assert method.collector["reset_stabilization"]["mode"] == "voc_roll_in"
    assert method.lifecycle["recovery_observation"] == "is_reset_recovery"


def test_saved_configurations_may_carry_removed_options_only_while_inactive():
    value = options()
    current = RLTracking.from_mapping(value)
    frames = value["reset"]["frame_sampling"]
    for name in ("zhang_success_guided_sampling", "bottleneck_sampling", "backward_sampling"):
        frames[name] = {"history_size": 1}
    cache = value["reset"]["state_initialization"]["state_cache"] = {"enabled": False}
    geometry = value["task"]["reward"]["terms"]["contact_geometry"] = {
        "enabled": False, "weight": 0.1,
    }
    saved = RLTracking.from_mapping(value)
    assert (saved.lifecycle, saved.collector) == (current.lifecycle, current.collector)
    assert saved.robot_profile["reward"] == current.robot_profile["reward"]
    for option, match in ((cache, "state_cache"), (geometry, "contact_geometry")):
        option["enabled"] = True
        with pytest.raises(ValueError, match=f"{match}.* was removed"):
            RLTracking.from_mapping(value)
        option["enabled"] = False
    frames["recipe"] = "bottleneck_sampling"
    with pytest.raises(ValueError, match="recipe must be one of"):
        RLTracking.from_mapping(value)


@pytest.mark.parametrize("fps,seconds,horizon_steps", [
    (30, 1 / 3, 10), (60, 1 / 3, 20), (30, .14, 5), (30, .10000000000000002, 3), (30, .001, 1),
])
def test_sampling_durations_use_the_reference_clock(fps, seconds, horizon_steps):
    value = options()
    value["task"]["reference"]["task_fps"] = fps
    value["task"]["environment"]["control_decimation"] = 120 // fps
    reset = value["reset"]["frame_sampling"]
    reset["uniform_sampling"]["success_horizon_s"] = seconds
    reset["success_guided_sampling"]["success_horizon_s"] = seconds
    reset["supermimic_sampling"]["episode_duration_s"] = seconds

    reset["recipe"] = "uniform_sampling"
    method = RLTracking.from_mapping(value)
    assert method.collector["collector_horizon_steps"] == horizon_steps

    reset["recipe"] = "success_guided_sampling"
    method = RLTracking.from_mapping(value)
    assert method.collector["collector_horizon_steps"] == horizon_steps
    sampling = method.lifecycle["failure_sampling"]["success_guided_sampling"]
    assert sampling["success_horizon_steps"] == horizon_steps

    reset["recipe"] = "supermimic_sampling"
    method = RLTracking.from_mapping(value)
    assert method.collector["collector_horizon_steps"] == horizon_steps
    # Conversion must not rewrite the requested seconds or the other recipes.
    assert reset["success_guided_sampling"]["success_horizon_s"] == seconds


@pytest.mark.parametrize("seconds,expected_horizon", [(None, None), (5.0, 150)])
def test_optional_sampling_windows_preserve_null_semantics(seconds, expected_horizon):
    value = options()
    reset = value["reset"]["frame_sampling"]
    reset["recipe"] = "uniform_sampling"
    reset["uniform_sampling"]["success_horizon_s"] = seconds
    assert RLTracking.from_mapping(value).collector["collector_horizon_steps"] == expected_horizon

    reset["recipe"] = "success_guided_sampling"
    reset["success_guided_sampling"].update(
        success_horizon_s=seconds, truncate_at_success_horizon=False,
    )
    method = RLTracking.from_mapping(value)
    assert method.collector["collector_horizon_steps"] is None
    sampling = method.lifecycle["failure_sampling"]["success_guided_sampling"]
    assert sampling["success_horizon_steps"] == expected_horizon


def test_saved_source_window_uses_source_grid_and_inclusive_nonzero_bounds():
    source = 6.15 + np.arange(5) / 30
    result = saved_reference_window(source, SourceWindow(source[1], source[3]))
    assert (result.start_index, result.stop_index, result.frame_count) == (1, 4, 3)
    assert saved_reference_window(source, SourceWindow()).frame_count == 5
    for window in (SourceWindow(end_s=6.0), SourceWindow(source[0]+.001, source[3]),
                   SourceWindow(source[2], source[2])):
        with pytest.raises(ValueError, match="saved reference"):
            saved_reference_window(source, window)


def test_only_the_selected_recipe_takes_effect():
    for recipe, other, field in (
        ("uniform_sampling", "supermimic_sampling", "gamma"),
        ("success_guided_sampling", "supermimic_sampling", "gamma"),
        ("supermimic_sampling", "success_guided_sampling", "target_success"),
    ):
        base = RLTracking.from_mapping(options(recipe))
        value = options(recipe)
        value["reset"]["frame_sampling"][other][field] = 0.5
        changed = RLTracking.from_mapping(value)
        assert (changed.lifecycle, changed.collector) == (base.lifecycle, base.collector)
    # Saved configurations predate the SuperMimic settings and select the older recipe.
    value = options("success_guided_sampling")
    del value["reset"]["frame_sampling"]["supermimic_sampling"]
    RLTracking.from_mapping(value)


def test_supermimic_sampling_cannot_resume():
    value = options("supermimic_sampling")
    value["training"]["resume_checkpoint"] = "unused.pt"
    with pytest.raises(ValueError, match="sampler state"):
        RLTracking.from_mapping(value)
