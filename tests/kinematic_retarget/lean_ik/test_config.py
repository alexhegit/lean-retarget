"""lean_ik options: solver settings are validated, and temporal weights follow the clock."""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from leanretarget.kinematic_retarget.lean_ik.config import LeanIkConfig, frame_motion_weights

CONFIG = Path(__file__).parents[3] / "conf" / "stage" / "kinematic" / "lean_ik.yaml"


def _options():
    options = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    assert options.pop("name") == "lean_ik"
    return options


@pytest.mark.parametrize("path, value, message", [
    ("joint_optimization.enabled", 1, "joint_optimization.enabled"),
    ("joint_optimization.max_iterations", 0, "joint_optimization.max_iterations"),
    ("joint_optimization.trust_region.initial_radius", 1e9, "initial_radius <= max_radius"),
    ("joint_optimization.trust_region.expand_ratio", 0, "shrink_ratio < expand_ratio"),
    ("joint_optimization.trust_region.unknown", 0, "trust_region requires"),
    ("objective.temporal_smoothing.acceleration", -1.0, "temporal_smoothing.acceleration"),
])
def test_invalid_options_are_rejected(path, value, message):
    options = OmegaConf.create(_options())
    LeanIkConfig.from_options(OmegaConf.to_container(options))
    OmegaConf.update(options, path, value, force_add=True)
    with pytest.raises(ValueError, match=message):
        LeanIkConfig.from_options(OmegaConf.to_container(options))


def test_frame_motion_weights_follow_the_solve_clock():
    clock = np.arange(5) / 120.0
    clock[-1] -= 0.004  # the last interval of a resampled clock can be shorter
    smoothing = {"first_frame": 0.001, "velocity": 0.5 / 120.0**2}
    weights = frame_motion_weights(smoothing, clock, 5)
    np.testing.assert_allclose(weights[:4], [0.001, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(weights[4], smoothing["velocity"] / (1 / 120.0 - 0.004) ** 2)
    # At 30 fps a frame spans four times as long: the same weight per frame is 16x smaller.
    at_30_fps = frame_motion_weights(smoothing, np.arange(3) / 30.0, 3)
    np.testing.assert_allclose(at_30_fps[1:], 0.5 / 16)
    with pytest.raises(ValueError, match="velocity needs one increasing timestamp"):
        frame_motion_weights(smoothing, None, 3)
