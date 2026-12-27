"""Contract tests for reusable dataset-preprocessing temporal resampling."""

import numpy as np
import pytest

from leanretarget.runtime.temporal import (
    build_temporal_resample_plan,
    linear_resample,
    quaternion_slerp_resample,
)


def test_divisible_uniform_rates_copy_source_samples_without_interpolation() -> None:
    """Verify a 30 Hz source can directly serve a 15 Hz target grid."""
    source_timestamps = np.arange(4, dtype=np.float64) / 30.0
    source_values = np.asarray([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)

    plan = build_temporal_resample_plan(source_timestamps, target_fps=15.0)
    result = linear_resample(source_values, plan)

    np.testing.assert_allclose(plan.target_timestamps, [0.0, 2.0 / 30.0, 3.0 / 30.0])
    np.testing.assert_array_equal(plan.lower_indices, [0, 2, 3])
    assert plan.exact_source_samples.all()
    np.testing.assert_array_equal(result, source_values[[0, 2, 3]])


def test_nonuniform_source_clock_uses_timestamp_brackets_not_nominal_rate() -> None:
    """Verify the generic planner remains correct for irregular source samples."""
    source_timestamps = np.asarray([0.0, 0.03, 0.07, 0.1])
    source_values = source_timestamps[:, None].astype(np.float64)

    plan = build_temporal_resample_plan(source_timestamps, target_fps=20.0)
    result = linear_resample(source_values, plan)

    np.testing.assert_allclose(plan.target_timestamps, [0.0, 0.05, 0.1])
    np.testing.assert_array_equal(plan.lower_indices, [0, 1, 3])
    np.testing.assert_array_equal(plan.upper_indices, [0, 2, 3])
    np.testing.assert_allclose(plan.upper_weights, [0.0, 0.5, 0.0])
    np.testing.assert_allclose(result[:, 0], [0.0, 0.05, 0.1])


def test_quaternion_resampling_uses_shortest_path_slerp() -> None:
    """Verify an interpolated quaternion follows the shortest rotation arc."""
    source_timestamps = np.asarray([0.0, 0.1])
    source_quaternions = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [-np.cos(np.pi / 4.0), 0.0, 0.0, -np.sin(np.pi / 4.0)],
        ]
    )

    plan = build_temporal_resample_plan(source_timestamps, target_fps=20.0)
    result = quaternion_slerp_resample(source_quaternions, plan)

    np.testing.assert_allclose(result[0], source_quaternions[0])
    np.testing.assert_allclose(result[-1], source_quaternions[-1])
    np.testing.assert_allclose(result[1], [np.cos(np.pi / 8.0), 0.0, 0.0, np.sin(np.pi / 8.0)])
    np.testing.assert_allclose(np.linalg.norm(result, axis=-1), 1.0)


def test_single_source_sample_is_preserved_at_any_target_rate() -> None:
    """Verify resampling cannot invent duplicate timestamps for a one-frame clip."""
    plan = build_temporal_resample_plan(np.asarray([2.5]), target_fps=240.0)

    np.testing.assert_array_equal(plan.target_timestamps, [2.5])
    np.testing.assert_array_equal(plan.lower_indices, [0])
    assert plan.exact_source_samples.all()


@pytest.mark.parametrize(
    "timestamps",
    [np.asarray([]), np.asarray([0.0, 0.0]), np.asarray([0.0, np.nan])],
)
def test_invalid_source_clock_is_rejected(timestamps: np.ndarray) -> None:
    """Verify malformed source clocks fail before a plan is produced."""
    with pytest.raises(ValueError):
        build_temporal_resample_plan(timestamps, target_fps=30.0)
