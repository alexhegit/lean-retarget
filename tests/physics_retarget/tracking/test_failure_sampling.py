"""Start samplers and the persisted sampling contract."""

import numpy as np
import pytest

from leanretarget.physics_retarget.tracking.terms.reset import (
    DEFAULT_SUCCESS_GUIDED_SAMPLING,
    LifecycleOptions,
    SuccessStartSampler,
    UniformStartSampler,
    lifecycle_contract_from_profile,
)


@pytest.mark.parametrize("frame_count", [1, 2, 120])
def test_uniform_starts_exclude_the_last_frame(frame_count: int) -> None:
    sampler = UniformStartSampler(frame_count, np.random.default_rng(189), task_fps=30.0)
    starts, _ = sampler.sample(10000)
    assert starts.min() == 0
    assert starts.max() == max(frame_count - 2, 0)
    assert sampler.sample(0)[0].shape == (0,)
    if frame_count == 120:
        assert np.bincount(starts // 24, minlength=5) == pytest.approx(np.full(5, 2000), rel=0.1)


@pytest.mark.parametrize("change,match", [
    ({"enabled": True}, "failure-adaptive"),  # the removed mode "tracking"
    ({"mode": "unknown"}, "failure_sampling.mode"),
    ({"mode": "success_guided_sampling", "success_guided_sampling": {"min_count": 101}},
     "min_count"),  # more than history_size
    ({"mode": "success_guided_sampling", "success_guided_sampling": {"epsilon": float("nan")}},
     "epsilon"),
])
def test_task_specs_with_invalid_sampling_are_rejected(change, match):
    profile = LifecycleOptions().to_mapping()
    profile["failure_sampling"].update(change)
    with pytest.raises(ValueError, match=match):
        lifecycle_contract_from_profile(profile)


def test_the_unimplemented_physical_state_library_is_rejected():
    profile = LifecycleOptions().to_mapping()
    profile["failure_sampling"]["use_physical_state_library"] = True
    with pytest.raises(NotImplementedError, match="use false to reset from reference states"):
        lifecycle_contract_from_profile(profile)


def test_success_guided_sampling_recent_outcomes_keep_duplicates_and_prefer_moderate_success():
    sampler = SuccessStartSampler(
        5, {**DEFAULT_SUCCESS_GUIDED_SAMPLING, "history_size": 4}, np.random.default_rng(7),
        task_fps=2,
    )
    np.testing.assert_array_equal(sampler.probabilities(), np.full(4, 0.25))
    # More than H results for frame 1, interleaved with other frames.
    sampler.finish(
        np.array([1, 0, 1, 2, 1, 1, 1, 1]),
        np.array([True, False, True, True, False, False, True, True]),
    )
    np.testing.assert_array_equal(sampler.counts, [1, 4, 1, 0])
    np.testing.assert_array_equal(sampler.success_rates(), [0, 0.5, 1, 0.5])
    q = sampler.probabilities()
    assert q[1] == q[3] > q[0] == q[2] > 0
    starts, bins = sampler.sample(20000)
    assert set(starts) == {0, 1, 2, 3}
    np.testing.assert_allclose(np.bincount(starts) / len(starts), q, atol=0.01)
    np.testing.assert_array_equal(bins, starts * sampler.bin_count // 5)
    # Cross the ring boundary again; only the last four actual outcomes count.
    sampler.finish(np.array([1, 1]), np.array([True, True]))
    assert sampler.success_rates()[1] == 1
    assert sampler.sample(0)[0].size == 0


def test_success_guided_sampling_waits_for_history_and_retains_uniform_exploration():
    sampler = SuccessStartSampler(
        4,
        {**DEFAULT_SUCCESS_GUIDED_SAMPLING, "min_count": 2, "uniform_ratio": 0.3,
         "target_success": 0.0, "concentration": 4.0},
        np.random.default_rng(7),
        task_fps=2,
    )
    sampler.finish(np.array([0, 1]), np.array([False, True]))
    np.testing.assert_allclose(sampler.probabilities(), np.full(3, 1 / 3))
    sampler.finish(np.array([0]), np.array([False]))
    np.testing.assert_allclose(sampler.probabilities(), [0.8, 0.1, 0.1])
    sampler.finish(np.array([1]), np.array([True]))
    q = sampler.probabilities()
    assert q[0] > q[1] > q[2] == pytest.approx(0.1)
    assert q.sum() == pytest.approx(1)


def test_success_guided_draws_follow_the_paper_equations():
    config = {**DEFAULT_SUCCESS_GUIDED_SAMPLING, "min_count": 1, "uniform_ratio": 0.3,
              "target_success": 0.0, "concentration": 4.0}
    sampler = SuccessStartSampler(6, config, np.random.default_rng(11), task_fps=2)
    sampler.finish(np.array([0, 1, 1, 3]), np.array([0, 1, 0, 1], dtype=bool))
    # Eligible starts only; unseen starts are excluded.
    p = np.array([0, 0.5, 0.5, 1, 0.5])
    eligible = sampler.counts >= 1
    w = 4 * np.log(1 - p + 1e-4)
    logits = np.logaddexp(np.maximum(w, np.log(1e-4)), np.log(1e-4)) / 2
    q = np.exp(np.where(eligible, logits, -np.inf) - logits[eligible].max())
    q = 0.3 * np.full(5, 0.2) + 0.7 * q / q.sum()
    np.testing.assert_array_equal(sampler.probabilities(), q)
    reference = np.random.default_rng(11).choice(5, size=50, p=q)
    np.testing.assert_array_equal(sampler.sample(50)[0], reference)
