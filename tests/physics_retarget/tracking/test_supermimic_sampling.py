"""SuperMimic return-based reset sampling: upstream parity and local extensions."""

from __future__ import annotations

import math

import pytest
import torch

from leanretarget.physics_retarget.tracking.terms.hand_tracking import HandTrackingTerm
from leanretarget.physics_retarget.tracking.terms.reward import RewardExtensions
from leanretarget.physics_retarget.tracking.terms.supermimic_sampling import (
    SuperMimicReturnSampler,
    reward_step_ceiling,
    supermimic_bin_count,
    validate_supermimic_sampling,
)

DEFAULTS = {
    "bin_duration_s": 0.2, "gamma": 0.99, "update_horizon_steps": 20, "memory": 256,
    "steepness": 25.0, "uniform_ratio": 0.5, "keep_ratio": 0.1,
}
# Upstream names: horizon, explore, keep.
_UPSTREAM = {"horizon": "update_horizon_steps", "explore": "uniform_ratio", "keep": "keep_ratio"}


def _sampler(num_envs=1, bin_count=4, frame_count=40, seed=None, **cfg):
    # max_step_reward 1 with gamma 0.99 gives v_max = 100.
    options = {**DEFAULTS, **{_UPSTREAM.get(key, key): value for key, value in cfg.items()}}
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return SuperMimicReturnSampler(
        frame_count=frame_count, task_fps=50.0, num_envs=num_envs, max_step_reward=1.0,
        options=options, bin_count=bin_count, generator=generator,
    )


def _step(s, frame, reward, terminated=False, clip_end=False, timed_out=False, valid=True):
    n = s._frames.shape[0]

    def full(value):
        return torch.as_tensor(value).expand(n).clone()

    published = s.record(
        full(frame), full(float(reward)), full(terminated), full(clip_end), full(timed_out),
        full(valid),
    )
    return s.probabilities.clone() if published else None


# Upstream tests (supermimic@5fb9229 tests/test_return_reset_sampler.py).


def test_unmeasured_bins_read_v_max_and_sampling_starts_uniform():
    s = _sampler(horizon=1)
    assert torch.equal(s.value, torch.full((4,), 100.0))
    assert torch.allclose(_step(s, 25, 1.0), torch.full((4,), 0.25))


def test_record_returns_a_distribution_every_horizon_steps():
    s = _sampler(horizon=3)
    assert _step(s, 5, 1.0) is None
    assert _step(s, 6, 1.0) is None
    w = _step(s, 7, 1.0)
    assert w is not None and abs(float(w.sum()) - 1.0) < 1e-6


def test_a_fall_stops_after_its_own_reward():
    s = _sampler(horizon=1)
    _step(s, 5, 0.3, terminated=True)
    assert abs(float(s.value[0]) - 0.3) < 1e-5


def test_a_clip_end_bootstraps_from_the_mean_value():
    s = _sampler(horizon=1)
    s.value[:] = torch.tensor([20.0, 40.0, 60.0, 80.0])
    _step(s, 39, 0.3, clip_end=True)
    assert abs(float(s.value[3]) - (0.3 + 0.99 * 50.0)) < 1e-4


def test_a_time_out_and_the_buffer_end_bootstrap_from_the_next_bin():
    for flags in ({"timed_out": True}, {}):
        s = _sampler(horizon=1)
        s.value[1] = 20.0
        _step(s, 9, 0.3, **flags)
        assert abs(float(s.value[0]) - (0.3 + 0.99 * 20.0)) < 1e-4


def test_returns_discount_back_from_a_fall():
    s = _sampler(horizon=3)
    _step(s, 0, 1.0)
    _step(s, 1, 1.0)
    _step(s, 2, 1.0, terminated=True)
    expected = (1 + 0.99 * (1 + 0.99) + (1 + 0.99) + 1) / 3
    assert abs(float(s.value[0]) - expected) < 1e-5


def test_episodes_split_samples():
    s = _sampler(horizon=2)
    _step(s, 0, 1.0, terminated=True)
    _step(s, 1, 0.5, terminated=True)
    assert float(s.count[0]) == 2.0
    assert abs(float(s.value[0]) - 0.75) < 1e-6


def test_value_is_an_exact_mean_up_to_memory_then_an_average_over_memory():
    s = _sampler(horizon=1, memory=4)
    for reward in (1.0, 2.0, 3.0, 4.0):
        _step(s, 5, reward, terminated=True)
    assert abs(float(s.value[0]) - 2.5) < 1e-6
    _step(s, 5, 9.0, terminated=True)
    assert abs(float(s.value[0]) - (2.5 + (9.0 - 2.5) / 5)) < 1e-6
    _step(s, 5, 9.0, terminated=True)
    assert float(s.count[0]) == 5.0


def test_focus_concentrates_on_low_return():
    s = _sampler(horizon=1, explore=0.0, keep=0.0)
    s.value[1] = 70.0
    w = _step(s, 25, 1.0)
    assert abs(float(w[1] / w[0]) - math.exp(25 * 0.3)) / math.exp(7.5) < 1e-3


def test_keep_holds_a_solved_hard_part_of_a_long_clip():
    s = _sampler(horizon=1, bin_count=64, frame_count=640, keep=0.1)
    s.value[10:12] = 0.0
    _step(s, 600, 1.0)
    s.value[10:12] = 100.0
    w = _step(s, 600, 1.0)
    explore_and_focus = 0.5 / 64 + 0.4 / 64
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert float(w[10:12].sum()) - 2 * explore_and_focus > 0.09
    assert abs(float(w[30]) - explore_and_focus) < 1e-4


def test_focus_spread_thin_earns_almost_no_keep():
    s = _sampler(horizon=1, bin_count=1000, frame_count=10000, keep=0.1)
    s.value[7] = 0.0
    _step(s, 9000, 1.0)
    s.value[7] = 100.0
    for _ in range(50):
        w = _step(s, 9000, 1.0)
    assert float(s.effort.sum() - s.effort[7]) < 0.06
    assert float(w[7]) - (0.9 / 1000) > 0.09


GOLDEN = [
    0.03130187, 0.03134733, 0.03201599, 0.03608831, 0.04007206, 0.31132525, 0.03760373,
    0.03675647, 0.07033682, 0.0331141, 0.03324675, 0.05272575, 0.05815605, 0.03189738,
    0.0314665, 0.13254566,
]


def test_golden_stream():
    s = _sampler(num_envs=4, bin_count=16, frame_count=160)
    gen = torch.Generator().manual_seed(99)
    weights = None
    for _ in range(60):
        frames = torch.randint(0, 160, (4,), generator=gen)
        rewards = torch.rand(4, generator=gen)
        terminated = torch.rand(4, generator=gen) < 0.15
        clip_end = (torch.rand(4, generator=gen) < 0.05) & ~terminated
        timed_out = (torch.rand(4, generator=gen) < 0.05) & ~terminated & ~clip_end
        if s.record(frames, rewards, terminated, clip_end, timed_out):
            weights = s.probabilities
    assert weights is not None
    assert torch.allclose(weights, torch.tensor(GOLDEN), atol=1e-6)


# Local extensions.


def test_failure_takes_precedence_over_a_simultaneous_clip_end_or_cutoff():
    for flags in ({"clip_end": True}, {"timed_out": True}, {"clip_end": True, "timed_out": True}):
        s = _sampler(horizon=1)
        _step(s, 5, 0.3, terminated=True, **flags)
        assert abs(float(s.value[0]) - 0.3) < 1e-5
    s = _sampler(horizon=1)
    s.value[:] = torch.tensor([20.0, 40.0, 60.0, 80.0])
    _step(s, 39, 0.3, clip_end=True, timed_out=True)
    assert abs(float(s.value[3]) - (0.3 + 0.99 * 50.0)) < 1e-4


def test_duplicate_visits_and_multiple_episodes_in_one_window():
    s = _sampler(horizon=4)
    _step(s, 0, 1.0)
    _step(s, 1, 1.0, terminated=True)
    _step(s, 3, 0.5)
    _step(s, 4, 0.5)
    first = ((1 + 0.99 * 1) + 1) / 2  # one fragment, two visits of bin 0
    g4 = 0.5 + 0.99 * 100.0  # window end: frame 5 is still bin 0, read before the update
    second = ((0.5 + 0.99 * g4) + g4) / 2
    assert float(s.count[0]) == 2.0
    assert abs(float(s.value[0]) - (first + second) / 2) < 1e-4


def test_invalid_steps_split_the_sequence_and_bootstrap_from_the_successor():
    s = _sampler(horizon=3)
    s.value[1] = 20.0
    _step(s, 9, 1.0)  # frame 10 lies in bin 1
    _step(s, 10, 7.0, valid=False)  # e.g. a numerical failure or an assisted step
    _step(s, 0, 2.0, terminated=True)
    assert float(s.count[0]) == 2.0
    assert abs(float(s.value[0]) - ((1.0 + 0.99 * 20.0) + 2.0) / 2) < 1e-4
    assert float(s.count[1]) == 0.0 and float(s.value[1]) == 20.0


def test_manual_split_bootstraps_the_last_valid_step_and_isolates_other_envs():
    s = _sampler(num_envs=2, horizon=2)
    s.value[1] = 20.0
    frames = torch.tensor([9, 9])
    ones = torch.ones(2)
    false = torch.zeros(2, dtype=torch.bool)
    s.record(frames, ones, false, false, false)
    s.split(torch.tensor([0]))
    s.record(torch.tensor([0, 10]), 2 * ones, torch.tensor([True, True]), false, false)
    # Env 0: two samples (bootstrapped frame 9, failed frame 0); env 1: one fragment.
    expected_env0 = [(1.0 + 0.99 * 20.0), 2.0]
    expected_env1 = 1.0 + 0.99 * 2.0
    assert float(s.count[0]) == 3.0
    assert abs(float(s.value[0]) - (sum(expected_env0) + expected_env1) / 3) < 1e-4


def test_a_wholly_invalid_window_skips_the_update():
    s = _sampler(horizon=2)
    assert _step(s, 5, 1.0, valid=False) is None
    assert _step(s, 6, 1.0, valid=False) is None
    assert s.update_count == 0 and float(s.effort.sum()) == 0.0
    assert torch.equal(s.count, torch.zeros(4))


def test_effort_persists_after_a_hard_bin_recovers():
    s = _sampler(horizon=1, memory=1)
    _step(s, 5, 0.0, terminated=True)  # bin 0 has zero return
    hard = float(s.normalized_effort()[0])
    for _ in range(5):
        _step(s, 5, 1.0)  # bin 0 recovers to a high return
    assert float(s.normalized_effort()[0]) > 0.25
    assert hard > float(s.normalized_effort()[1])


def test_distribution_bounds_reads_and_seeded_draws():
    s = _sampler(num_envs=2, horizon=1, bin_count=8, frame_count=80, seed=3)
    assert torch.allclose(s.probabilities, torch.full((8,), 1 / 8))
    s.value[2] = 0.0
    s.record(torch.tensor([30, 31]), torch.ones(2), *(torch.zeros(2, dtype=torch.bool),) * 3)
    q = s.probabilities.clone()
    assert abs(float(q.sum()) - 1.0) < 1e-6 and bool((q >= 0.5 / 8 - 1e-7).all())
    snapshot = s.snapshot()
    s.log(0.1)
    s.frame_probabilities()
    assert torch.equal(s.probabilities, q)
    assert snapshot["supermimic_sampling_probabilities"].tolist() == q.tolist()
    starts = s.sample(200_000)
    assert int(starts.min()) == 0 and int(starts.max()) == 78
    # Draw intervals use their own mapping, distinct from the visited-frame bins.
    drawn = torch.bucketize(starts, s._high, right=True)
    frequencies = torch.bincount(drawn, minlength=8).float() / len(starts)
    assert torch.allclose(frequencies, q, atol=3e-3)
    frame = s.frame_probabilities()
    assert len(frame) == 79 and abs(float(frame.sum()) - 1) < 1e-6
    draws = []
    for _ in range(2):
        again = _sampler(num_envs=2, horizon=1, bin_count=8, frame_count=80, seed=3)
        again.probabilities = q
        draws.append(again.sample(100))
    assert torch.equal(*draws)


def test_two_frame_reference_draws_frame_zero():
    s = SuperMimicReturnSampler(
        frame_count=2, task_fps=30.0, num_envs=1, max_step_reward=1.0, options=DEFAULTS,
    )
    assert s.bin_count == 1
    assert set(s.sample(32).tolist()) == {0}


@pytest.mark.parametrize(("frames", "fps", "duration", "bins"), [
    (160, 50.0, 0.2, 17), (159, 50.0, 0.2, 16), (300, 30.0, 0.2, 51), (300, 30.0, 1.0, 11),
    (4, 30.0, 0.2, 1), (2, 30.0, 0.2, 1), (3, 30.0, 0.01, 2),
])
def test_official_bin_count_capped_by_transitions(frames, fps, duration, bins):
    assert supermimic_bin_count(frames, fps, duration) == bins


def test_validation_rejects_bad_options():
    for key, value in (
        ("bin_duration_s", 0.0), ("bin_duration_s", float("inf")), ("gamma", 1.0),
        ("gamma", 0.0), ("update_horizon_steps", 0), ("memory", 1.5), ("steepness", -1.0),
        ("uniform_ratio", -0.1), ("keep_ratio", 0.5),
    ):
        with pytest.raises((ValueError, TypeError), match=key.split("_")[0]):
            validate_supermimic_sampling({**DEFAULTS, key: value}, "s")


def test_reward_ceiling_units():
    weights = {
        "object_keypoint": 1.5, "object_linear_velocity": 0.2, "object_angular_velocity": 0.2,
        "action_l2": 0.0, "action_out_of_bounds": 0.0, "constant_baseline": 0.15,
    }
    extensions = RewardExtensions(
        # The bounded terms count; the acceleration costs do not.
        hand_tracking=(
            HandTrackingTerm("position_exp", "wrist_position", 0.05, 0.02),
            HandTrackingTerm("velocity", "finger_joint", 0.05, 0.3),
        ),
        joint_target_acceleration={"relative": 3.0e-5, "absolute": 1.5e-5},
    )
    dt, expected = 1 / 30, 2.75
    assert reward_step_ceiling(
        weights, extensions, control_dt=dt,
    ) == pytest.approx(expected * dt)
    assert reward_step_ceiling(
        {**weights, "action_l2": 1.0}, extensions, control_dt=dt,
    ) == pytest.approx((expected + 1.0) * dt)
    with pytest.raises(ValueError, match="ceiling"):
        reward_step_ceiling(
            dict.fromkeys(weights, 0.0), RewardExtensions(0.0, object_orientation_weight=0.0),
            control_dt=dt,
        )
