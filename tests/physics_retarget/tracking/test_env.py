"""The training environment: rewards, observations, control, resets and episodes."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import leanretarget.physics_retarget.tracking.task_spec as task_spec
import leanretarget.physics_retarget.tracking.terms.control as control
import leanretarget.physics_retarget.tracking.terms.hand_tracking as hand_tracking
import leanretarget.physics_retarget.tracking.terms.observation as observation
import leanretarget.physics_retarget.tracking.terms.reset as reset
import leanretarget.physics_retarget.tracking.terms.reward as reward
import leanretarget.physics_retarget.tracking.terms.tensor_observation as tensor_observation
import leanretarget.physics_retarget.tracking.terms.tensor_reward as tensor_reward
import leanretarget.physics_retarget.tracking.terms.termination as termination
from leanretarget.physics_retarget.tracking.backend.step_graph import StepLog
from leanretarget.physics_retarget.tracking.terms.control import (
    ActionScaleOptions,
    build_action_scale_contract,
)
from leanretarget.physics_retarget.tracking.terms.guided_starts import GuidedStartWindows
from leanretarget.physics_retarget.tracking.terms.joint_layout import JointLayout
from leanretarget.physics_retarget.tracking.terms.segment_diagnostics import SegmentDiagnostics


@pytest.fixture
def success_guided_task(sampling_task):
    task = sampling_task
    task._guided_starts = GuidedStartWindows(
        reset.SuccessStartSampler(
            20, reset.DEFAULT_SUCCESS_GUIDED_SAMPLING, task._lifecycle_rng, task_fps=2.0,
        ), 4, None, task.device,
    )
    return task


def test_success_guided_sampling_attributes_outcome_to_physical_start_before_resampling(
    success_guided_task,
):
    task = success_guided_task
    task._guided_starts.diagnostics = SegmentDiagnostics(20, 2., None, task.device)
    sampler = task._guided_starts.sampler
    sampler.sample = lambda count, **kwargs: (np.array([2, 2, 5, 7]), np.array([1, 1, 2, 3]))
    state, info = task._build_reset_plan(torch.arange(4))
    np.testing.assert_array_equal(state["robot_q"][:, 0], [2, 2, 5, 7])
    np.testing.assert_array_equal(state["robot_dq"][:, 0], [-2, -2, -5, -7])
    task._autoreset_reset_active = True
    task._snapshot = lambda indices: {}
    task._observation_buffer = SimpleNamespace(reset=lambda *args, **kwargs: None)
    task._observation = lambda *args, **kwargs: {"obs": torch.zeros((4, 1))}
    task.observation_manager.reset(torch.arange(4))
    task.observation_manager.compute(update_history=True)
    np.testing.assert_array_equal(task._guided_starts.starts, [2, 2, 5, 7])
    np.testing.assert_array_equal(
        task._reference_start_indices, np.array([2, 2, 5, 7]),
    )
    # Success, failure on the last frame, censored timeout, forced validation.
    task._state.info["steps"][:] = 3
    task._state.info["tracking_reward"]["termination"]["demo_end"][:] = torch.tensor(
        [True, True, False, True]
    )
    task._tracking_failed[1] = True
    task._state.terminated[:] = torch.tensor([True, True, False, True])
    task._state.truncated[2] = True
    task._guided_starts.active[3] = False

    def resample():
        assert sampler.counts.sum() == sampler.counts[2] == 2
        assert sampler.success_rates()[2] == 0.5
        task._build_reset_plan(torch.arange(4))

    task.on_reset = resample
    task._reset_done_envs()
    assert task._guided_starts.skipped_truncations == 1
    log = task.pop_episode_log()
    assert log["Sampling/reset_count"] == 8
    assert log["Sampling/visited_frame_fraction"] == pytest.approx(1 / 19)
    segments = task.pop_segment_diagnostics()
    assert segments["start_success_count"].sum() == segments["start_success_count"][2] == 1
    assert segments["start_failure_count"].sum() == segments["start_failure_count"][2] == 1
    assert segments["start_censored_count"].sum() == segments["start_censored_count"][5] == 1
    assert np.isnan(segments["success_guided_sampling_success_rate"][5])


@pytest.mark.parametrize("collect", [False, True])
def test_training_episode_switch_controls_cutoffs_and_outcomes(success_guided_task, collect):
    task = success_guided_task
    task._collect_training_episodes = collect
    task._cfg.collector_horizon_steps = 3
    task._guided_starts.horizon = 3
    task._program.max_episode_steps = 20
    state = task._state
    state.terminated[:] = False
    state.info["steps"][:] = torch.tensor([3, 4, 19, 20])
    np.testing.assert_array_equal(task._compute_truncated(state), [collect, collect, collect, True])

    state.info["steps"][:] = 3
    state.truncated[:] = True
    task._guided_starts.active[:] = True
    task._training_episodes[:] = collect
    resets = []
    task.on_reset = lambda: resets.append(True)
    task._reset_done_envs()
    assert resets == [True]
    assert task._guided_starts.sampler.counts.sum() == (4 if collect else 0)
    assert task._episode_log.episodes["ended"] == (4 if collect else 0)


def test_mixed_reset_resamples_roles_and_excludes_full_episodes_from_sampler(success_guided_task):
    task = success_guided_task
    task._full_sequence_probability = 0.05
    task._cfg.collector_horizon_steps = 3
    task._guided_starts.horizon = 3
    task._program.max_episode_steps = 20
    draws = iter([np.array([0.01, 0.6, 0.02, 0.8]), np.array([0.8, 0.01, 0.9, 0.02])])
    task._lifecycle_rng = SimpleNamespace(random=lambda count: next(draws))
    sampler = task._guided_starts.sampler
    sampler.sample = lambda count, **kwargs: (np.array([0, 7]), np.array([0, 3]))
    task._build_reset_plan(torch.arange(4))
    np.testing.assert_array_equal(task._full_sequence_episodes, [True, False, True, False])
    np.testing.assert_array_equal(task._guided_starts.active, [False, True, False, True])
    np.testing.assert_array_equal(task._reference_start_indices, [0, 0, 0, 7])
    state = task._state
    state.info["steps"][:] = 3
    state.terminated[:] = False
    np.testing.assert_array_equal(task._compute_truncated(state), [False, True, False, True])
    state.truncated[:] = task._compute_truncated(state)
    task._reset_done_envs()
    assert sampler.counts[0] == sampler.counts[7] == 1
    assert sampler.counts.sum() == 2
    assert task._episode_log.full_totals == {"success": 0, "failure": 0, "censored": 0}

    # Both full episodes end; failure at demo end must win over completion.
    state.info["steps"][:] = 19
    state.terminated[:] = torch.tensor([True, False, True, False])
    state.truncated[:] = False
    state.info["tracking_reward"]["termination"]["demo_end"][:] = state.terminated
    task._tracking_failed[2] = True
    task._reset_done_envs()
    assert sampler.counts.sum() == 2  # Neither full episode writes local-window history.
    assert task._episode_log.full_totals == {"success": 1, "failure": 1, "censored": 0}
    log = task.pop_episode_log()
    assert log["Episode/full_success_rate"] == 0.5
    assert log["Episode/full_completed_count"] == 2
    assert log["Episode/full_completion_fraction"] == pytest.approx((1 + 18 / 19) / 2)
    assert log["Episode/success_rate"] == 1
    assert log["Episode/completed_count"] == 2
    assert "Episode/full_success_rate" not in task.pop_episode_log()
    assert task._episode_log.full_totals == {"success": 1, "failure": 1, "censored": 0}

    task._build_reset_plan(torch.arange(4))
    np.testing.assert_array_equal(task._full_sequence_episodes, [False, True, False, True])
    assert task.finalize_full_sequence_stats() == {"success": 1, "failure": 1, "censored": 2}
    assert task.finalize_full_sequence_stats() == {"success": 1, "failure": 1, "censored": 2}
    assert task.pop_episode_log()["Diagnostics/Episode/full_censored_count"] == 2


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_mixed_reset_extremes_and_forced_validation(success_guided_task, probability):
    task = success_guided_task
    task._full_sequence_probability = probability
    task._guided_starts.sampler.sample = lambda count, **kwargs: (
        np.zeros(count, dtype=int), np.zeros(count, dtype=int),
    )
    task._build_reset_plan(torch.arange(4))
    assert int(task._full_sequence_episodes.sum()) == int(probability * 4)
    assert int(task._guided_starts.active.sum()) == int((1 - probability) * 4)
    task._validation_reference_start = 0
    task._build_reset_plan(torch.arange(4))
    assert not task._full_sequence_episodes.any()
    assert not task._guided_starts.active.any()
    assert not task._training_episodes.any()


def test_uniform_horizon_only_truncates_local_training(sampling_task):
    task = sampling_task
    task._cfg.collector_horizon_steps = 3
    task._program.max_episode_steps = 20
    task._full_sequence_probability = 0.1
    task._lifecycle_rng = SimpleNamespace(random=lambda count: np.array([.02, .6, .4, .9]))
    task._build_reset_plan(torch.arange(4))
    task._validation_reference_start = 0
    task._build_reset_plan(torch.tensor([3]))
    task._validation_reference_start = None

    state = task._state
    state.info["steps"][:] = 2
    state.terminated[:] = False
    assert not task._compute_truncated(state).any()
    state.info["steps"][:] = 3
    state.terminated[2] = True
    task._tracking_failed[2] = True
    state.truncated[:] = task._compute_truncated(state)
    assert state.truncated.tolist() == [False, True, False, False]
    task._reset_done_envs()
    assert task._episode_log.episodes["success_at_horizon"] == 1
    assert task._episode_log.episodes["failure"] == 1


def test_success_guided_sampling_ignores_initial_manual_validation_and_zero_step_episodes(
    success_guided_task,
):
    task = success_guided_task
    task._initial_reset_pending = True
    task._reset_done_envs()
    task._initial_reset_pending = False
    task._build_reset_plan(torch.arange(4))
    assert task._guided_starts.active.all()
    assert task._guided_starts.sampler.counts.sum() == 0
    task._state.info["steps"][:] = 0
    task._reset_done_envs()
    task._validation_reference_start = 0
    task._build_reset_plan(torch.arange(4))
    task._validation_reference_start = None
    assert not task._guided_starts.active.any()
    task._state.info["steps"][:] = 3
    task._reset_done_envs()
    assert task._guided_starts.sampler.counts.sum() == 0


def test_success_guided_sampling_window_ends_before_an_unlimited_episode(success_guided_task):
    """A guided window shorter than the episode is scored once, at its own horizon."""
    task = success_guided_task
    task._guided_starts.diagnostics = SegmentDiagnostics(20, 2., 3, task.device)
    sampler = task._guided_starts.sampler
    task._cfg.collector_horizon_steps = None
    task._guided_starts.horizon = 3
    task._guided_starts.active[:] = True
    task._guided_starts.starts[:] = torch.arange(4)
    state = task._state
    # Window completion, boundary failure, natural end, premature truncation.
    state.info["steps"][:] = torch.tensor([3, 3, 2, 2])
    state.terminated[:] = torch.tensor([False, True, True, False])
    state.truncated[:] = torch.tensor([False, True, False, True])
    state.info["tracking_reward"]["termination"]["demo_end"][2] = True
    task._tracking_failed[1] = True
    task._reset_done_envs()

    task.step_counter = 3
    state.info["log"] = {}
    task.step(torch.zeros((4, 1)))
    np.testing.assert_array_equal(sampler.counts[:4], [1, 1, 1, 0])
    np.testing.assert_array_equal(sampler.success_rates()[:3], [1, 0, 1])
    log = task.pop_episode_log()
    assert log["Sampling/window_outcome_count"] == 3
    assert log["Sampling/window_success_count"] == 2
    assert log["Sampling/window_horizon_success_count"] == 1
    assert log["Sampling/window_censored_count"] == 1
    segments = task.pop_segment_diagnostics()
    np.testing.assert_array_equal(segments["start_success_count"][:4], [1, 0, 1, 0])
    np.testing.assert_array_equal(segments["start_failure_count"][:4], [0, 1, 0, 0])
    np.testing.assert_array_equal(segments["start_censored_count"][:4], [0, 0, 0, 1])
    assert log["Episode/success_rate"] == 0.5  # Counts completed episodes only.

    # A later failure must not overwrite or duplicate a completed window.
    state.info["steps"][:] = 4
    state.terminated[:] = True
    state.truncated[:] = False
    task._tracking_failed[:] = True
    task._reset_done_envs()
    segments = task.pop_segment_diagnostics()
    assert sum(segments[key].sum() for key in (
        "start_success_count", "start_failure_count", "start_censored_count",
    )) == 0
    np.testing.assert_array_equal(sampler.counts[:4], [1, 1, 1, 0])
    np.testing.assert_array_equal(sampler.success_rates()[:3], [1, 0, 1])


@pytest.fixture
def mixture_task(success_guided_task):
    task = success_guided_task
    task._guided_starts.sampler = reset.SuccessStartSampler(20, {
        "history_size": 100, "success_horizon_steps": None, "uniform_ratio": 0.3,
        "target_success": 0.5, "concentration": 1.0, "temperature": 2.0, "epsilon": 1e-4,
    }, task._lifecycle_rng, task_fps=2.0)
    task._program.max_episode_steps = 20
    task.step_counter = 1
    task._state.info["log"] = {}
    return task


@pytest.mark.parametrize("horizon", [3, None])
def test_success_guided_sampling_records_one_local_outcome_per_episode(mixture_task, horizon):
    task = mixture_task
    sampler = task._guided_starts.sampler
    task._guided_starts.diagnostics = SegmentDiagnostics(20, 2., horizon, task.device)
    task._cfg.collector_horizon_steps = task._guided_starts.horizon = horizon
    task._full_sequence_probability = 0.1
    # Env 0 is a dedicated full sequence; env 1 is a local reset drawn at frame 0.
    task._lifecycle_rng = SimpleNamespace(random=lambda count: np.array([.05, .5, .5, .5]))
    sampler.sample = lambda count: (np.array([0, 4, 6]), np.array([0, 0, 0]))
    task._build_reset_plan(torch.arange(4))
    np.testing.assert_array_equal(task._guided_starts.active, [False, True, True, True])
    np.testing.assert_array_equal(task._guided_starts.starts, [0, 0, 4, 6])

    state = task._state
    masks = state.info["tracking_reward"]["termination"]
    end = 3 if horizon is not None else None
    # Env 1 succeeds (cutoff or suffix end), env 2 fails on the final transition,
    # env 3 times out before either success condition.
    state.info["steps"][:] = torch.tensor([3, end or 19, end or 15, 2])
    state.terminated[:] = torch.tensor([False, horizon is None, True, False])
    task._tracking_failed[:] = torch.tensor([False, False, True, False])
    masks["demo_end"][:] = torch.tensor([False, horizon is None, horizon is None, False])
    state.truncated[:] = task._compute_truncated(state)
    np.testing.assert_array_equal(state.truncated, [False, horizon is not None, False, False])
    state.truncated[3] = True
    task._reset_done_envs()
    task.step(torch.zeros((4, 1)))  # No duplicate for windows already recorded.
    np.testing.assert_array_equal(np.flatnonzero(sampler.counts), [0, 4])
    assert sampler.counts.sum() == 2
    rates = sampler.success_rates()
    assert rates[0] == 1 and rates[4] == 0 and sampler.counts[6] == 0

    # The full-sequence episode at frame 0 ends successfully without a local entry.
    state.info["steps"][:] = 19
    state.terminated[:] = torch.tensor([True, False, False, False])
    state.truncated[:] = False
    task._tracking_failed[:] = False
    masks["demo_end"][:] = state.terminated
    task._reset_done_envs()
    assert sampler.counts[0] == 1
    assert task._episode_log.full_totals["success"] == 1

    # An early failure is observed; a forced reset contributes nothing.
    task._full_sequence_probability = None
    sampler.sample = lambda count: (np.full(count, 9), np.zeros(count, dtype=int))
    task._build_reset_plan(torch.arange(4))
    state.info["steps"][:] = 1
    state.terminated[:] = torch.tensor([True, False, False, False])
    task._tracking_failed[:] = state.terminated
    masks["demo_end"][:] = False
    task._reset_done_envs()
    task._build_reset_plan(torch.arange(1, 4))
    assert sampler.counts[9] == 1 and sampler.success_rates()[9] == 0

    log = task.pop_episode_log()
    q = sampler.probabilities()
    # Without the outer branch, the overall and local frame-zero masses coincide.
    assert log["Sampling/start_zero_probability"] == pytest.approx(q[0])
    assert "Sampling/success_guided_sampling_start_zero_probability" not in log
    segments = task.pop_segment_diagnostics()
    np.testing.assert_array_equal(np.flatnonzero(segments["start_success_count"]), [0])
    np.testing.assert_array_equal(np.flatnonzero(segments["start_failure_count"]), [4, 9])
    np.testing.assert_array_equal(np.flatnonzero(segments["start_censored_count"]), [6])


def test_success_guided_sampling_logs_local_and_outer_frame_zero_probability(mixture_task):
    task = mixture_task
    task._full_sequence_probability = 0.1
    log = task.pop_episode_log()
    local = log["Sampling/success_guided_sampling_start_zero_probability"]
    assert local == pytest.approx(1 / 19)
    assert log["Sampling/start_zero_probability"] == pytest.approx(0.9 / 19 + 0.1)
    json.dumps(log, allow_nan=False)

    task._guided_starts.sampler.finish(np.array([0]), np.array([False]))
    observed = task.pop_episode_log()
    assert observed["Sampling/start_zero_success_rate"] == 0.0
    json.dumps(observed, allow_nan=False)


def test_success_guided_sampling_credits_roll_in_outcomes_to_sampled_target(mixture_task):
    task = mixture_task
    sampler = task._guided_starts.sampler
    task._roll_in = True
    task._recovery_steps = 3
    task._roll_in_reached = torch.zeros(4, dtype=torch.bool)
    task._cfg.collector_horizon_steps = task._guided_starts.horizon = 2
    sampler.sample = lambda count: (np.array([2, 5, 8, 10]), np.zeros(count, dtype=int))
    task._build_reset_plan(torch.arange(4))
    np.testing.assert_array_equal(task._reference_start_indices, [0, 2, 5, 7])
    np.testing.assert_array_equal(task._recovery_lengths, [2, 3, 3, 3])

    state = task._state
    # Roll-in failure, success after the unassisted window, and two live episodes.
    state.info["steps"][:] = torch.tensor([1, 5, 4, 2])
    state.terminated[:] = torch.tensor([True, False, False, False])
    task._tracking_failed[:] = state.terminated
    state.truncated[:] = task._compute_truncated(state)
    np.testing.assert_array_equal(state.truncated, [False, True, False, False])
    task._reset_done_envs()
    np.testing.assert_array_equal(np.flatnonzero(sampler.counts), [2, 5])
    assert sampler.success_rates()[2] == 0 and sampler.success_rates()[5] == 1


@pytest.mark.parametrize("horizon", [None, 5])
def test_episode_outcomes_use_collector_horizon_and_failure_priority(sampling_task, horizon):
    task = sampling_task
    task._start_sampler = None
    task._cfg.collector_horizon_steps = horizon
    state = task._state
    masks = state.info["tracking_reward"]["termination"]
    state.info["steps"][:] = torch.tensor([4, 5, 5, 2])
    task._tracking_failed[:] = torch.tensor([True, True, False, False])
    masks["object_deviation"][:2] = True
    masks["non_finite_observation"][1] = True
    masks["object_orientation"][1] = True  # Overlapping reasons count one failure.
    masks["object_joint"][1] = True
    masks["demo_end"][3] = True
    task._reset_done_envs()
    # Another small batch proves rates use episode counts, not mean batch rates.
    state.terminated[:] = torch.tensor([True, False, False, False])
    task._tracking_failed[:] = False
    for mask in masks.values():
        mask[:] = False
    state.info["steps"][:] = 1  # Early interruption: censored.
    task._reset_done_envs()
    log = task.pop_episode_log()
    successes = 1 + int(horizon is not None)
    assert log["Diagnostics/Episode/ended_count"] == 5
    assert log["Episode/completed_count"] == successes + 2
    assert log["Episode/success_rate"] == successes / (successes + 2)
    assert log["Diagnostics/Episode/failure_rate"] == 2 / (successes + 2)
    assert log["Diagnostics/Episode/censored_count"] == 3 - successes
    assert log["Diagnostics/Episode/success_at_demo_end_count"] == 1
    assert log["Diagnostics/Episode/success_at_horizon_count"] == int(horizon is not None)
    assert log["Diagnostics/Episode/failure_reason/non_finite_observation_count"] == 1
    assert log["Diagnostics/Episode/failure_reason/object_joint_count"] == 1
    assert log["Diagnostics/Episode/failure_reason/object_joint_rate"] == 1 / (successes + 2)
    empty = task.pop_episode_log()
    assert empty["Episode/completed_count"] == 0
    assert "Episode/success_rate" not in empty


def test_physics_step_observer_sees_every_substep_and_is_off_by_default(sampling_task):
    task, calls, seen = sampling_task, [], []
    task._backend = SimpleNamespace(step_tensor=lambda ctrl, nsteps: calls.append(nsteps))
    task._cfg.sim_substeps = 4
    task.physics_step_observer = None
    task._step_physics("ctrl")
    assert calls == [4]  # training keeps one backend call per control period
    task.physics_step_observer = lambda env: seen.append(len(calls))
    task._step_physics("ctrl")
    assert calls == [4, 1, 1, 1, 1] and seen == [2, 3, 4, 5]
    # A staged wrench lasts one backend call: the held disturbance is staged again for each
    # later substep, and force pulses are not observed.
    applied, task._object_wrench = [], "held"
    task._disturbance_wrench = SimpleNamespace(apply=applied.append)
    task._step_physics("ctrl")
    assert applied == ["held"] * 3
    task._randomization.pulse_terms = ("body_force",)
    with pytest.raises(RuntimeError, match="without pulses"):
        task._step_physics("ctrl")


def test_episode_outcomes_exclude_initial_reset_and_validation(sampling_task):
    task = sampling_task
    task._start_sampler = None
    task._state.info["tracking_reward"]["termination"]["demo_end"][:] = True
    task._initial_reset_pending = True
    task._reset_done_envs()
    task._initial_reset_pending = False
    task._training_episodes[:] = False
    task._reset_done_envs()
    assert task.pop_episode_log()["Diagnostics/Episode/ended_count"] == 0


def test_reset_log_weights_events_and_clears_each_window(success_guided_task):
    task = success_guided_task
    batches = iter([np.array([0]), np.array([4, 8, 12]), np.array([0, 10])])
    task._guided_starts.sampler.sample = lambda count, **kwargs: (
        next(batches), np.zeros(count, dtype=int),
    )
    task._build_reset_plan(np.array([0]))
    task._build_reset_plan(np.array([1, 2, 3]))
    # A fixed frame-0 diagnostic must not inflate training reset statistics.
    task._validation_reference_start = 0
    task._build_reset_plan(np.arange(4))
    task._validation_reference_start = None

    result = task.pop_episode_log()
    assert result["Sampling/reset_count"] == 4
    assert result["Sampling/reset_zero_count"] == 1
    assert result["Sampling/reset_frame_mean"] == 6.0
    assert result["Sampling/reset_zero_fraction"] == 0.25
    # Equal weighting of the two reset batches would incorrectly give 4 and 0.5.
    empty = task.pop_episode_log()
    assert empty["Sampling/reset_count"] == 0
    assert empty["Sampling/reset_zero_count"] == 0
    assert "Sampling/reset_frame_mean" not in empty
    assert "Sampling/reset_zero_fraction" not in empty

    task._build_reset_plan(np.array([0, 1]))
    following = task.pop_episode_log()
    assert following["Sampling/reset_count"] == 2
    assert following["Sampling/reset_frame_mean"] == 5.0
    assert following["Sampling/reset_zero_fraction"] == 0.5


@pytest.mark.parametrize("path", ["../outside.npz", "/outside.npz"])
def test_task_files_must_stay_inside_the_job(tmp_path, path):
    with pytest.raises(ValueError, match="must remain inside the task job"):
        task_spec._resolve_local_path(tmp_path, path, "arrays_file")


def test_task_clock_requires_timeout_to_cover_every_reference_frame() -> None:
    """Allow a final demo transition without also reporting a timeout."""
    timestamps = np.asarray([0.0, 1.0 / 30.0])
    task_spec._validate_clock(
        timestamps,
        {"frame_count": 2, "max_episode_steps": 2},
    )

    with pytest.raises(ValueError, match="max_episode_steps must be at least"):
        task_spec._validate_clock(
            timestamps,
            {"frame_count": 2, "max_episode_steps": 1},
        )


def test_reward_terms_use_point_and_raw_action_semantics(native_reward_weights) -> None:
    """Check known reward scales, raw actions, and penalties."""
    values = tensor_reward.compute_tracking_reward(
        keypoint_residuals=torch.as_tensor([[[0.04, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
        object_joint_error_rad=torch.as_tensor([[-0.2]]),
        object_orientation_error_rad=torch.as_tensor([[0.2, 0.0]]),
        object_linear_velocity_error=torch.as_tensor([[0.1, 0.0, 0.0]]),
        object_angular_velocity_error=torch.as_tensor([[0.5, 0.0, 0.0]]),
        raw_action=torch.as_tensor([[2.0, 0.0]]),
        weights={
            **native_reward_weights, "action_l2": 0.5, "action_out_of_bounds": 1.0,
        },
        failed=torch.as_tensor([True]),
    )
    np.testing.assert_allclose(values.object_keypoint, np.exp(-1.0))
    np.testing.assert_allclose(values.object_linear_velocity, np.exp(-1.0), rtol=1e-6)
    np.testing.assert_allclose(values.object_angular_velocity, np.exp(-1.0), rtol=1e-6)
    np.testing.assert_allclose(values.action_l2, np.exp(-2.0))
    np.testing.assert_allclose(values.action_out_of_bounds, np.exp(-1.0))
    np.testing.assert_allclose(values.early_termination, [-30.0])
    np.testing.assert_allclose(
        values.total,
        1.5 * values.object_keypoint
        + 0.2 * values.object_linear_velocity
        + 0.2 * values.object_angular_velocity
        + 0.5 * values.action_l2
        + 0.15
        + values.action_out_of_bounds
        + values.early_termination
        + reward.RewardExtensions().object_joint_weight * values.object_joint
        + reward.RewardExtensions().object_orientation_weight * values.object_orientation,
    )


@pytest.fixture
def object_tracking_inputs(native_reward_weights):
    """A perfect two-part object with no action or wrist error."""
    return {
        "keypoint_residuals": torch.zeros((1, 2, 3), dtype=torch.float64),
        "object_joint_error_rad": torch.zeros((1, 2), dtype=torch.float64),
        "object_orientation_error_rad": torch.zeros((1, 2), dtype=torch.float64),
        "object_linear_velocity_error": torch.zeros((1, 3), dtype=torch.float64),
        "object_angular_velocity_error": torch.zeros((1, 3), dtype=torch.float64),
        "raw_action": torch.zeros((1, 2), dtype=torch.float64),
        "weights": native_reward_weights,
        "failed": torch.zeros(1, dtype=torch.bool),
        "parameters": reward.RewardParameters(failure_penalty=-30.0),
    }


def test_target_acceleration_skips_reset_warmup():
    history = tensor_reward.JointTargetHistory(
        4, torch.ones(2), 1 / 30, accelerations=("absolute",)
    )
    squared = history.squared_accelerations["absolute"]
    for step, target in enumerate((0., 0.1, 0.4)):
        history.update(torch.full((4, 2), target))
        assert bool((squared > 0).all()) is (step == 2)
        assert bool(squared.any()) is (step == 2)
    torch.testing.assert_close(squared, torch.full((4, 2), (0.2 * 900) ** 2))
    history.reset(torch.tensor([1]))
    history.update(torch.ones(4, 2))
    assert squared[1].sum() == 0
    assert squared[0].sum() > 0


def test_acceleration_from_base_is_free_while_the_offset_is_constant() -> None:
    """On a pose wrist and a finger, only a change of the offset from the moving base costs."""
    layout = JointLayout(("pose_wxyz", "rad"))
    rng = torch.Generator().manual_seed(0)
    offset = 0.2 * torch.rand(2, 7, generator=rng)
    jump = torch.zeros(2, 7)
    jump[1, [0, 4, 6]] = torch.tensor([0.01, 0.02, 0.03])
    base = torch.tensor([[0., 0, 0, 1, 0, 0, 0, 0]]).repeat(2, 1)
    history = tensor_reward.JointTargetHistory(
        2, torch.ones(7), 1 / 30, layout, accelerations=("relative", "absolute")
    )
    for step in range(3):
        base = layout.integrate(base, 0.3 * torch.rand(2, 7, generator=rng))
        target = layout.integrate(base, offset + (step == 2) * jump)
        history.update(target, base)
    cost = history.squared_accelerations["relative"]
    torch.testing.assert_close(cost, (jump * 900) ** 2, atol=1e-1, rtol=1e-3)
    assert (history.squared_accelerations["absolute"].sum(dim=1) > 1e3).all()


def test_disabled_rewards_are_not_computed():
    weights = {**dict.fromkeys(reward.REWARD_WEIGHT_NAMES, 0.0), "constant_baseline": 0.15}
    result = tensor_reward.compute_tracking_reward(
        weights=weights, raw_action=torch.zeros(1, 2), failed=torch.tensor([False]),
        keypoint_residuals=None, object_linear_velocity_error=None,
        object_angular_velocity_error=None,
        reward_extensions=reward.RewardExtensions(
            object_joint_weight=0, object_orientation_weight=0,
        ),
    )
    assert result.total.item() == pytest.approx(0.15)
    computed = {name for name in result.__dataclass_fields__ if getattr(result, name) is not None}
    assert computed == {"constant_baseline", "early_termination", "robot_terms", "total"}
    assert result.robot_terms == {}


@pytest.mark.parametrize("action, expected", [(1., 1.), (-1., 1.), (2., np.exp(-1))])
def test_explicit_out_of_bounds_reward_preserves_boundary(object_tracking_inputs, action, expected):
    inputs = object_tracking_inputs
    inputs["weights"]["action_out_of_bounds"] = 0.05
    inputs["raw_action"][0, 0] = action
    result = tensor_reward.compute_tracking_reward(**inputs)
    assert result.action_out_of_bounds.item() == pytest.approx(expected)


def test_reward_weight_validation_is_explicit_and_allows_disabling(native_reward_weights):
    assert reward.reward_weights_from_mapping(dict.fromkeys(reward.REWARD_WEIGHT_NAMES, 0)) == (
        dict.fromkeys(reward.REWARD_WEIGHT_NAMES, 0.0)
    )
    for invalid in ({}, {**native_reward_weights, "action_rate": 1.0}):
        with pytest.raises(ValueError, match="reward weights: missing .*unknown"):
            reward.reward_weights_from_mapping(invalid)
    for invalid_value in (-1., float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            reward.reward_weights_from_mapping({
                **native_reward_weights, "constant_baseline": invalid_value,
            })


@pytest.mark.parametrize("disable_object_tracking_reward", [None, False, True])
def test_task_reward_logs_sum_to_step_reward(
    sampling_task, native_reward_weights, disable_object_tracking_reward,
):
    """Exercise runtime weighting and failure logs without a physics backend."""
    task = sampling_task
    batch = task.num_envs
    diagnostics = SegmentDiagnostics(20, 30., 3, task.device)
    task._guided_starts = SimpleNamespace(diagnostics=diagnostics)
    task._full_sequence_episodes[1] = True
    task._training_episodes[-1] = False
    if disable_object_tracking_reward is not None:
        task._recovery_steps = 2
        task._roll_in = True
        # At steps=1: two last assisted intervals (one failure), first unassisted, zero prefix.
        task._recovery_lengths[:] = torch.tensor([2, 2, 1, 0])
        task._roll_in_reached = torch.zeros(batch, dtype=torch.bool)
        task._cfg.reset_stabilization = {
            "disable_object_tracking_reward": disable_object_tracking_reward,
        }
    task._has_contact_sensors = False
    task._cfg.record_reference_steps = False
    task.step_counter = 1
    task._program = SimpleNamespace(
        frame_count=20, task_fps=30., max_episode_steps=20,
        reward_scales=native_reward_weights, reward_parameters=reward.RewardParameters(),
        reward_extensions=reward.RewardExtensions(), observation_contract={},
        object_point_counts=(2,), object_part_counts=(2,),
        root_drop_limit_m=0.05, table_contact_force_threshold_n=10.,
        object_orientation_threshold_deg=30., object_joint_threshold_deg=30.,
        object_deviation_enabled=True, object_orientation_enabled=True, object_joint_enabled=True,
        fingertip_deviation_threshold_m=None, wrist_deviation_threshold_m=None,
        wrist_orientation_threshold_deg=None,
    )
    root = torch.tensor([[0., 0., 1., 1., 0., 0., 0.]]).repeat(batch, 1)
    snapshot = dict(
        object_joint=torch.zeros(batch, 0), robot_q=torch.zeros(batch, 2),
        object_pos=root[:, :3], object_quat=root[:, 3:],
    )
    points = torch.zeros(batch, 2, 3)
    points[1, :, 0] = 0.06  # Position and orientation fail together in one environment.
    angles = torch.zeros(batch, 2)
    angles[1, 1] = np.deg2rad(31)
    task._snapshot = lambda indices: snapshot
    task._ignored_rotation_axis = None
    task._reference_state = lambda indices: dict(
        object_q=torch.zeros(batch, 0), object_root_pose=root,
    )
    task._point_residuals = lambda indices: points
    task._object_orientation_errors = lambda indices: angles
    task._object_velocity = lambda: (torch.zeros(batch, 3), torch.zeros(batch, 3))
    task._reference_object_twist = lambda indices: torch.zeros(batch, 6)
    task._observation_buffer = SimpleNamespace(
        update=lambda **kwargs: None, last_action=torch.zeros(batch, 2),
    )
    task._observation = lambda indices, **kwargs: dict(
        obs=torch.zeros(batch, 1), critic=torch.zeros(batch, 1),
    )
    task._table_normal_forces = lambda: torch.zeros(batch, 1)
    task._joint_target_history = tensor_reward.JointTargetHistory(batch, torch.ones(2), 1 / 30)
    task._tracking_names = ("bottom", "top")
    # The action term publishes its control log through a step log.
    task._control_log = StepLog()
    task._geometry_log = {}
    task._applied_joint_targets = task._video_capture = None
    state = task._state
    state.replace = lambda **values: SimpleNamespace(**{"info": state.info, **values})
    state.obs = {name: torch.zeros(batch, 1) for name in ("obs", "critic")}
    from leanretarget.physics_retarget.tracking.backend.numerics import NumericalStep

    updated = task._update_tracking_state(state, NumericalStep(batch, task.device), {})
    log = updated.info["log"]
    # Reward target is steps + 1 for this task; reset has not run.
    transitions = diagnostics.transition_counts.reshape(-1, 2, 20)
    assert transitions[0, 0, 2] == 2
    assert transitions[0, 1, 2] == 1
    assert transitions[1, 1, 2] == 1
    assert transitions[1].sum() == 1
    contributions = [
        value for name, value in log.items()
        if name.startswith("RewardStep/") and name != "RewardStep/total_mean"
    ]
    assert sum(contributions) == pytest.approx(log["RewardStep/total_mean"], abs=1e-7)
    assert log["RewardStep/constant_baseline_mean"] == pytest.approx(0.005)
    assert log["RewardStep/early_termination_mean"] == pytest.approx(-1 / batch)
    assert "RewardStep/action_out_of_bounds_mean" not in log
    assert "action_out_of_bounds" not in updated.info["tracking_reward"]
    raw = updated.info["tracking_reward"]
    extensions = task._program.reward_extensions
    object_weights = {
        **{name: native_reward_weights[name] for name in (
            "object_keypoint", "object_linear_velocity", "object_angular_velocity",
        )},
        "object_joint": extensions.object_joint_weight,
        "object_orientation": extensions.object_orientation_weight,
    }
    expected = (sum(weight * raw[name] for name, weight in object_weights.items())
                + 0.15 + raw["early_termination"])
    if disable_object_tracking_reward:
        active = torch.tensor([True, True, False, False])
        for name, weight in object_weights.items():
            assert raw[name][0] > 0  # Raw diagnostics survive the mask.
            expected -= torch.where(active, weight * raw[name], 0.)
            assert log[f"RewardStep/{name}_mean"] == pytest.approx(
                float(torch.where(active, 0., raw[name]).mean()) * weight / 30,
            )
            assert log[f"Diagnostics/RewardStep/{name}_raw_mean"] == pytest.approx(
                float(raw[name].mean()) * weight / 30,
            )
    torch.testing.assert_close(updated.reward, expected / 30)
    if disable_object_tracking_reward is None:
        points[0, 0, 0] = float("nan")
        task._observation = lambda indices, **kwargs: {
            "obs": torch.zeros(batch, 1),
            "critic": torch.tensor([[0.], [0.], [float("inf")], [0.]]),
        }
        numerics = NumericalStep(batch, task.device)
        recovered = task._update_tracking_state(state, numerics, {})
        assert numerics.bad.tolist() == [True, False, True, False]
        assert recovered.reward[[0, 2]].tolist() == [0., 0.]
        assert recovered.terminated[[0, 2]].all()
        assert not task._compute_truncated(recovered)[[0, 2]].any()
        for name, values in recovered.obs.items():
            assert torch.isfinite(values).all()
            torch.testing.assert_close(values[[0, 2]], state.obs[name][[0, 2]])
        torch.testing.assert_close(recovered.reward[[1, 3]], updated.reward[[1, 3]])
        assert all(np.isfinite(value) for value in recovered.info["log"].values())


@pytest.mark.parametrize("invalid_observation", [False, True])
def test_invalid_indexed_reset_stops_after_one_attempt(sampling_task, invalid_observation):
    task = sampling_task
    values = {"qpos": torch.ones(4, 4), "qvel": torch.zeros(4, 1)}
    observation = {"obs": torch.zeros(4, 2)} if invalid_observation else None
    if invalid_observation:
        observation["obs"][2, 0] = float("nan")
    else:
        values["qvel"][2, 0] = float("inf")
    task._reader = SimpleNamespace(read=lambda: values)
    task._quaternion_indices = torch.tensor([[0, 1, 2, 3]])
    task._reset_nonfinite_count = 0
    dumps = []
    task._dump_numerical_failure = lambda numerics, values, **kw: dumps.append(numerics.bad.clone())
    with pytest.raises(RuntimeError, match=r"indexed reset.*\[2\]"):
        type(task)._check_reset_numerics(task, torch.tensor([2]), observation)
    assert task._reset_nonfinite_count == 1
    assert len(dumps) == 1 and dumps[0].tolist() == [False, False, True, False]


@pytest.mark.parametrize(
    ("point_errors", "angle_errors_deg", "expected"),
    [
        ([0.0, 0.0], [0.0, 0.0], 1.0),
        ([0.0, 0.05], [0.0, 30.0], np.exp(-1.25)),
        ([-0.025, 0.025], [-15.0, 15.0], np.exp(-1.25)),
        ([0.05], [30.0], np.exp(-2.5)),
    ],
)
def test_object_tracking_rewards_shape_mean_scalar_errors(
    object_tracking_inputs, point_errors, angle_errors_deg, expected,
):
    """Equal mean errors score equally, without signed-error cancellation."""
    inputs = object_tracking_inputs
    points = torch.zeros((1, len(point_errors), 3), dtype=torch.float64)
    points[0, :, 0] = torch.tensor(point_errors, dtype=torch.float64)
    angles = torch.deg2rad(torch.tensor([angle_errors_deg], dtype=torch.float64))
    inputs.update(
        keypoint_residuals=points, object_joint_error_rad=angles,
        object_orientation_error_rad=angles.abs(),
    )
    result = tensor_reward.compute_tracking_reward(**inputs)
    for name in ("object_keypoint", "object_orientation", "object_joint"):
        assert getattr(result, name).item() == pytest.approx(expected)


@pytest.mark.parametrize(("joint_count", "enabled"), [(0, True), (2, True), (2, False)])
def test_joint_reward_perfect_tracking_includes_rigid_objects(
    object_tracking_inputs, joint_count, enabled,
):
    inputs = object_tracking_inputs
    inputs["object_joint_error_rad"] = torch.zeros((1, joint_count), dtype=torch.float64)
    result = tensor_reward.compute_tracking_reward(
        **inputs,
        reward_extensions=reward.reward_extensions_from_mapping(
            {"object_joint": {"enabled": enabled}}
        ),
    )
    assert (result.object_joint is not None) is enabled
    assert not enabled or result.object_joint.item() == 1.0
    assert torch.isfinite(result.total).all()
    masks = termination.termination_masks(
        episode_steps=torch.zeros(1, dtype=torch.int64), max_episode_steps=10,
        demo_end=torch.zeros(1, dtype=torch.bool),
        keypoint_residuals=inputs["keypoint_residuals"],
        object_orientation_error_rad=inputs["object_orientation_error_rad"],
        object_joint_error_rad=inputs["object_joint_error_rad"],
    )
    assert not masks["object_joint"].any()


def test_missing_joint_errors_are_not_a_rigid_object(object_tracking_inputs):
    object_tracking_inputs["object_joint_error_rad"] = None
    with pytest.raises(ValueError, match="requires hinge angle errors"):
        tensor_reward.compute_tracking_reward(**object_tracking_inputs)


@pytest.mark.parametrize(
    ("distance", "part_angle", "joint_angle", "expected_masks"),
    [
        (0.05, 30.0, -30.0, (False, False, False)),
        (0.050001, 0.0, 0.0, (True, False, False)),
        (0.0, 30.001, 0.0, (False, True, False)),
        (0.0, 0.0, -30.001, (False, False, True)),
        (0.050001, 30.001, -30.001, (True, True, True)),
    ],
)
def test_object_tracking_termination_checks_each_angle_and_penalizes_once(
    object_tracking_inputs, distance, part_angle, joint_angle, expected_masks,
):
    inputs = object_tracking_inputs
    inputs["keypoint_residuals"][0, 0, 0] = 2 * distance  # Mean over two points.
    inputs["object_orientation_error_rad"][0, 1] = np.deg2rad(part_angle)
    inputs["object_joint_error_rad"][0, 1] = np.deg2rad(joint_angle)
    masks = termination.termination_masks(
        episode_steps=torch.zeros(1, dtype=torch.int64), max_episode_steps=10,
        demo_end=torch.zeros(1, dtype=torch.bool),
        keypoint_residuals=inputs["keypoint_residuals"],
        object_orientation_error_rad=inputs["object_orientation_error_rad"],
        object_joint_error_rad=inputs["object_joint_error_rad"],
    )
    names = ("object_deviation", "object_orientation", "object_joint")
    assert tuple(masks[name].item() for name in names) == expected_masks
    inputs["failed"] = (
        masks["object_deviation"] | masks["object_orientation"] | masks["object_joint"]
    )
    result = tensor_reward.compute_tracking_reward(**inputs)
    step_penalty = tensor_reward.scale_reward_by_control_dt(result.early_termination, 1 / 30)
    assert step_penalty.item() == (-1.0 if any(expected_masks) else 0.0)


def test_termination_masks_have_independent_strict_boundaries() -> None:
    """Keep timeout, demo-end, position, part-angle, and force causes separate."""
    masks = termination.termination_masks(
        episode_steps=torch.as_tensor([269, 270, 270]),
        max_episode_steps=270,
        keypoint_residuals=torch.as_tensor(
            [
                [[0.3, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.150001, 0.0, 0.0], [0.150001, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ]
        ),
        demo_end=torch.as_tensor([False, True, False]),
        object_deviation_threshold=0.15,
        object_orientation_threshold_deg=45.0,
        object_orientation_error_rad=np.deg2rad([[45.0, 0.0], [0.0, 45.001], [0.0, 0.0]]),
        object_joint_error_rad=torch.zeros((3, 1)),
        table_normal_forces=torch.as_tensor([[10.0], [0.0], [-10.001]]),
    )
    np.testing.assert_array_equal(masks["time_out"], [False, True, True])
    np.testing.assert_array_equal(masks["demo_end"], [False, True, False])
    np.testing.assert_array_equal(masks["object_deviation"], [False, True, False])
    np.testing.assert_array_equal(masks["table_contact"], [False, False, True])
    np.testing.assert_array_equal(masks["object_orientation"], [False, True, False])


def test_named_action_scales_follow_actuator_order() -> None:
    """Resolve explicit scales by name even when actuator order changes."""
    options = ActionScaleOptions(
        joint_scales={
            "right_trans_x": 0.06,
            "right_rot_y": 0.21,
            "left_finger1_joint1": 0.18,
        }
    )
    names = ("left_finger1_joint1", "right_trans_x", "right_rot_y")
    scales, contract = build_action_scale_contract(names, ("rad", "m", "rad"), (), options)

    np.testing.assert_allclose(scales, [0.18, 0.06, 0.21])
    assert contract["joint_order"] == list(names)
    assert contract["action_names"] == list(names)
    assert contract["joint_scales"] == options.joint_scales


def test_residual_targets_use_per_joint_scales_and_actuator_limits() -> None:
    """Apply named residual scales directly without a dt-dependent multiplier."""
    targets = control.residual_position_targets(
        np.asarray([[2.0, -2.0, 0.5]]),
        np.asarray([[0.0, 0.0, 0.0]]),
        np.asarray([[-0.02, 0.02], [-0.2, 0.2], [-1.0, 1.0]]),
        np.asarray([0.1, 0.3, 0.4]),
    )
    np.testing.assert_allclose(targets, [[0.02, -0.2, 0.2]])


SHARED_TERMS = ["object_state_history", "robot_joint_pos_history", "reference_robot_joint_pos",
                "reference_object_state", "current_action_base", "action_history", "phase"]


@pytest.mark.parametrize("terms,match", [
    ([*SHARED_TERMS[:5], "phase", "action_history"], "order"),
    ([*SHARED_TERMS, "wrist_pose"], "unknown"),
    ([*SHARED_TERMS, "action_history"], "repeat"),
    ([*SHARED_TERMS[1:4], *SHARED_TERMS[5:]], "required"),
])
def test_shared_term_selection_rejects_invalid_lists(terms, match):
    with pytest.raises(ValueError, match=match):
        observation.validate_shared_terms(terms)


@pytest.mark.parametrize("selection,match", [
    ({"actor_terms": ["action_base_history"]}, "actor_terms"),
    ({"actor_action_history": "scaled_target"}, "actor_action_history"),
    ({"critic_privileged_terms": ["object_state_history"]}, "outside shared_terms"),
])
def test_group_selection_rejects_invalid_terms(selection, match):
    with pytest.raises(ValueError, match=match):
        observation.observation_layout(arm_count=1, hand_joint_count=1, **selection)


@pytest.mark.parametrize("objects,joints", [(1, 1), (2, 0)])
def test_selected_terms_set_group_widths_and_keep_earlier_offsets(objects, joints):
    sizes = dict(arm_count=12, hand_joint_count=44, fingertip_count=10, wrist_count=2,
                 object_count=objects, object_joint_count=joints, action_history_length=2,
                 actor_action_history="raw_action_history",
                 critic_action_history="relative_target_history")
    base = observation.observation_layout(**sizes)
    assert [t["name"] for t in base["obs"]["terms"]][5] == "raw_action_history"
    assert [t["name"] for t in base["critic"]["terms"]][5] == "relative_target_history"
    privileged = ["object_tracking_error", "object_velocity_error", "table_contact_force"]
    full = observation.observation_layout(**sizes, critic_privileged_terms=privileged)
    assert full["obs"] == base["obs"]
    assert full["critic"]["terms"][:7] == base["critic"]["terms"]
    assert [t["shape"][0] for t in full["critic"]["terms"][7:]] == [
        7 * objects + joints, 6 * objects + joints, 10,
    ]
    servo = observation.observation_layout(**sizes, actor_terms=["servo_error"])
    assert servo["critic"] == base["critic"]
    assert servo["obs"]["terms"][:-1] == base["obs"]["terms"]
    assert servo["obs"]["width"] == base["obs"]["width"] + 56
    history = observation.observation_layout(
        **sizes, shared_terms=[*SHARED_TERMS, "action_base_history"],
    )
    for group in ("obs", "critic"):
        assert history[group]["terms"][:-1] == base[group]["terms"]
        assert history[group]["terms"][-1] == {"name": "action_base_history", "shape": [112]}
    free = observation.observation_layout(
        **sizes, shared_terms=SHARED_TERMS[1:], critic_privileged_terms=["object_state_history"],
    )
    assert free["obs"]["terms"] == base["obs"]["terms"][1:]
    assert free["critic"]["terms"] == [*base["critic"]["terms"][1:], base["critic"]["terms"][0]]
    assert observation.observation_layout(
        **sizes, recovery_observation="is_reset_recovery",
    )["critic"]["terms"][-1] == {"name": "is_reset_recovery", "shape": [1]}


@pytest.mark.parametrize("object_joints", [0, 2])
@pytest.mark.parametrize("noise", [False, True])
def test_joint_observation_history_noise_and_partial_reset(object_joints, noise):
    buffer = tensor_observation.NativeObservationBuffer(
        num_envs=2, wrist_indices=[0], hand_indices=[1],
        noise_enabled=noise, object_pos_scale=0.1, object_joint_scale=0.1,
        object_orientation_scale=0.1, robot_joint_scales=torch.full((2,), 0.1),
        lag_enabled=False, lag_range=(0.0, 2.0),
        rng=torch.Generator().manual_seed(3),
        object_joint_count=object_joints, object_history_length=3,
        robot_history_length=1, action_history_length=2,
    )
    initial = {
        "object_pos": torch.zeros(2, 3),
        "object_quat": torch.tensor([1., 0, 0, 0]).repeat(2, 1),
        "object_joint": torch.zeros(2, object_joints),
        "robot_q": torch.zeros(2, 2),
    }
    buffer.reset(torch.arange(2), **initial)
    first_actor = buffer.actor_object_history[:, -1].clone()
    current = {**initial, "object_pos": torch.full((2, 3), 2.),
               "robot_q": torch.full((2, 2), 3.)}
    buffer.record_action(torch.full((2, 2), 7.))
    buffer.update(**current)
    # A past sensor sample is retained, rather than being re-noised on access.
    torch.testing.assert_close(buffer.actor_object_history[:, 0], first_actor)
    torch.testing.assert_close(buffer.actor_object_history[:, 1], first_actor)
    torch.testing.assert_close(buffer.critic_object_history[:, -1, :3], current["object_pos"])
    torch.testing.assert_close(buffer.critic_robot_history[:, 0], current["robot_q"])
    torch.testing.assert_close(buffer.action_history[:, 0], torch.zeros(2, 2))
    torch.testing.assert_close(buffer.action_history[:, 1], torch.full((2, 2), 7.))
    if noise:
        assert not torch.equal(buffer.actor_robot_history, buffer.critic_robot_history)
        assert not torch.equal(buffer.actor_object_history, buffer.critic_object_history)
    else:
        torch.testing.assert_close(buffer.actor_robot_history, buffer.critic_robot_history)
        torch.testing.assert_close(buffer.actor_object_history, buffer.critic_object_history)
    retained = buffer.actor_object_history[1].clone()
    buffer.reset(torch.tensor([0]), **initial)
    torch.testing.assert_close(buffer.actor_object_history[1], retained)
    assert torch.count_nonzero(buffer.action_history[0]) == 0
    torch.testing.assert_close(buffer.action_history[1, -1], torch.full((2,), 7.))
    torch.testing.assert_close(
        buffer.actor_object_history[0, 0], buffer.actor_object_history[0, -1]
    )


def test_joint_builder_separates_future_reference_from_current_base():
    indices = tensor_observation.future_reference_indices(torch.tensor([1, 4]), 5, 2)
    torch.testing.assert_close(indices, torch.tensor([[2, 3], [4, 4]]))
    pose = torch.zeros(5, 7)
    pose[:, 0] = torch.arange(5)
    pose[:, 3] = 1
    reference = {
        "robot_q": torch.arange(10).reshape(5, 2).float(), "object_root_pose": pose,
        "object_q": torch.arange(5).float()[:, None],
    }
    contract = {"reference_future_length": 2, "layout": observation.observation_layout(
        arm_count=1, hand_joint_count=1, object_history_length=2, reference_future_length=2,
    )}
    buffer = SimpleNamespace(
        actor_object_history=torch.zeros(2, 2, 10), actor_robot_history=torch.full((2, 2, 2), .06),
        action_history=torch.full((2, 1, 2), 30.), command_count=torch.ones(2, dtype=torch.long),
    )
    actor = tensor_observation.build_joint_group_observation(
        "obs", contract, buffer, reference, torch.tensor([1, 4]), torch.full((2, 2), 20.),
        torch.ones(2), 5,
    )
    torch.testing.assert_close(actor[:, 20:24], torch.full((2, 4), 0.06))
    torch.testing.assert_close(actor[:, 24:28], reference["robot_q"][indices].flatten(1))
    torch.testing.assert_close(actor[:, 28], torch.tensor([2., 4.]))
    torch.testing.assert_close(actor[:, 38], torch.tensor([3., 4.]))
    torch.testing.assert_close(actor[:, -5:-3], torch.full((2, 2), 20.))
    torch.testing.assert_close(actor[:, -3:-1], torch.full((2, 2), 30.))
    torch.testing.assert_close(actor[:, -1], torch.tensor([1/5, 4/5]))


def test_task_observes_executed_targets_and_explicit_critic_terms(sampling_task):
    task = sampling_task
    contract = {
        "reference_future_length": 2,
        "critic_privileged_terms": [],
        "layout": observation.observation_layout(
            arm_count=1, hand_joint_count=1, fingertip_count=1, reference_future_length=2,
        ),
    }
    task._program = SimpleNamespace(
        frame_count=5, observation_contract=contract, fingertip_bodies=("tip",),
    )
    task._target_limited = True
    task._hand_indices = task._hand_dofs = torch.tensor([1])
    task._reference = SimpleNamespace(
        robot_q=torch.arange(10).float().reshape(5, 2),
        object_root_pose=torch.tensor([0., 0, 0, 1, 0, 0, 0]).repeat(5, 1),
        object_q=torch.arange(5).float()[:, None],
        action_scales=torch.tensor([0.2, 0.3]),
    )
    task._action_base = lambda indices, **kw: (torch.full((4, 2), 0.9), None)
    task._randomization.interval_wrench = lambda *args: None
    task.step_counter = 0
    task._ctrl_range = torch.tensor([[-1., 1.], [-1., 1.]])
    task._previous_joint_target = torch.zeros(4, 2)
    task._previous_action_base = torch.zeros(4, 2)
    task._previous_clipped_residual = torch.zeros(4, 2)
    task._joint_target_history = None
    task._action_lag = None
    task._observation_buffer = buffer = tensor_observation.NativeObservationBuffer(
        num_envs=4, wrist_indices=[0], hand_indices=[1], noise_enabled=False,
        object_pos_scale=0., object_joint_scale=0., object_orientation_scale=0.,
        robot_joint_scales=torch.zeros(2), lag_enabled=False, lag_range=(0., 2.),
        rng=torch.Generator().manual_seed(5),
    )
    snapshot = {
        "object_pos": torch.zeros(4, 3),
        "object_quat": torch.tensor([1., 0, 0, 0]).repeat(4, 1),
        "object_joint": torch.zeros(4, 1), "robot_q": torch.full((4, 2), 0.06),
    }
    buffer.reset(torch.arange(4), **snapshot)
    task._reference_start_indices[:] = 0
    task._state.info["steps"][:] = 0
    actions = torch.tensor([2., -2.]).repeat(4, 1)
    targets = task.apply_action(actions, task._state)
    expected = torch.tensor([1., 0.6]).repeat(4, 1)
    torch.testing.assert_close(targets, expected)
    buffer.update(**snapshot)
    result = task._observation(
        torch.ones(4, dtype=torch.long), snapshot=snapshot, episode_steps=task._state.info["steps"],
    )
    torch.testing.assert_close(result["obs"], result["critic"])
    torch.testing.assert_close(result["obs"][:, 24:28], torch.tensor([4., 5, 6, 7]).repeat(4, 1))
    torch.testing.assert_close(result["obs"][:, -5:-3], torch.full((4, 2), 0.9))
    torch.testing.assert_close(result["obs"][:, -3:-1], expected)
    torch.testing.assert_close(result["obs"][:, -1], torch.full((4,), 1 / 5))
    assert result["obs"].shape[1] == task.obs_groups_spec["obs"]
    assert task.obs_groups_spec["critic"] == task.obs_groups_spec["obs"]

    extras = ["hand_joint_vel", "joint_target_history", "fingertips_pos"]
    contract["critic_privileged_terms"] = extras
    contract["layout"] = observation.observation_layout(
        arm_count=1, hand_joint_count=1, fingertip_count=1, reference_future_length=2,
        critic_privileged_terms=extras,
    )
    task._reader = SimpleNamespace(
        values={"robot_dq": torch.tensor([8., 9.]).repeat(4, 1)},
        body_pose=lambda _: (torch.full((4, 1, 3), 7.), None),
    )
    task._joint_target_history = history = tensor_reward.JointTargetHistory(
        4, torch.tensor([2., 4.]), 1 / 30,
    )
    history.update(torch.tensor([2., 4.]).repeat(4, 1))
    history.update(torch.tensor([4., 8.]).repeat(4, 1))
    privileged = task._observation(
        torch.ones(4, dtype=torch.long), snapshot=snapshot, episode_steps=task._state.info["steps"],
    )
    torch.testing.assert_close(privileged["obs"], result["obs"])
    torch.testing.assert_close(
        privileged["critic"][:, -9:], torch.tensor([9., 2, 2, 1, 1, 1, 7, 7, 7]).repeat(4, 1),
    )
    assert privileged["critic"].shape[1] == task.obs_groups_spec["critic"]


def test_critic_privileged_terms_follow_reward_errors(sampling_task):
    from leanretarget.physics_retarget.tracking.terms.tensor_math import quaternion_from_rotvec

    task = sampling_task
    terms = ["object_tracking_error", "object_velocity_error", "table_contact_force"]
    task._program = SimpleNamespace(
        observation_contract={"critic_privileged_terms": terms},
        object_point_counts=(2,), table_contact_force_threshold_n=10.,
    )
    task._reader = SimpleNamespace(values={"object_dq": torch.tensor([[0.4]]).repeat(4, 1)})
    reference = torch.tensor([0., 0., 1., 1., 0., 0., 0.]).repeat(4, 1)
    angle = 0.3
    snapshot = {
        "object_pos": reference[:, :3] + torch.tensor([0.01, -0.02, 0.03]),
        "object_quat": quaternion_from_rotvec(torch.tensor([[0., 0., angle]])).repeat(4, 1),
        "object_joint": torch.full((4, 1), 0.25),
    }
    points = torch.zeros(4, 2, 3)
    points[:, 0, 0], points[:, 1, 1] = 0.03, 0.05
    facts = {
        "reference": {"object_root_pose": reference, "object_dq": torch.full((4, 1), 0.1)},
        "point_residuals": points, "joint_error": torch.full((4, 1), 0.05),
        "linear_velocity_error": torch.tensor([[1., 2, 3]]).repeat(4, 1),
        "angular_velocity_error": torch.tensor([[4., 5, 6]]).repeat(4, 1),
        "table_forces": torch.tensor([[0., -5., 10., 40.]]).repeat(4, 1),
    }
    values = task._critic_privileged_terms(torch.zeros(4, dtype=torch.long), snapshot, None, facts)
    tracking = values["object_tracking_error"]
    torch.testing.assert_close(tracking[:, :3], torch.tensor([[0.01, -0.02, 0.03]]).repeat(4, 1))
    # quaternion_rotation_error(current, reference) turns the current pose onto the reference.
    torch.testing.assert_close(tracking[:, 3:6], torch.tensor([[0., 0., -angle]]).repeat(4, 1))
    torch.testing.assert_close(tracking[:, 6], torch.full((4,), 0.04))  # Reward's object mean.
    torch.testing.assert_close(tracking[:, 7:], facts["joint_error"])
    torch.testing.assert_close(
        values["object_velocity_error"], torch.tensor([[1., 2, 3, 4, 5, 6, 0.3]]).repeat(4, 1),
    )
    torch.testing.assert_close(
        values["table_contact_force"], torch.tensor([[0., 0.005, 0.01, 0.01]]).repeat(4, 1),
    )


def test_native_noise_switch_and_quaternion_lag_interpolation() -> None:
    """Apply bounded source noise and interpolate orientation before rot6d conversion."""
    values = torch.zeros((3, 52))
    scales = torch.linspace(0.001, 0.052, 52)
    rng = torch.Generator().manual_seed(7)
    disabled = tensor_observation.uniform_observation_noise(values, scales, rng, enabled=False)
    noisy = tensor_observation.uniform_observation_noise(values, scales, rng, enabled=True)
    np.testing.assert_array_equal(disabled, values)
    assert bool(torch.all(noisy.abs() <= scales + 1.0e-12))

    quaternions = torch.as_tensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]])
    halfway = tensor_observation.lagged_history(
        quaternions, torch.as_tensor([0.5]), quaternion=True
    )
    np.testing.assert_allclose(halfway, [[np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]])


def test_native_lag_groups_and_partial_reset_keep_episode_state_isolated() -> None:
    """Share one lag per wrist/hand group and clear only reset environments."""
    wrist = np.arange(12)
    hand = np.arange(12, 52)
    buffer = tensor_observation.NativeObservationBuffer(
        num_envs=2,
        wrist_indices=wrist,
        hand_indices=hand,
        noise_enabled=False,
        object_pos_scale=0.0,
        object_joint_scale=0.0,
        object_orientation_scale=0.0,
        robot_joint_scales=torch.zeros(52),
        lag_enabled=True,
        lag_range=(0.0, 2.0),
        rng=torch.Generator().manual_seed(3),
    )
    initial = {
        "object_pos": torch.zeros((2, 3)),
        "object_quat": torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(2, 1),
        "object_joint": torch.zeros((2, 1)),
        "robot_q": torch.zeros((2, 52)),
    }
    buffer.reset(torch.as_tensor([0, 1]), **initial)
    buffer.wrist_lag[:] = 0.25
    buffer.hand_lag[:] = 1.5
    current = {**initial, "robot_q": torch.full((2, 52), 8.0)}
    buffer.update(**current)
    np.testing.assert_allclose(buffer.actor_robot_history[:, 1, wrist], 6.0)
    np.testing.assert_allclose(buffer.actor_robot_history[:, 1, hand], 0.0)

    buffer.last_action[:] = 1.0
    retained_lag = buffer.hand_lag[1]
    buffer.reset(torch.as_tensor([0]), **{**initial, "robot_q": torch.full((2, 52), 3.0)})
    np.testing.assert_array_equal(buffer.last_action[0], 0.0)
    np.testing.assert_array_equal(buffer.last_action[1], 1.0)
    assert buffer.hand_lag[1] == retained_lag
    np.testing.assert_array_equal(buffer.actor_robot_history[0, 0], 3.0)


def test_observation_bias_is_per_episode_and_actor_only() -> None:
    """Constant offsets under step noise; reset resamples them and the critic stays clean."""
    buffer = tensor_observation.NativeObservationBuffer(
        num_envs=2, wrist_indices=[0], hand_indices=[1], noise_enabled=False,
        object_pos_scale=0., object_joint_scale=0., object_orientation_scale=0.,
        robot_joint_scales=torch.zeros(2), lag_enabled=False, lag_range=(0., 2.),
        rng=torch.Generator().manual_seed(5),
        bias_enabled=True, object_position_bias=0.005, object_orientation_bias=0.05,
        object_joint_bias=0.02, robot_joint_bias_scales=torch.tensor([0.0, 0.01]),
    )
    snapshot = {
        "object_pos": torch.zeros(2, 3),
        "object_quat": torch.tensor([1., 0, 0, 0]).repeat(2, 1),
        "object_joint": torch.zeros(2, 1), "robot_q": torch.full((2, 2), 0.3),
    }
    buffer.reset(torch.arange(2), **snapshot)
    bias = buffer.robot_q_bias.clone()
    assert torch.all(bias[:, 0] == 0) and torch.all(bias[:, 1].abs() <= 0.01)
    assert torch.all(bias[:, 1] != 0)
    position = buffer.object_pos_bias.clone()
    assert torch.all(position.abs() <= 0.005) and position.abs().sum() > 0
    angle = 2 * torch.acos(buffer.object_quat_bias[:, 0].clamp(-1, 1))
    assert torch.all(angle <= 0.05 + 1e-6) and torch.all(angle > 0)
    for _ in range(3):
        buffer.update(**snapshot)
        torch.testing.assert_close(buffer.actor_robot_history[:, -1], 0.3 + bias)
        torch.testing.assert_close(buffer.critic_robot_history[:, -1], snapshot["robot_q"])
        torch.testing.assert_close(buffer.actor_object()[0], position)
    critic = buffer.critic_object_history[:, -1]
    torch.testing.assert_close(critic[:, :3], torch.zeros(2, 3))
    buffer.reset(torch.tensor([0]), **snapshot)
    assert not torch.equal(buffer.robot_q_bias[0], bias[0])
    torch.testing.assert_close(buffer.robot_q_bias[1], bias[1])


def test_encoder_bias_shifts_executed_targets_opposite_to_observation(sampling_task):
    """The policy reads q + b and commands c; the servo receives c - b."""
    task = sampling_task
    task._program = SimpleNamespace(
        frame_count=5, observation_contract={"reference_future_length": 1},
        fingertip_bodies=("tip",),
    )
    task._target_limited = True
    task._reference = SimpleNamespace(action_scales=torch.tensor([0.2, 0.3]))
    task._action_base = lambda indices, **kw: (torch.full((4, 2), 0.5), None)
    task._randomization.interval_wrench = lambda *args: None
    task.step_counter = 0
    task._ctrl_range = torch.tensor([[-1., 1.], [-1., 1.]])
    task._previous_joint_target = torch.zeros(4, 2)
    task._previous_action_base = torch.zeros(4, 2)
    task._previous_clipped_residual = torch.zeros(4, 2)
    task._joint_target_history = None
    task._action_lag = None
    task._observation_buffer = buffer = tensor_observation.NativeObservationBuffer(
        num_envs=4, wrist_indices=[0], hand_indices=[1], noise_enabled=False,
        object_pos_scale=0., object_joint_scale=0., object_orientation_scale=0.,
        robot_joint_scales=torch.zeros(2), lag_enabled=False, lag_range=(0., 2.),
        rng=torch.Generator().manual_seed(5),
        bias_enabled=True, robot_joint_bias_scales=torch.tensor([0.0, 0.01]),
    )
    buffer.reset(
        torch.arange(4), object_pos=torch.zeros(4, 3),
        object_quat=torch.tensor([1., 0, 0, 0]).repeat(4, 1), object_joint=torch.zeros(4, 1),
        robot_q=torch.zeros(4, 2),
    )
    task._state.info["steps"][:] = 0
    commanded = torch.tensor([0.5 + 0.2, 0.5 - 0.3]).repeat(4, 1)

    applied = task.apply_action(torch.tensor([1., -1.]).repeat(4, 1), task._state)

    torch.testing.assert_close(applied, commanded - buffer.robot_q_bias)
    torch.testing.assert_close(buffer.action_history[:, -1], commanded)


@pytest.fixture
def supermimic_task(sampling_task):
    from leanretarget.physics_retarget.tracking.terms.supermimic_sampling import (
        SuperMimicReturnSampler,
    )

    task = sampling_task
    # 20 frames at 2 Hz with 1 s bins: 11 bins, visited bin = frame * 11 // 20.
    task._return_sampler = SuperMimicReturnSampler(
        frame_count=20, task_fps=2.0, num_envs=4, max_step_reward=1.0,
        options={
            "bin_duration_s": 1.0, "gamma": 0.99, "update_horizon_steps": 2, "memory": 256,
            "steepness": 25.0, "uniform_ratio": 0.5, "keep_ratio": 0.1,
        },
        generator=torch.Generator().manual_seed(4),
    )
    task._state.info["log"] = {}
    task._state.reward = torch.zeros(4)
    return task


def test_supermimic_sampling_attributes_real_transitions_before_autoreset(
    supermimic_task, monkeypatch,
):
    """Pre-action frames, ownership and terminal facts survive the step's autoresets."""
    task = supermimic_task
    sampler = task._return_sampler
    state = task._state
    masks = state.info["tracking_reward"]["termination"]
    # Env 1 is a validation row; env 2 is a full-sequence row (owned).
    task._training_episodes[:] = torch.tensor([True, False, True, True])
    task._full_sequence_episodes[:] = torch.tensor([False, False, True, False])
    steps = iter([
        # frames, reward, failed, demo_end, truncated, numerically bad
        ([2, 4, 17, 8], [.1, 5., .2, 7.], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0],
         [0, 0, 0, 1]),
        # Env 0 fails on the window boundary, env 2 reaches the reference end
        # and env 3 hits the local collector cutoff.
        ([3, 5, 18, 9], [.3, 5., .4, .5], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
         [0, 0, 0, 0]),
    ])
    seen = []

    def native_step(self, actions):
        frames, reward, failed, demo_end, truncated, bad = next(steps)
        self._capture_return_frames(torch.tensor(frames), state.info["steps"])
        state.reward[:] = torch.tensor(reward)
        self._tracking_failed[:] = torch.tensor(failed, dtype=torch.bool)
        masks["demo_end"][:] = torch.tensor(demo_end, dtype=torch.bool)
        self._capture_return_facts(state, torch.tensor(bad, dtype=torch.bool))
        state.truncated[:] = torch.tensor(truncated, dtype=torch.bool)
        # Autoresets draw from the distribution of the previous update ...
        seen.append(sampler.probabilities.clone())
        # ... and replace ownership and failure flags of the reset rows.
        if len(seen) == 2:
            self._training_episodes[:] = torch.tensor([True, True, False, False])
            self._tracking_failed[:] = False
        return state

    monkeypatch.setattr(type(task).__mro__[1], "step", native_step)
    task.step(None)
    assert sampler.update_count == 0
    task.step(None)
    uniform = torch.full((11,), 1 / 11)
    assert torch.equal(seen[0], uniform) and torch.equal(seen[1], uniform)
    assert sampler.update_count == 1 and not torch.allclose(sampler.probabilities, uniform)

    clip = .4 + .99 * 100.0  # clean reference end bootstraps from the mean value
    expected = {
        1: ((.1 + .99 * .3) + .3) / 2,  # env 0 frames 2-3, one fragment, failure -> zero
        9: ((.2 + .99 * clip) + clip) / 2,  # env 2 frames 17-18, same bin
        4: .5 + .99 * 100.0,  # env 3 cutoff bootstraps from frame 10's bin
    }
    np.testing.assert_array_equal(
        sampler.count.numpy(), [1.0 if b in expected else 0.0 for b in range(11)],
    )
    for b, value in expected.items():
        assert float(sampler.value[b]) == pytest.approx(value, abs=1e-4)
    log = task.pop_episode_log()
    assert log["Sampling/supermimic_sampling_update_count"] == 1
    assert log["Sampling/supermimic_sampling_visited_bin_fraction"] == pytest.approx(3 / 11)
    snapshot = task.supermimic_sampling_snapshot()
    assert np.array_equal(snapshot["supermimic_sampling_probabilities"],
                          sampler.probabilities.numpy())


def test_supermimic_sampling_skips_assisted_steps_and_splits_manual_resets(supermimic_task):
    task = supermimic_task
    sampler = task._return_sampler
    task._recovery_steps = 2
    task._recovery_lengths = torch.tensor([0, 2, 0, 0])
    task._capture_return_frames(torch.tensor([2, 2, 2, 2]), torch.tensor([3, 1, 3, 3]))
    task._capture_return_facts(task._state, torch.zeros(4, dtype=torch.bool))
    task._state.truncated[:] = False
    task._record_return_transition(task._state)
    np.testing.assert_array_equal(sampler._valid[:, 0], [True, False, True, True])

    class StopResetError(Exception):
        pass

    def stop(ids):
        raise StopResetError

    task._build_reset_plan = stop
    task._autoreset_reset_active = False
    with pytest.raises(StopResetError):
        task.reset(torch.tensor([2]))
    np.testing.assert_array_equal(sampler._cut[:, 0], [False, False, True, False])


def test_supermimic_sampling_draws_recipe_starts_from_the_cached_distribution(supermimic_task):
    task = supermimic_task
    sampler = task._return_sampler
    sampler.probabilities = torch.zeros(11)
    sampler.probabilities[10] = 1.0
    starts = task._sample_recipe_starts(torch.arange(4))
    assert isinstance(starts, np.ndarray)
    # Last bin: [floor(10 * 19 / 11), 19), so every start keeps an outgoing step.
    assert set(starts.tolist()) <= {17, 18}


def test_hand_termination_follows_reference_errors() -> None:
    """Hand checks are off without a threshold, strict per fingertip and per wrist with one."""
    tips = torch.zeros((3, 2, 3))
    tips[1, 1, 0] = 0.050001
    wrist = torch.as_tensor([[[0.1, 0.0, 0.0]], [[0.0, 0.0, 0.0]], [[0.0, 0.100001, 0.0]]])
    angle = torch.as_tensor(np.deg2rad([[45.001], [45.0], [0.0]]))
    inputs = dict(
        episode_steps=torch.zeros(3, dtype=torch.long), max_episode_steps=270,
        keypoint_residuals=torch.zeros((3, 1, 3)), demo_end=torch.zeros(3, dtype=torch.bool),
        object_orientation_error_rad=torch.zeros((3, 1)),
        object_joint_error_rad=torch.zeros((3, 1)), fingertip_position_error=tips,
        wrist_position_error=wrist, wrist_orientation_error_rad=angle,
    )
    off = termination.termination_masks(**inputs)
    for name in ("fingertip_deviation", "wrist_deviation", "wrist_orientation"):
        assert not off[name].any()
    masks = termination.termination_masks(
        **inputs, fingertip_deviation_threshold_m=0.05, wrist_deviation_threshold_m=0.10,
        wrist_orientation_threshold_deg=45.0,
    )
    np.testing.assert_array_equal(masks["fingertip_deviation"], [False, True, False])
    np.testing.assert_array_equal(masks["wrist_deviation"], [False, False, True])
    np.testing.assert_array_equal(masks["wrist_orientation"], [True, False, False])


def test_hand_tracking_terms_add_up(object_tracking_inputs) -> None:
    """Position kernels, velocity and both acceleration costs are independent, weighted terms."""
    weights = (1.0, 2.0, 4.0)
    def block(fields, scales):
        return {
            name: {"weight": weight, field: scale}
            for (name, field), weight, scale in zip(fields.items(), weights, scales, strict=True)
        }
    position = block(
        {
            "wrist_position": "scale_m", "wrist_orientation": "scale_deg",
            "finger_joint": "scale_rad",
        },
        (0.02, 10.0, 0.4),
    )
    velocity = block(
        {
            "wrist_linear": "scale_m_s", "wrist_angular": "scale_rad_s",
            "finger_joint": "scale_rad_s",
        },
        (0.02, 0.2, 0.4),
    )
    mapping = {
        "hand_tracking": {
            "position": {"exp": position, "quadratic": position}, "velocity": velocity,
        },
        "joint_target_acceleration": {"relative": 0.1, "absolute": 0.2},
    }
    extensions = reward.reward_extensions_from_mapping(mapping)
    # Two wrists and two fingers; the second of each has no error. Scaled errors of the first:
    # 0.5 (a 3-4-5 vector), 2 and 0.5.
    vector = torch.tensor([[[0.006, 0.008, 0.0], [0.0] * 3]], dtype=torch.float64)
    fingers = torch.tensor([[0.2, 0.0]], dtype=torch.float64)
    angle = torch.tensor([[np.deg2rad(20.0), 0.0]])
    baseline = tensor_reward.compute_tracking_reward(**object_tracking_inputs)
    inputs = dict(
        wrist_position_error=vector, wrist_orientation_error=angle, finger_joint_error=fingers,
        wrist_linear_velocity_error=vector,
        wrist_angular_velocity_error=torch.tensor([[[0.0, 0.0, 0.4], [0.0] * 3]]),
        finger_velocity_error=fingers,
        joint_target_acceleration_relative=torch.tensor([3.0]),
        joint_target_acceleration_absolute=torch.tensor([5.0]),
    )
    result = tensor_reward.compute_tracking_reward(
        **object_tracking_inputs, **inputs, reward_extensions=extensions,
    )
    def pair(value):
        return (value + 1.0) / 2.0
    expected = {
        "hand_position_exp_wrist_position": pair(np.exp(-0.25)),
        "hand_position_exp_wrist_orientation": pair(np.exp(-4.0)),
        "hand_position_exp_finger_joint": pair(np.exp(-0.25)),
        "hand_position_quadratic_wrist_position": pair(0.75),
        "hand_position_quadratic_wrist_orientation": pair(0.0),
        "hand_position_quadratic_finger_joint": pair(0.75),
        "hand_velocity_wrist_linear": pair(np.exp(-0.25)),
        "hand_velocity_wrist_angular": pair(np.exp(-4.0)),
        "hand_velocity_finger_joint": pair(np.exp(-0.25)),
        "joint_target_acceleration_absolute": -5.0,
        "joint_target_acceleration_relative": -3.0,
    }
    assert result.robot_terms.keys() == expected.keys() == extensions.robot_weights.keys()
    for name, value in expected.items():
        assert result.robot_terms[name].item() == pytest.approx(value, rel=1e-6), name
    assert (result.total - baseline.total).item() == pytest.approx(
        sum(extensions.robot_weights[name] * value for name, value in expected.items()), rel=1e-6
    )
    with pytest.raises(ValueError, match="requires wrist_position_error"):
        tensor_reward.compute_tracking_reward(
            **object_tracking_inputs, **{**inputs, "wrist_position_error": None},
            reward_extensions=extensions,
        )


def test_hand_tracking_rejects_wrong_scale_units() -> None:
    from omegaconf import OmegaConf

    from tests.fixtures.rl_tracking_config import rl_tracking_options

    config = OmegaConf.to_container(rl_tracking_options().task.reward.terms.hand_tracking)
    hand_tracking.hand_tracking_from_mapping(config)
    config["position"]["exp"]["wrist_orientation"] = {"weight": 0.5, "scale_rad": 0.2}
    with pytest.raises(ValueError, match="wrist_orientation requires exactly"):
        hand_tracking.hand_tracking_from_mapping(config)


def test_wrist_twist_of_an_offset_frame_matches_its_pose_difference() -> None:
    """The measured twist and the reference's pose difference share one convention."""
    from leanretarget.physics_retarget.tracking.terms.tensor_math import quaternion_from_rotvec

    dt = 1e-3
    local = torch.tensor([[0.1, -0.2, 0.05, 0.8, 0.6, 0.0, 0.0]], dtype=torch.float64)
    linear = torch.tensor([[[0.3, -0.1, 0.2]]], dtype=torch.float64)
    angular = torch.tensor([[[0.4, 0.7, -0.5]]], dtype=torch.float64)
    start = quaternion_from_rotvec(torch.tensor([[0.3, 0.2, -0.4]], dtype=torch.float64))
    # A body turning about a world axis through its moving origin.
    poses = []
    for time in (-dt / 2, dt / 2):
        turn = quaternion_from_rotvec(angular[0] * time)
        quaternion = tensor_observation.quaternion_multiply(turn, start)
        poses.append(tensor_observation.body_frame_pose(linear[0] * time, quaternion, local[0]))
    reference = tensor_observation.wrist_reference_twist(torch.cat(poses), 1 / dt)
    twist = tensor_observation.body_frame_twist(start[None], linear, angular, local)
    torch.testing.assert_close(reference[1:], twist, atol=1e-5, rtol=0)
    assert not reference[0].any()
