"""Focused collector diagnostics, final snapshots and log windows."""

import multiprocessing
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from leanretarget.physics_retarget.tracking.terms.segment_diagnostics import (
    FAILURE_REASONS,
    SegmentDiagnostics,
)
from leanretarget.physics_retarget.tracking.training.logging import (
    FlashSACLoggingEnv,
    full_sequence_summary,
    install_learner_logging,
)


def test_segment_windows_keep_counts_roles_and_partial_tail(tmp_path):
    from leanretarget.physics_retarget.tracking.terms.reset import (
        DEFAULT_SUCCESS_GUIDED_SAMPLING,
        SuccessStartSampler,
    )

    stats = SegmentDiagnostics(6, 2., 3, "cpu")
    sampler = SuccessStartSampler(
        6, DEFAULT_SUCCESS_GUIDED_SAMPLING, np.random.default_rng(1), task_fps=2.,
    )
    sampler.finish(np.array([0, 0]), np.array([True, False]))
    clock = SimpleNamespace(value=-1)

    def step(_):
        # Two failures at target 3, one in each role; a validation failure is excluded.
        indices = torch.tensor([1, 3, 3, 5])
        training = torch.tensor([True, True, True, False])
        full = torch.tensor([False, False, True, False])
        failed = torch.tensor([False, True, True, True])
        reasons = {name: torch.zeros(4, dtype=torch.bool) for name in FAILURE_REASONS}
        reasons["object_deviation"] = failed
        reasons["object_orientation"] = failed  # Overlap must not double-count failure.
        stats.record_transitions(indices, training, full, failed, reasons)
        stats.record_starts(
            torch.tensor([0, 0, 2, 5]),  # Frame 5 belongs to validation.
            torch.tensor([True, False, False, False]),
            torch.tensor([False, True, False, False]),
            torch.tensor([False, False, True, False]),
        )
        # Simulate autoreset changing targets after diagnostics capture.
        indices.zero_()
        return SimpleNamespace(info={"log": {}})

    env = SimpleNamespace(
        num_envs=4, step=step, close=lambda: None, pop_episode_log=lambda: {},
        pop_segment_diagnostics=lambda: stats.pop(sampler),
    )
    wrapper = FlashSACLoggingEnv(
        env, None, 2, iteration_clock=clock, segment_diagnostics_dir=tmp_path,
    )
    wrapper.step(None)
    wrapper.step(None)
    clock.value = 7
    wrapper.step(None)
    wrapper.close()
    wrapper.close()
    paths = sorted(tmp_path.glob("window-*.npz"))
    assert len(paths) == 2
    for path, repeats, start, end, iteration in zip(paths, [2, 1], [0, 8], [8, 12], [-1, 7]):
        with np.load(path) as data:
            assert int(data["env_steps_start"]) == start
            assert int(data["env_steps_end"]) == end
            assert int(data["learner_iteration"]) == iteration
            assert data["start_success_count"].sum() == repeats
            assert data["start_failure_count"].sum() == repeats
            assert data["start_censored_count"].sum() == repeats
            np.testing.assert_array_equal(data["visit_count"].sum(axis=1), [2 * repeats, repeats])
            np.testing.assert_array_equal(data["failure_count"][:, 3], [repeats, repeats])
            assert data["failure_count"].sum() == 2 * repeats
            assert data["failure_reason_count"].sum() == 4 * repeats
            np.testing.assert_array_equal(data["reference_time_s"], np.arange(6) / 2)
            assert data["success_guided_sampling_success_rate"][0] == 0.5
            assert np.isnan(data["success_guided_sampling_success_rate"][1:]).all()

    # Closing exactly at a flush boundary must not overwrite the nonempty window.
    directory = tmp_path / "exact"
    exact = FlashSACLoggingEnv(env, None, 1, segment_diagnostics_dir=directory)
    exact.step(None)
    path, = directory.glob("window-*.npz")
    before = path.read_bytes()
    exact.close()
    assert path.read_bytes() == before


def test_learner_logging_keeps_training_scalars(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    logger_class = pytest.importorskip("unilab.rl.logging.offpolicy").OffPolicyLogger
    logger = logger_class(log_dir=str(tmp_path), log_interval=25)
    clock = multiprocessing.get_context("spawn").Value("q", -1)
    runner = SimpleNamespace(
        learner=SimpleNamespace(update_count=0),
        _aggregate_log_statistics=lambda *args, **kw: kw,
    )
    install_learner_logging(runner, iteration_clock=clock)
    assert clock.value == -1
    try:
        # A restored update count and a cycle without a log both publish real progress.
        for iteration, steps in ((225, 20000), (226, 22000), (250, 28000)):
            runner.learner.update_count = iteration
            assert runner._aggregate_log_statistics(logger, marker=1) == {"marker": 1}
            assert clock.value == iteration
            logger.log_collector(total_steps=steps, buffer_size=steps)
            logger.log_step(iteration, metrics={"Loss/entropy": 3}, return_mean_ep100=2)
    finally:
        logger.close()

    events = EventAccumulator(str(tmp_path)).Reload()
    tags = events.Tags()["scalars"]
    assert "Train/mean_reward" not in tags
    assert "Loss/entropy" not in tags
    assert "Diagnostics/Perf/learning_time" in tags
    for tag in (tag for tag in tags if not tag.startswith("ByStep/")):
        by_iter, by_step = events.Scalars(tag), events.Scalars("ByStep/" + tag)
        assert [event.step for event in by_iter] == [225, 250]
        assert [event.step for event in by_step] == [20000, 28000]
        assert [(event.wall_time, event.value) for event in by_iter] == [
            (event.wall_time, event.value) for event in by_step
        ]
    assert events.Scalars("Episode/return_mean_ep100")[-1].value == 2
    assert events.Scalars("Policy/entropy")[-1].value == 3
    assert events.Scalars("Perf/training_time_s")[-1].value >= 0


def test_task_window_uses_last_iteration_and_time_mean(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    clock = multiprocessing.get_context("spawn").Value("q", -1)
    values = iter([{"Train/iteration": 0, "Train/Tracking/error": 2},
                   {"Train/iteration": 1, "Train/Tracking/error": 4}] * 2)

    def pop_episode_log():
        # An update during the flush must not move the captured window boundary.
        if clock.value >= 0:
            clock.value += 1
        return {"Episode/completed_count": 4, "Episode/success_rate": 0.75}

    env = SimpleNamespace(
        num_envs=4, step=lambda _: SimpleNamespace(info={"log": next(values)}),
        pop_episode_log=pop_episode_log, close=lambda: None,
    )
    wrapper = FlashSACLoggingEnv(env, tmp_path, 2, iteration_clock=clock)
    try:
        wrapper.step(None)
        wrapper.step(None)
        warmup = EventAccumulator(str(tmp_path)).Reload()
        assert all(tag.startswith("ByStep/") for tag in warmup.Tags()["scalars"])
        assert warmup.Scalars("ByStep/Episode/success_rate")[0].step == 8
        clock.value = 225
        wrapper.step(None)
        wrapper.step(None)
    finally:
        wrapper.close()

    events = EventAccumulator(str(tmp_path)).Reload()
    for tag, value in {
        "Train/iteration": 1, "Train/Tracking/error": 3, "Episode/success_rate": 0.75,
    }.items():
        assert [(event.step, event.value) for event in events.Scalars(tag)] == [(225, value)]
        assert [(event.step, event.value) for event in events.Scalars("ByStep/" + tag)] == [
            (8, value), (16, value),
        ]


def test_collector_finalizes_after_flush_without_recounting(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    shared = multiprocessing.get_context("spawn").Array("q", [0, 0, 0, 0])
    calls = []
    windows = iter([
        {"Episode/full_success_rate": 0.75, "Episode/full_completed_count": 4,
         "Diagnostics/Episode/full_active_count": 2,
         "Diagnostics/Episode/full_censored_count": 0},
        {"Episode/full_completed_count": 0, "Diagnostics/Episode/full_active_count": 0,
         "Diagnostics/Episode/full_censored_count": 2},
    ])
    env = SimpleNamespace(
        num_envs=4, step=lambda _: SimpleNamespace(info={"log": {}}),
        pop_episode_log=lambda: next(windows),
        finalize_full_sequence_stats=lambda: calls.append("finalize") or {
            "success": 3, "failure": 1, "censored": 2,
        },
        close=lambda: calls.append("close"),
    )
    assert full_sequence_summary(shared) == {"status": "unavailable"}
    probe = FlashSACLoggingEnv(env, None, 1, full_sequence_stats=shared)
    probe.close()
    assert full_sequence_summary(shared) == {"status": "unavailable"}
    calls.clear()
    wrapper = FlashSACLoggingEnv(
        env, tmp_path, 1, full_sequence_stats=shared,
        iteration_clock=multiprocessing.get_context("spawn").Value("q", 25),
    )
    wrapper.step(None)
    assert wrapper._pending_steps == 0
    wrapper.cleanup()
    wrapper.close()
    assert calls == ["finalize", "close"]
    assert full_sequence_summary(shared) == {
        "status": "completed", "success_count": 3, "failure_count": 1,
        "censored_count": 2, "completed_count": 4, "success_rate": 0.75,
    }

    events = EventAccumulator(str(tmp_path)).Reload()
    for prefix, step in (("", 25), ("ByStep/", 4)):
        assert [
            (event.step, event.value)
            for event in events.Scalars(prefix + "Episode/full_completed_count")
        ] == [(step, 4)]
        assert events.Scalars(prefix + "Episode/full_success_rate")[-1].value == 0.75
        assert events.Scalars(prefix + "Diagnostics/Episode/full_censored_count")[-1].value == 2
