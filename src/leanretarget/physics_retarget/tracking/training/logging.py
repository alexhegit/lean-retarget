"""Log FlashSAC training and task scalars on iteration and transition axes."""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any


def tensorboard_layout() -> dict:
    """Prefer transition-based comparison; keep iteration as a secondary view."""
    charts = {
        "Reward per step": ("RewardStep/total_mean",),
        "Object position error (m)": ("Train/Tracking/object_position_error_m_mean",),
        "Object orientation error (rad)": ("Train/Tracking/object_orientation_error_rad_mean",),
        "Training goal success (configured horizon or demo end)": ("Episode/success_rate",),
        "Training completed episodes": ("Episode/completed_count",),
        "Full sequence success": ("Episode/full_success_rate",),
        "Full completion": ("Episode/full_completion_fraction",),
        "Full completed episodes": ("Episode/full_completed_count",),
        "Actor loss": ("Loss/actor",),
        "Critic loss": ("Loss/critic",),
    }
    return {
        title: {
            # Custom Scalars accepts regexes; keep the two axes in separate charts.
            name: ["Multiline", [f"^{prefix}{tag}$" for tag in tags]]
            for name, tags in charts.items()
        }
        for title, prefix in (("Training (env steps)", "ByStep/"), ("Training (iter)", ""))
    }


def write_scalar_axes(writer, scalars, *, iteration: int | None, env_steps: int) -> None:
    """Batch one snapshot per axis; warmup has only an environment-step axis."""
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary

    values = {tag: float(value) for tag, value in scalars.items()}
    if not values:
        return
    wall_time = time.time()
    for prefix, step in (("", iteration), ("ByStep/", env_steps)):
        if step is None or step < 0:
            continue
        writer.file_writer.add_event(Event(
            step=step,
            summary=Summary(value=[
                Summary.Value(tag=prefix + tag, simple_value=value)
                for tag, value in values.items()
            ]),
        ), walltime=wall_time)


def install_learner_logging(runner, *, iteration_clock=None) -> None:
    """Adapt one runner instance at its completed-cycle logger boundary.

    UniLab calls _aggregate_log_statistics after updates and replay counter sync,
    then log_step with the actual completed iteration (never during warmup).
    """
    original_aggregate = runner._aggregate_log_statistics
    installed = False
    started = time.monotonic()

    def aggregate(logger, **kwargs):
        nonlocal installed
        if iteration_clock is not None:
            iteration_clock.value = int(runner.learner.update_count)
        if not installed:
            original_write = logger._write_backend_scalars
            aliases = {
                "Train/mean_reward": "Episode/return_mean_ep100",
                "Train/mean_episode_length": "Episode/length_mean_ep100",
                "Episode/timeout_rate": "Diagnostics/Episode/timeout_rate_last_collector_report",
                "Loss/entropy": "Policy/entropy",
            }

            def write(scalars, iteration):
                renamed = {}
                for tag, value in scalars.items():
                    name = aliases.get(tag, tag)
                    if tag.startswith("Perf/") and tag != "Perf/total_fps":
                        name = f"Diagnostics/{tag}"
                    renamed[name] = value
                renamed["Perf/training_time_s"] = time.monotonic() - started
                original_write(renamed, iteration)

            def write_tensorboard(scalars, env_steps):
                write_scalar_axes(
                    logger._tb_writer, dict(scalars),
                    iteration=logger._iteration, env_steps=env_steps,
                )

            logger._write_backend_scalars = write
            logger._write_tb_scalars = write_tensorboard
            if logger._tb_writer is not None:
                logger._tb_writer.add_custom_scalars(tensorboard_layout())
            installed = True
        return original_aggregate(logger, **kwargs)

    runner._aggregate_log_statistics = aggregate


def full_sequence_summary(shared) -> dict:
    """Read the collector's final snapshot after the runner has joined it."""
    with shared.get_lock():
        finalized, success, failure, censored = shared[:]
    if not finalized:
        return {"status": "unavailable"}
    completed = success + failure
    return {
        "status": "completed", "success_count": success, "failure_count": failure,
        "censored_count": censored, "completed_count": completed,
        "success_rate": success / completed if completed else None,
    }


class FlashSACLoggingEnv:
    """Write task logs on learner-iteration and environment-transition axes.

    UniLab's off-policy collector forwards only ``reward/*`` entries, dropping
    TRACKING's task tags. A collector-owned writer preserves their names and
    aggregates episode outcomes at the source, before their counters are reset.
    """

    def __init__(
        self, environment: Any, log_dir: Path | None, interval: int, *,
        full_sequence_stats=None, iteration_clock=None,
        segment_diagnostics_dir: Path | None = None,
        voc_curriculum: bool = False,
        step_graph_stats=None,
    ) -> None:
        if interval < 1:
            raise ValueError("FlashSAC task log interval must be positive")
        self._environment = environment
        self._log_dir = log_dir
        self._segment_diagnostics_dir = segment_diagnostics_dir
        self._interval = interval
        self._steps = 0
        self._pending_steps = 0
        self._sums: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)
        self._last: dict[str, float] = {}
        self._writer = None
        self._full_sequence_stats = full_sequence_stats
        self._iteration_clock = iteration_clock
        self._closed = False
        self._voc_curriculum = voc_curriculum
        self._step_graph_stats = step_graph_stats

    def __getattr__(self, name: str) -> Any:
        return getattr(self._environment, name)

    def step(self, actions: Any) -> Any:
        if self._voc_curriculum:
            # The learner's completed-update count drives the VOC curriculum.
            self._environment.set_voc_iteration(self._iteration_clock.value)
        state = self._environment.step(actions)
        for tag, value in state.info["log"].items():
            if tag == "Train/iteration":
                self._last[tag] = float(value)
            else:
                self._sums[tag] += float(value)
                self._counts[tag] += 1
        self._steps += 1
        self._pending_steps += 1
        if self._pending_steps == self._interval:
            self._flush()
        return state

    def _write_scalars(self, values, *, iteration) -> None:
        if self._log_dir is None:
            return
        if self._writer is None:
            from torch.utils.tensorboard import SummaryWriter

            # Builder probes never step, so they must not create event files.
            self._writer = SummaryWriter(str(self._log_dir), filename_suffix=".task")
        write_scalar_axes(
            self._writer, values, iteration=iteration, env_steps=self._steps * self.num_envs,
        )
        self._writer.flush()

    def _flush(self, *, final: bool = False) -> None:
        if not self._pending_steps and not final:
            return
        # Capture the clock at the window boundary, before logging can take time.
        # This is training progress at collection time, not a frozen policy version.
        iteration = self._iteration_clock.value if self._iteration_clock is not None else None
        if self._segment_diagnostics_dir is not None and self._pending_steps:
            import numpy as np

            directory = self._segment_diagnostics_dir
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                directory / f"window-{self._steps:012d}.npz",
                **self._environment.pop_segment_diagnostics(),
                env_steps_start=(self._steps - self._pending_steps) * self.num_envs,
                env_steps_end=self._steps * self.num_envs,
                learner_iteration=-1 if iteration is None else iteration,
            )
        snapshot_return = getattr(self._environment, "supermimic_sampling_snapshot", None)
        if self._log_dir is not None and self._pending_steps and snapshot_return is not None:
            returns = snapshot_return()
            if returns is not None:
                import numpy as np

                directory = Path(self._log_dir) / "supermimic_sampling"
                directory.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    directory / f"window-{self._steps:012d}.npz", **returns,
                    env_steps_end=self._steps * self.num_envs,
                    learner_iteration=-1 if iteration is None else iteration,
                )
        values = {tag: total / self._counts[tag] for tag, total in self._sums.items()}
        values.update(self._last)
        # Compute rates from all ended episodes in this window, not mean step rates.
        values.update(self._environment.pop_episode_log())
        if final and not self._pending_steps:
            # Teardown can follow a flush at the same step. Only censoring changed;
            # writing an empty window would overwrite the last rates' denominators.
            values = {
                tag: value for tag, value in values.items()
                if tag in {
                    "Diagnostics/Episode/full_active_count",
                    "Diagnostics/Episode/full_censored_count",
                }
            }
        values = {
            f"Diagnostics/{tag}" if tag.startswith("Perf/") else tag: value
            for tag, value in values.items()
        }
        self._write_scalars(values, iteration=iteration)
        self._sums.clear()
        self._counts.clear()
        self._last.clear()
        self._pending_steps = 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            # Builder probes never step and must not publish a collector snapshot.
            if self._steps:
                shared = self._full_sequence_stats
                if shared is not None:
                    counts = self._environment.finalize_full_sequence_stats()
                    with shared.get_lock():
                        shared[:] = [1, counts["success"], counts["failure"], counts["censored"]]
                if self._step_graph_stats is not None:
                    segments = getattr(self._environment, "_step_graph", None)
                    reset_graph = getattr(self._environment, "autoreset_graph", None)
                    self._step_graph_stats[:] = [
                        segments is not None,
                        segments.action.captured + segments.update.captured
                        + segments.reset_obs.captured if segments else 0,
                        segments.action.replays + segments.update.replays if segments else 0,
                        bool(reset_graph is not None and reset_graph.captured),
                        reset_graph.replays if reset_graph is not None else 0,
                    ]
                self._flush(final=True)
            if self._writer is not None:
                self._writer.close()
        finally:
            self._environment.close()

    def cleanup(self) -> None:
        """The collector prefers cleanup over close; both must finalize our counters."""
        self.close()
