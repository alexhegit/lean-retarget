"""Optional replay sampling by reference step (``training.replay_sampling``; off by default).

The collector labels each transition with its reference step; the label travels next to the
packed row through UniLab's replay ingress into a ring on the learner device. There
``uniform_timestep`` gives every step that has data the same probability, while
``uniform_transition`` keeps uniform sampling and only adds the statistics.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import torch
from unilab.rl.runtime.ipc.replay_buffer import ReplayBuffer
from unilab.rl.runtime.ipc.replay_pipelines.device import (
    DeviceReplayPipeline,
    _ring_spans,
)
from unilab.rl.runtime.offpolicy.worker import offpolicy_collector_fn


class ReferenceStepEnv:
    """Hand the replay buffer the reference step of each transition, taken before autoreset."""

    def __init__(self, environment, replay_buffer):
        self._environment = environment
        self._replay_buffer = replay_buffer

    def __getattr__(self, name):
        return getattr(self._environment, name)

    def step(self, action):
        state = self._environment.step(action)
        reference_steps = state.info.get("transition_reference_step")
        if reference_steps is None:
            raise ValueError("Environment must supply transition_reference_step before autoreset")
        self._replay_buffer._reference_pending_steps = torch.as_tensor(reference_steps)
        return state


def reference_step_collector_fn(stop_event, env_factory, replay_buffer, **kwargs):
    def make_env(num_envs, env_cfg_override):
        return ReferenceStepEnv(env_factory(num_envs, env_cfg_override), replay_buffer)

    return offpolicy_collector_fn(
        stop_event=stop_event,
        env_factory=make_env,
        replay_buffer=replay_buffer,
        **kwargs,
    )


class ReferenceReplayBuffer(ReplayBuffer):
    """UniLab's replay ingress with one reference-step label per transition."""

    def add_batch(self, obs, *args, **kwargs):
        reference_steps = self._reference_pending_steps
        count = int(obs.shape[0])
        if (
            not isinstance(reference_steps, torch.Tensor)
            or reference_steps.shape != (count,)
            or reference_steps.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Replay requires one integer reference step per transition")
        first, stop = self.reference_step_range
        torch._assert_async(
            ((reference_steps >= first) & (reference_steps < stop)).all(),
            "Replay reference step is outside reference_step_range",
        )
        self._reference_active_steps = reference_steps
        self._reference_write_offset = 0
        try:
            return super().add_batch(obs, *args, **kwargs)
        finally:
            self._reference_active_steps = None

    def _write_transition_rows(self, target, obs, *args, **kwargs):
        super()._write_transition_rows(target, obs, *args, **kwargs)
        count = int(obs.shape[0])
        start = self._reference_write_offset
        labels = self._reference_active_steps[start : start + count]
        slot = next(
            index
            for index, candidate in enumerate(self._ingress_slots)
            if candidate.untyped_storage().data_ptr() == target.untyped_storage().data_ptr()
        )
        self._reference_ingress_slots[slot][:count].copy_(labels.to(torch.float32))
        self._reference_write_offset = start + count


def _install_reference_ingress(replay_buffer, reference_step_range):
    first, stop = reference_step_range
    if not 0 <= first < stop <= 2**24:
        raise ValueError("reference_step_range must fit exact non-negative FP32 integers")
    if getattr(replay_buffer, "reference_step_range", None) is not None:
        raise ValueError("Reference replay ingress is already installed")
    replay_buffer.__class__ = ReferenceReplayBuffer
    replay_buffer.reference_step_range = reference_step_range
    replay_buffer._reference_pending_steps = None
    replay_buffer._reference_active_steps = None
    replay_buffer._reference_write_offset = 0
    replay_buffer._reference_ingress_slots = [
        torch.empty(
            replay_buffer.ingress_slot_rows,
            dtype=torch.float32,
            device=replay_buffer._ingress_device,
        ).share_memory_()
        for _ in replay_buffer._ingress_slots
    ]


def step_counts(labels: torch.Tensor, size: int) -> torch.Tensor:
    """Count known-range labels without bincount's dynamic CUDA output size."""
    counts = torch.zeros(size, dtype=torch.int64, device=labels.device)
    return counts.scatter_add_(0, labels, torch.ones_like(labels))


def sample_reference_rows(labels, counts, sample_count, sampling, generator):
    """Return physical ring rows; inverse counts give P(j) = 1 / (K * n_t)."""
    if sampling == "uniform_transition":
        return torch.randint(
            len(labels), (sample_count,), device=labels.device, generator=generator
        )
    if sampling != "uniform_timestep":
        raise ValueError(f"Unknown reference replay sampling: {sampling}")
    weights = counts[labels].to(torch.float64).reciprocal()
    return torch.multinomial(weights, sample_count, replacement=True, generator=generator)


class ReferenceTimestepReplay(DeviceReplayPipeline):
    """Sample one committed ring snapshot and log only batches used by the learner."""

    def __init__(
        self,
        replay_buffer,
        *,
        sampling,
        batch_size,
        reference_step_range,
        log_dir,
        log_interval=25,
        tensorboard=True,
        **kwargs,
    ):
        if sampling not in {"uniform_transition", "uniform_timestep"}:
            raise ValueError("Unknown reference replay sampling")
        if replay_buffer.capacity > 2**24:
            raise ValueError("Reference replay supports at most 2**24 replay rows")
        if torch.device(kwargs["device"]).type != "cuda":
            raise ValueError("Reference replay requires CUDA")
        if batch_size < 1 or kwargs["sample_count"] % batch_size or log_interval < 1:
            raise ValueError("Replay requires whole minibatches and a positive log interval")
        _install_reference_ingress(replay_buffer, reference_step_range)
        self._sampling = sampling
        self._batch_size = batch_size
        self._first_step, self._step_stop = reference_step_range
        self._log_dir = Path(log_dir) / "replay_sampling"
        self._log_interval = log_interval
        self._tensorboard = tensorboard
        self._writer = None
        self._warming = False
        self._diagnostics = [None, None]
        super().__init__(replay_buffer, **kwargs)
        self._gpu_reference_steps = torch.empty(
            replay_buffer.capacity, dtype=torch.float32, device=self._device
        )
        self._sample_counts = torch.zeros(self._step_stop, device=self._device, dtype=torch.int64)
        self._expected_counts = torch.zeros(
            self._step_stop, device=self._device, dtype=torch.float64
        )
        self._duplicates = []
        self._timings = []
        self._ticks = []
        self._latest_counts = None
        self._latest_metadata = None

    def _submit_span_copy(self, *, start, end, source, ingress_slot):
        super()._submit_span_copy(
            start=start, end=end, source=source, ingress_slot=ingress_slot
        )
        labels = self._replay_buffer._reference_ingress_slots[ingress_slot][: end - start]

        with torch.cuda.device(self._device), torch.cuda.stream(self._sync_stream):
            source_offset = 0
            for offset, length in _ring_spans(start, end, self._capacity):
                self._gpu_reference_steps[offset : offset + length].copy_(
                    labels[source_offset : source_offset + length], non_blocking=True
                )
                source_offset += length
            done_event = torch.cuda.Event()
            done_event.record(self._sync_stream)
        span_end, _, slot, span_start, count = self._span_events[-1]
        self._span_events[-1] = (span_end, done_event, slot, span_start, count)

    def warmup(self):
        self._warming = True
        try:
            return super().warmup()
        finally:
            self._warming = False

    def _gather_rows(self, *, visible_size, slot, gen):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        if self._warming:
            labels = (
                torch.arange(visible_size, device=self._device)
                % (self._step_stop - self._first_step)
                + self._first_step
            )
        else:
            labels = self._gpu_reference_steps[:visible_size].to(torch.int64)
        counts = step_counts(labels, self._step_stop)
        rows = sample_reference_rows(labels, counts, self._sample_count, self._sampling, gen)
        self._gather_packed_rows(rows, slot)
        actual = step_counts(labels[rows], self._step_stop)
        if self._sampling == "uniform_timestep":
            nonempty = counts > 0
            expected = nonempty.double() * (self._sample_count / nonempty.sum())
        else:
            expected = counts.double() * (self._sample_count / visible_size)
        sorted_rows = rows.reshape(-1, self._batch_size).sort(dim=1).values
        duplicates = (sorted_rows[:, 1:] == sorted_rows[:, :-1]).sum(dim=1) / self._batch_size
        end.record()
        self._diagnostics[slot] = (counts, actual, expected, duplicates, begin, end)

    def after_tick(self):
        if self._has_hot_batch:
            counts, actual, expected, duplicates, begin, end = self._diagnostics[self._hot]
            stream = torch.cuda.current_stream(self._device)
            for tensor in (counts, actual, expected, duplicates):
                tensor.record_stream(stream)
            self._sample_counts += actual
            self._expected_counts += expected
            self._duplicates.append(duplicates)
            self._timings.append((begin, end))
            self._ticks.append(self._hot_metadata.tick_id)
            self._latest_counts = counts
            self._latest_metadata = self._hot_metadata
            if len(self._ticks) >= self._log_interval:
                self._flush()
        super().after_tick()

    def _flush(self):
        if not self._ticks:
            return
        counts = self._latest_counts.cpu().numpy()
        actual = self._sample_counts.cpu().numpy()
        expected = self._expected_counts.cpu().numpy()
        duplicates = torch.cat(self._duplicates).cpu().numpy()
        sampling_ms = np.array([begin.elapsed_time(end) for begin, end in self._timings])
        nonempty = counts[counts > 0]
        metadata = self._latest_metadata
        self._log_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self._log_dir / f"window-{self._ticks[-1]:08d}.npz",
            sampling=self._sampling,
            consumed_ticks=np.array(self._ticks),
            snapshot_ptr=metadata.snapshot_ptr,
            snapshot_size=metadata.snapshot_size,
            eligible_steps=np.arange(self._first_step, self._step_stop),
            counts=counts,
            sample_counts=actual,
            sampling_frequency=actual / actual.sum(),
            expected_sample_counts=expected,
            duplicate_fraction_per_minibatch=duplicates,
            sampling_ms=sampling_ms,
        )
        if self._tensorboard:
            if self._writer is None:
                from torch.utils.tensorboard import SummaryWriter

                self._writer = SummaryWriter(str(self._log_dir.parent), filename_suffix=".replay")
            values = {
                "valid_steps": len(nonempty),
                "coverage": len(nonempty) / (self._step_stop - self._first_step),
                "count_min": nonempty.min(),
                "count_p10": np.quantile(nonempty, 0.1),
                "count_median": np.median(nonempty),
                "duplicate_fraction": duplicates.mean(),
                "sampling_ms": sampling_ms.mean(),
                "consumed_samples": actual.sum(),
            }
            for name, value in values.items():
                self._writer.add_scalar(f"Replay/{name}", float(value), metadata.snapshot_ptr)
            self._writer.flush()
        self._sample_counts.zero_()
        self._expected_counts.zero_()
        self._duplicates.clear()
        self._timings.clear()
        self._ticks.clear()

    def close(self):
        if self._closed:
            return
        try:
            self._flush()
        finally:
            try:
                if self._writer is not None:
                    self._writer.close()
                if hasattr(self, "_gpu_reference_steps"):
                    del self._gpu_reference_steps
            finally:
                super().close()


def install_reference_replay(runner, *, training, frame_count, stabilization, log_dir):
    """Replace one runner's replay sampling by ``training.replay_sampling``."""
    # Only a frozen reset hold trains on targets at frame 0; other targets lie at least one ahead.
    frozen = stabilization is not None and stabilization["mode"] == "frozen_reference"
    runner.replay_pipeline_factory = partial(
        ReferenceTimestepReplay,
        sampling=training["replay_sampling"],
        batch_size=training["batch_size"],
        reference_step_range=(0 if frozen else 1, frame_count),
        log_dir=log_dir,
        log_interval=training["runtime"]["log_interval"],
        tensorboard=training["logger"] == "tensorboard",
    )
    start_collector = runner._start_collector

    def start_with_reference(*, target_fn, kwargs):
        if target_fn is not offpolicy_collector_fn:
            raise ValueError("Reference replay requires UniLab's off-policy collector")
        return start_collector(target_fn=reference_step_collector_fn, kwargs=kwargs)

    runner._start_collector = start_with_reference
