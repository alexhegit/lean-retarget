"""The collector's captured CUDA graphs of one tracking task: action, post-physics, reset view."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from leanretarget.physics_retarget.tracking.backend.numerics import (
    NumericalStep,
    check_physics,
    finite_physics,
)
from leanretarget.physics_retarget.tracking.backend.step_graph import (
    ScalarSink,
    Segment,
    StepLog,
    Verdicts,
)
from leanretarget.physics_retarget.tracking.terms.episode_log import OUTCOME_COUNTS
from leanretarget.physics_retarget.tracking.terms.tensor_math import reference_indices

if TYPE_CHECKING:
    from unilab.base.torch_env import TorchEnvState

# Scalar-sink slots of the masked reset's outcome counts (never logged).
OUTCOME_SCALARS = tuple(f"_outcome.{name}" for name in OUTCOME_COUNTS)
_BAD_COUNT = "step_graph/bad_count"
_VERDICT = "step_graph/verdict"


class _ReadRecorder(dict):
    """Packet dict that records the names a body reads during its warm-up and capture."""

    def __init__(self, values):
        super().__init__(values)
        self.read = set()

    def __getitem__(self, name):
        self.read.add(name)
        return super().__getitem__(name)

    def get(self, name, default=None):
        self.read.add(name)
        return super().get(name, default)

    def items(self):
        # A body that iterates the packet may read any of it.
        self.read.update(self)
        return super().items()

    values = items


class TaskStepGraph:
    """Captured action, post-physics and reset-observation segments of the collector.

    Both step segments run at full width. Every per-step input (actions, reference
    index, the physics packet, previous observations) is copied into fixed
    carriers before a replay and public outputs are cloned after it, so the graphs
    only read and write tensors at fixed addresses. The segments' log scalars and
    the bad-row count share one device buffer and come back with one host read.
    The reset-phase observation build is a third segment over the same carriers.
    """

    def __init__(self, env) -> None:
        self.env = env
        self.sink = ScalarSink(env.device)
        self._actions = torch.zeros(
            (env.num_envs, len(env._program.action_names)), device=env.device,
        )
        self._indices: torch.Tensor | None = None
        self._values: dict[str, torch.Tensor] | None = None
        self._carriers: dict[str, torch.Tensor] = {}
        self._keys: tuple[str, ...] | None = None
        self._previous_obs: dict[str, torch.Tensor] | None = None
        self._numerics = NumericalStep(env.num_envs, env.device)
        self.verdict = Verdicts(env.device)
        # Outcome counts of the masked autoreset's rows (masked lifecycle only).
        self.outcome_counts: list | None = None
        # Carriers of the working state's done flags (UniLab fixed-shape lifecycle only).
        self._done: tuple[torch.Tensor, torch.Tensor] | None = None
        self._control_log: StepLog | None = None
        self._log: StepLog | None = None
        self._result: TorchEnvState | None = None
        self._reset_indices: torch.Tensor | None = None
        self._reset_snapshot: dict[str, torch.Tensor] | None = None
        self._reset_result: dict[str, torch.Tensor] | None = None
        self._reset_bound: _ReadRecorder | dict[str, torch.Tensor] | None = None
        self._reset_keys: frozenset[str] | None = None
        generators = env._graph_generators()
        # Names register during the eager warm-up calls; the first capture freezes the sink.
        self.action = Segment(
            self._apply, device=env.device, generators=generators, before_capture=self.sink.freeze,
        )
        self.update = Segment(
            self._update, device=env.device, generators=generators, before_capture=self.sink.freeze,
        )
        # The reset observation build draws no random number and logs no scalar, so
        # it must not freeze the sink before the step segments registered theirs.
        self.reset_obs = Segment(self._reset_obs, device=env.device, generators=generators)

    def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
        env = self.env
        env._scalar_sink = self.sink
        indices = reference_indices(
            env._reference_steps(state.info["steps"]),
            env._program.frame_count,
            env._reference_start_indices,
        )
        # The captured action term reads the reference index by address.
        if self._indices is None:
            self._indices = torch.zeros_like(indices)
        self._indices.copy_(indices)
        env._action_reference_indices = self._indices
        env._capture_return_frames(self._indices, state.info["steps"])
        env._action_state = state
        self._actions.copy_(actions)
        self.action.run()
        if env._layout.has_pose or env._parked_servo_targets:
            # Outside the graph: UniSim's servo target setter reads the device.
            env._command_pose_servos(env._applied_joint_targets)
        if env._disturbance_wrench is not None:
            # Outside the graph too: the backend stages the wrench from the host.
            env._disturbance_wrench.apply(env._sample_object_wrench())
        return env._control

    def _apply(self) -> None:
        env = self.env
        env.event_manager.apply(mode="step", dt=env.step_dt)
        env.action_manager.process_public_action(self._actions)
        env.action_manager.apply_action()
        self._control_log = env._control_log

    def update_state(self, state: TorchEnvState) -> TorchEnvState:
        env = self.env
        env._scalar_sink = self.sink
        # Physics advanced since the packet this env published last.
        env._reader.invalidate()
        self._values = self._stage_values(env._reader.read())
        self._stage_obs(state.obs)
        self.update.run()
        scalars = self.sink.take()
        bad_count = int(scalars.pop(_BAD_COUNT))
        self.verdict.poll(int(scalars.pop(_VERDICT)))
        if env.masked_autoreset and env._collect_training_episodes:
            # Outcomes of the episodes the masked autoreset is about to reset.
            self.outcome_counts = [scalars.pop(name) for name in OUTCOME_SCALARS]
        numerics = self._numerics
        env._numerical_transition_total += env.num_envs
        env._numerical_bad_total += bad_count
        result = self._result
        assert result is not None
        if env.persistent_step_buffers:
            # UniLab's fixed-shape lifecycle keeps this state as its working
            # carrier and publishes caller-owned copies itself, so every tensor
            # its masked reset reads or writes keeps a fixed address.
            result.info["numerical_bad"] = numerics.bad.clone()
            result.info["log"] = self._log_values(scalars, bad_count)
            if bad_count:
                env._dump_numerical_failure(numerics, env._reader.values)
            env._capture_return_facts(result, numerics.bad)
            return result
        public = result.replace(
            obs={name: value.clone() for name, value in result.obs.items()},
            reward=result.reward.clone(),
            terminated=result.terminated.clone(),
            truncated=result.truncated.clone(),
            info={
                **{name: value for name, value in result.info.items()
                   if name not in ("timing", "completion", "log")},
                "numerical_bad": numerics.bad.clone(),
            },
        )
        public.info["log"] = self._log_values(scalars, bad_count)
        if bad_count:
            env._dump_numerical_failure(numerics, env._reader.values)
        env._capture_return_facts(public, numerics.bad)
        return public

    def _log_values(self, scalars, bad_count) -> dict:
        env = self.env
        return {
            name: value if math.isfinite(value) else 0.0
            for name, value in {
                **self._control_log.take(scalars), **self._log.take(scalars),
                "Numerics/bad_env_count": bad_count,
                "Numerics/bad_transition_fraction": (
                    env._numerical_bad_total / env._numerical_transition_total
                ),
                "Numerics/reset_nonfinite_count": env._reset_nonfinite_count,
                # Replay evidence: 2 captured segments once both graphs exist.
                "Perf/collector_step_graph_captured": (
                    self.action.captured + self.update.captured
                ),
                "Perf/collector_step_graph_replays": (
                    self.action.replays + self.update.replays
                ),
            }.items()
        }

    def _stage_values(
        self, values: dict[str, torch.Tensor], keys=None,
    ) -> dict[str, torch.Tensor]:
        """Bind one physics packet for a captured body.

        The listed reads (all by default) are copied into fixed carriers; the
        other entries are bound unchanged because that body never reads them.
        """
        if self._keys is None:
            self._keys = tuple(values)
            self._carriers = {}
        elif self._keys != tuple(values):
            raise RuntimeError("physics read plan changed inside a captured step graph")
        carriers = self._carriers
        staged = list(values) if keys is None else [name for name in self._keys if name in keys]
        for name in staged:
            if name not in carriers:
                carriers[name] = torch.zeros_like(
                    values[name], memory_format=torch.contiguous_format,
                )
        if staged:
            torch._foreach_copy_(
                [carriers[name] for name in staged], [values[name] for name in staged],
            )
        return {**values, **carriers}

    def _stage_obs(self, previous_obs) -> None:
        """Copy the last public observations into fixed carriers."""
        if self._previous_obs is None:
            self._previous_obs = {
                name: torch.zeros_like(value) for name, value in previous_obs.items()
            }
        torch._foreach_copy_(
            list(self._previous_obs.values()), list(previous_obs.values()),
        )

    def reset_observation(self, context) -> dict[str, torch.Tensor]:
        """Build the reset-phase observations for these rows from fixed inputs.

        The reset's reference index goes into a carrier and its physics packet is
        staged like the step segments'; the body is the eager reset-phase call.
        The warm-up and capture calls stage every read through a recording dict;
        later calls only copy the reads the captured body actually uses.
        """
        env = self.env
        keys = self._reset_keys
        bound = self._stage_values(env._reader.values, keys)
        if keys is None:
            # One recorder for every warm-up call, so the snapshot views taken at the
            # first call and the body's reads are all known when the capture ends.
            recorder = self._reset_bound
            if recorder is None:
                recorder = self._reset_bound = _ReadRecorder(bound)
            else:
                recorder.clear()
                recorder.update(bound)
            bound = recorder
        else:
            self._reset_bound = bound
        if self._reset_indices is None:
            self._reset_indices = torch.zeros_like(context["indices"])
        if self._reset_snapshot is None:
            # Views of the carriers: every replay reads the current values.
            with env._reader.use_values(bound):
                self._reset_snapshot = env._snapshot()
        self._reset_indices.copy_(context["indices"])
        self.reset_obs.run()
        if keys is None and self.reset_obs.captured:
            self._reset_keys = frozenset(self._reset_bound.read)
        result = self._reset_result
        assert result is not None
        return result

    def _reset_obs(self) -> None:
        env = self.env
        with env._reader.use_values(self._reset_bound):
            self._reset_result = env._observation(
                self._reset_indices, snapshot=self._reset_snapshot,
                episode_steps=env._observation_context["episode_steps"], facts=None,
            )

    def _update(self) -> None:
        env = self.env
        numerics = self._numerics
        numerics.bad.zero_()
        check_physics(numerics, self._values)
        with env._reader.use_values(
            finite_physics(numerics, self._values, env._reader.fallback())
        ):
            # Bad rows fall back to the previous observation, as in the eager step.
            result = env._update_tracking_state(
                env._action_state.replace(obs=self._previous_obs), numerics,
                {"forward_ms": 0.0},
            )
        if env.persistent_step_buffers:
            # UniLab publishes the public copies after its masked reset, and that
            # reset clears the termination manager's done buffers in place. Keep
            # this transition's flags in carriers of their own, as UniLab's own
            # fixed-shape update does.
            if self._done is None:
                self._done = (
                    torch.zeros_like(result.terminated), torch.zeros_like(result.truncated),
                )
            self._done[0].copy_(result.terminated)
            self._done[1].copy_(result.truncated)
            result = result.replace(terminated=self._done[0], truncated=self._done[1])
        self._result = result
        self._log = env._tracking_log
        self.sink.add(_BAD_COUNT, numerics.bad.sum())
        self.sink.add(_VERDICT, self.verdict.value)
        if env.masked_autoreset and env._collect_training_episodes:
            # The masked autoreset replaces ``_reset_done_envs``: the ended
            # episodes' outcomes are reduced here, into the sink this step reads.
            self.sink.extend(
                OUTCOME_SCALARS, env._reset_outcome_counts(self._result, pending=True),
            )
