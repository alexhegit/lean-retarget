"""FlashSAC validation with a separate physics clock and h2r-bench's seed disturbance.

Rollouts run in the learner's process, or in a worker process. With a worker, training
continues while a checkpoint that cannot yet stop it is scored, and the learner polls for
the verdict. Beside training the rollouts take two to four times as long, so the learner
waits for the verdict of a checkpoint that may stop it: the wait is then as short as a
rollout in its own process, and no iteration runs past the stop.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from leanretarget.artifacts import load_robot_kinematic_reference_artifact
from leanretarget.h2r.input import load_bound_task
from leanretarget.h2r.method_rollout import (
    VELOCITY_FIELDS,
    check_initial_state,
    playback_environment,
    playback_episodes,
    state_columns,
    task_states,
)
from leanretarget.h2r.validation_metrics import ValidationMetrics
from leanretarget.physics_retarget.tracking.algos.flashsac.deployment import checkpoint_actor
from leanretarget.physics_retarget.tracking.deployment import read_context

from .early_stopping import RATES, Candidate, EarlyStopping, Selection, report_milestone

_CAPTURED = ("robot_q", "object_root_pose", "object_q")


def _serve(connection, log_dir, device, options):
    """Worker process: score each checkpoint path received, until ``None``."""
    try:
        from leanretarget.physics_retarget.tracking.backend.device import configure_process_device
        from leanretarget.physics_retarget.tracking.task_spec import load_task_program

        configure_process_device("mjwarp", device)
        validation = Validation(
            load_task_program(log_dir / "deployment/task_spec.json"), log_dir, device,
            {"logger": "none", "max_iterations": 0, "resume_checkpoint": None}, options,
            asynchronous=False,
        )
        while (path := connection.recv()) is not None:
            connection.send(validation.evaluate(path))
    except BaseException as error:  # The learner re-raises it at its next poll.
        connection.send(RuntimeError(f"{type(error).__name__}: {error}"))
        raise


class Validation:
    def __init__(
        self, program, log_dir, device, training, options: EarlyStopping, *, asynchronous=False,
    ):
        substeps = options.physics_hz / program.task_fps
        if substeps < 1 or not np.isclose(substeps, round(substeps), rtol=0, atol=1e-9):
            raise ValueError("early_stopping.physics_hz must be an integer multiple of task_fps")
        self.program = program
        self.device = device
        self.context = read_context(log_dir / "deployment/deployment.json")
        reference = load_robot_kinematic_reference_artifact(Path(self.context["reference_path"]))
        self.task = load_bound_task(reference.source.postprocessed.demo)
        if not np.isclose(program.timestamps[-1], self.task.duration_s, rtol=0, atol=1e-10):
            raise ValueError("Early stopping requires the full sequence")
        self.columns = state_columns(program, self.task)
        self.metrics = ValidationMetrics(self.task, program.ignored_rotation_axis)
        # Scoring samples on the control grid need only the state after each control step.
        control = np.arange(program.frame_count) / program.task_fps
        self.control_grid = len(control) == len(self.metrics.times) and np.allclose(
            control, self.metrics.times, rtol=0, atol=1e-9
        )
        self.selection = Selection(options)
        self.budget = training["max_iterations"]
        self.iterations = options.iterations(self.budget)
        self.log = log_dir / "validation.jsonl"
        # Checkpoints handed to the worker whose verdict has not arrived, oldest first.
        self.pending = deque()
        # Whether the next checkpoint may stop training, given the verdicts so far.
        self.candidate = False
        self.worker = self.connection = None
        if asynchronous:
            context = multiprocessing.get_context("spawn")
            self.connection, remote = context.Pipe()
            self.worker = context.Process(
                target=_serve, args=(remote, log_dir, device, options), daemon=True,
            )
            self.worker.start()
            remote.close()
        self.environment = None
        self.actor = None
        self.writer = None
        if training["resume_checkpoint"]:
            self._restore(Path(training["resume_checkpoint"]))
        if training["logger"] == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(log_dir), filename_suffix=".validation")

    def _restore(self, checkpoint):
        """Carry forward only the validation history up to the resumed learner state."""
        history = checkpoint.with_name(self.log.name)
        if not history.exists():  # Training which did not yet run validation.
            return
        iteration = int(
            torch.load(checkpoint, map_location="meta", weights_only=False)["update_count"]
        )
        lines = history.read_text().splitlines()
        with self.log.open("w") as output:
            for line in lines:
                row = json.loads(line)
                if row["iteration"] > iteration:
                    break
                if row["task_id"] != self.task.task_id:
                    raise ValueError("Validation history belongs to a different sequence")
                # Older validation logs used the training physics step.
                previous_hz = row.get("physics_hz", 1 / self.program.sim_dt)
                options = self.selection.options
                if (previous_hz, row.get("disturbance")) != (
                    options.physics_hz, options.disturbance,
                ):
                    continue
                self.selection.remember(Candidate.from_row(row))
                print(line, file=output)
        best = self.selection.options.choose(self.selection.history)
        if best and not Path(best.checkpoint).is_file():
            raise FileNotFoundError(best.checkpoint)

    def evaluate(self, path):
        """The four success flags and the AUC10-All of each rollout, and the elapsed time."""
        started = time.monotonic()
        # Constructing an independent actor and resetting the validation task must
        # not consume the learner's Torch random stream.
        with torch.random.fork_rng(devices=[torch.device(self.device)]):
            if self.environment is None:
                options = self.selection.options
                self.environment = playback_environment(
                    self.context,
                    "mjwarp",
                    self.device,
                    options.num_rollouts,
                    physics_hz=options.physics_hz,
                    disturbance=options.disturbance,
                    failure_dir=str(self.log.with_name("numerical_failures")),
                )
                if self.environment.physics_dt != 1 / options.physics_hz:
                    raise RuntimeError("Validation environment has the wrong physics step")
            # Every checkpoint meets the same disturbances.
            self.environment._randomization.seed_disturbance(0)
            actor = self._load_actor(torch.load(path, map_location="cpu", weights_only=False))
            if self.control_grid:
                states = self._capture(actor)
            else:
                episodes = playback_episodes(
                    self.environment, actor, self.program, self.task, self.columns
                )
                states = [episode["states"] for episode in episodes]
        results = [self.metrics.score(state) for state in states]
        flags = [[bool(flag) for flag in flags] for flags, _ in results]
        return flags, [float(score) for _, score in results], time.monotonic() - started

    def _load_actor(self, payload):
        """Build the deployment actor once, then copy each candidate's frozen weights into it.

        A fresh actor pays a CPU weight initialization that the learner's default
        thread pool makes slow when several trainings share the host.
        """
        network = self.context["network"]
        if self.actor is None:
            self.actor = checkpoint_actor(network, payload)
            self.actor = self.actor.to(self.environment.device)
            return self.actor
        # Same weights as checkpoint_actor: Sequential(normalizer, export(base=actor)).
        weights = payload[payload.get("deployment_actor", "actor")]
        state = {f"1.base.{name}": value for name, value in weights.items()}
        if network["obs_normalization"]:
            state.update({f"0.{name}": value for name, value in payload["obs_normalizer"].items()})
        elif payload["obs_normalizer"]:
            raise ValueError("checkpoint normalization differs from FlashSAC deployment context")
        self.actor.load_state_dict(state, strict=True)
        if any(not torch.isfinite(value).all() for value in self.actor.state_dict().values()):
            raise ValueError("FlashSAC checkpoint contains non-finite actor parameters")
        return self.actor

    def _capture(self, actor):
        """Keep the state at each control step in GPU buffers and read it back once.

        The backend advances whole control periods. MJWarp keeps a diverged state
        non-finite, so the first non-finite control frame bounds the same scoring
        prefix as a per-substep check.
        """
        environment, frames = self.environment, self.program.frame_count
        parked = self.columns.get("parked")
        buffers = moving = None
        environment.set_autoreset(False)
        environment._validation_reference_start = 0
        with torch.inference_mode():
            # A reused playback environment needs a manual reset to clear the last
            # episode's terminal rows when autoreset is off.
            obs, _ = environment.reset()
            for frame in range(frames):
                if frame:
                    obs = environment.step(actor(obs["obs"])).obs
                    # The step's own post-physics read; the task leaves it published.
                    values = environment._reader.values
                else:
                    environment._reader.invalidate()
                    values = environment._reader.read()
                if parked is not None:
                    # A single-hand policy omits the other hand from its observation.
                    # Record that hand's actual motion under its constant parking targets.
                    state = environment._reader.generalized_state()
                    values = {
                        **values,
                        "robot_q": torch.cat((values["robot_q"], state["qpos"][:, parked[0]]), 1),
                        "robot_dq": torch.cat((values["robot_dq"], state["qvel"][:, parked[1]]), 1),
                    }
                if buffers is None:
                    moving = torch.stack([values[name].any() for name in VELOCITY_FIELDS]).any()
                    buffers = {
                        name: values[name].new_empty((frames, *values[name].shape))
                        for name in _CAPTURED
                    }
                for name in _CAPTURED:
                    buffers[name][frame].copy_(values[name])
        host = {name: buffer.cpu().numpy() for name, buffer in buffers.items()}
        moving = bool(moving)
        time = self.metrics.times
        columns, result = self.columns, []
        for world in range(environment.num_envs):
            state, count = task_states(
                time, host["robot_q"][:, world], host["object_root_pose"][:, world],
                host["object_q"][:, world], columns,
            )
            check_initial_state(state, moving, self.program, self.task, columns)
            result.append({key: value[:count] for key, value in state.items()})
        return result

    def on_checkpoint(self, iteration, path):
        if iteration not in self.iterations:
            return False
        if self.worker is None:
            self._record(iteration, path, *self.evaluate(path))
        else:
            self._collect(wait=False)
            # The budget's last checkpoint has no later iteration to poll for its verdict.
            wait = iteration == self.budget or (self.candidate and not self.pending)
            self.pending.append((iteration, path))
            self.connection.send(str(path))
            self._collect(wait=wait)
        return self.selection.delivered is not None

    def should_stop(self, iteration):
        """Poll the worker; training continued while it scored the checkpoint."""
        self._collect(wait=False)
        return self.selection.delivered is not None

    def _collect(self, *, wait):
        while self.pending and self.selection.delivered is None and (
            wait or self.connection.poll()
        ):
            result = self.connection.recv()
            if isinstance(result, BaseException):
                raise RuntimeError("FlashSAC validation worker failed") from result
            self._record(*self.pending.popleft(), *result)

    def _record(self, iteration, path, flags, aucs, elapsed):
        options = self.selection.options
        n = options.num_rollouts
        if len(flags) != n or len(aucs) != n:
            raise ValueError("Validation requires a result for every rollout")
        success = dict(zip(RATES, map(list, zip(*flags, strict=True)), strict=True))
        counts = {name: sum(values) for name, values in success.items()}
        auc = float(np.mean(aucs))
        candidate = Candidate(iteration, str(Path(path).resolve()), auc, min(counts.values()) / n)
        gain = self.selection.observe(candidate)
        self.candidate = options.may_stop_next(self.selection.history)
        scalars = {
            **{name: count / n for name, count in counts.items()},
            "auc10_all": auc,
            "best_auc10_all": self.selection.best.auc10_all,
            "auc_gain_pp": gain,
            "elapsed_s": elapsed,
        }
        row = {
            "task_id": self.task.task_id,
            "iteration": iteration,
            "checkpoint": candidate.checkpoint,
            "physics_hz": options.physics_hz,
            "disturbance": options.disturbance,
            "num_rollouts": n,
            "success_counts": counts,
            **scalars,
            "rollout_success": success,
            "rollout_auc10_all": aucs,
        }
        with self.log.open("a") as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
        report_milestone(candidate)
        if self.writer:
            for name, value in scalars.items():
                if value is not None:
                    self.writer.add_scalar(f"Validation/{name}", value, iteration)

    def close(self):
        if self.worker is not None:
            # A verdict past the trigger is not needed; the worker may be mid-rollout.
            self.worker.terminate()
            self.worker.join()
            self.connection.close()
        if self.writer:
            self.writer.close()
        if self.environment is not None:
            self.environment.close()
