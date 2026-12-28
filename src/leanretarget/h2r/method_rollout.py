"""Hand the deployed controller's rollout in its own training simulation to h2r-bench.

Next to its independent evaluation, the benchmark reports how a method does in the simulator it
trained in. This entry runs the checkpoint that `leanretarget eval` deploys in the RL tracking
task it was trained in (same simulator, physics step and solver settings) under the nominal
playback profile: from reference frame 0 with zero velocities, without reset sampling,
randomization, observation noise, assistance or autoreset. It records the generalized coordinates
after every physics step and writes them as an `h2r-method-rollout-v1` package, which the
benchmark imports and scores as `method-sim`. The verdict in the package is a training
diagnostic, not a metric.

Training validation (`tracking/training/validation.py`) scores the same playback with its own
physics step: it shares `playback_environment`, `state_columns`, `task_states` and
`check_initial_state` with the export.
"""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from h2r_io.method_rollout import CONDITIONS, state_names, write_method_rollout

from leanretarget.contracts.reference import joint_columns
from leanretarget.h2r import METHOD
from leanretarget.h2r.evaluation import export_controller, load_deployment, object_names
from leanretarget.h2r.input import load_task
from leanretarget.physics_retarget.tracking.registry import make_task

# The task's training terminations other than reaching the last reference frame.
FAILURES = (
    "object_deviation", "object_orientation", "object_joint", "table_contact",
    "fingertip_deviation", "wrist_deviation", "wrist_orientation", "non_finite_observation",
)
WORLDS = {"mjwarp": 10, "mujoco": 1}  # GPU MJWarp is not reproducible bit for bit
INITIAL_TOLERANCE = 1e-5  # single-precision simulator state against the double-precision start
# Task state recorded after every physics step, as the environment publishes it.
STATE_FIELDS = (
    "robot_q", "object_root_pose", "object_q", "robot_dq", "object_dq", "object_root_twist",
)
VELOCITY_FIELDS = ("robot_dq", "object_dq", "object_root_twist")


def state_columns(program, task):
    """Position of each package column (task names and order) in the program's order."""
    names, binding = state_names(task), task.object_binding
    joints_in_order = program.robot_joint_names + program.parked_joint_names
    if set(names["joint_names"]) != set(joints_in_order):
        raise ValueError("Task and controller robot joints differ")
    # The two scenes name bodies and joints differently; parts and joint keys are shared.
    root_parts, joint_keys = object_names(program)
    roots = {binding["parts"][part]: i for i, part in enumerate(root_parts)}
    joints = {key: name for name, key in joint_keys.items()}
    # robot_q is q-layout: seven columns per pose joint.
    units = program.robot_joint_units + program.parked_joint_units
    q_columns = dict(zip(joints_in_order, joint_columns(units)[0], strict=True))
    parked = {}
    if program.parked_joint_names:
        import mujoco

        from leanretarget.physics_retarget.tracking.terms.joint_layout import model_columns

        model = mujoco.MjModel.from_xml_path(str(program.scene_xml))
        parked["parked"] = model_columns(model, program.parked_joint_names)
    return {
        **parked,
        "robot": [
            column for name in names["joint_names"]
            for column in range(q_columns[name].start, q_columns[name].stop)
        ],
        "roots": [roots[binding["roots"][name]["body"]] for name in names["object_roots"]],
        "joints": [
            program.object_joint_names.index(joints[key]) for key in names["object_joints"]
        ],
    }


def rollout(environment, actor, steps, *, parked=None):
    """Run the whole reference once in every world, without resets.

    Returns:
        The task state after every physics step (worlds, 1 + steps * substeps, ...), whether
        any world starts with a velocity, and each failed world's first training termination
        as (control step, names).
    """
    snapshots = []

    def record(env):
        # Physics advanced since the packet of the last control step.
        env._reader.invalidate()
        values = env._reader.read()
        snapshot = {name: values[name].detach().cpu().clone() for name in STATE_FIELDS}
        if parked is not None:
            # A single-hand policy omits the other hand from its observation.
            # Record that hand's actual motion under its constant parking targets.
            state = env._reader.generalized_state()
            for name, key, indices in zip(
                ("robot_q", "robot_dq"), ("qpos", "qvel"), parked, strict=True
            ):
                extra = state[key][:, indices].detach().cpu()
                snapshot[name] = torch.cat((snapshot[name], extra), dim=1)
        snapshots.append(snapshot)

    failures = {}
    environment.set_autoreset(False)
    environment._validation_reference_start = 0
    with torch.inference_mode():
        # A reused playback environment needs a manual reset to clear the last
        # episode's terminal rows when autoreset is off.
        obs, _ = environment.reset()
        record(environment)
        environment.physics_step_observer = record
        try:
            for step in range(steps):
                state = environment.step(actor(obs["obs"]))
                obs = state.obs
                masks = state.info["tracking_reward"]["termination"]
                for world in range(environment.num_envs):
                    names = [name for name in FAILURES if masks[name][world]]
                    if names:
                        failures.setdefault(world, (step, names))
        finally:
            environment.physics_step_observer = None
    states = {
        name: torch.stack([snapshot[name] for snapshot in snapshots], dim=1).numpy()
        for name in STATE_FIELDS
    }
    # Every world starts from the evaluation's rest state, not only the first.
    moving = any(bool(states[name][:, 0].any()) for name in VELOCITY_FIELDS)
    return states, moving, failures


def check_initial_state(states, moving, program, task, columns):
    """The first state is the evaluation's: the proposed robot pose, objects at frame 0, at rest
    unless the sequence starts with the velocity of the demonstration."""
    start = task.initial_object_state
    roots = np.array(list(start["object_roots"].values())).reshape(-1, 7)
    roots[:, 3:] *= np.sign(np.sum(roots[:, 3:] * states["object_root_poses"][0][:, 3:], axis=1))[
        :, None
    ]
    robot_q = program.robot_q[0]
    if "parked" in columns:
        robot_q = np.concatenate((robot_q, program.parked_q))
    expected = {
        "robot_q": robot_q[columns["robot"]],  # as proposed to the evaluation
        "object_root_poses": roots,
        "object_q": np.array(list(start["object_joints"].values())),
    }
    for key, value in expected.items():
        if not np.allclose(states[key][0], value, rtol=0, atol=INITIAL_TOLERANCE):
            raise RuntimeError(f"The rollout does not start at the evaluation initial {key}")
    if moving and not program.demo_initial_velocity:
        raise RuntimeError("The rollout does not start at rest")


def playback_environment(
    context, backend, device, worlds, *, physics_hz=None, disturbance=None, failure_dir=None,
):
    """Nominal physics at the training step; validation may request another frequency and the
    held object disturbance of h2r-bench's seeds."""
    environment = make_task(
        context["task_spec"], sim_backend=backend, num_envs=worlds, device=device,
        env_cfg_override={
            # The training task's constraint capacity; contexts without one trained on the default.
            **context.get("backend_env_options", {}),
            "playback_physics_hz": physics_hz,
            "playback_disturbance": disturbance,
            "numerical_failure_dir": failure_dir,
            "mode": "playback_final", "observation_noise": False, "observation_lag": False,
            # A training failure is recorded once; the world keeps running to the task end.
            "continue_after_failure": True,
        },
    )
    try:
        if (environment._recovery is not None or environment._action_lag is not None
                or environment._randomization._reset_terms):
            raise RuntimeError("The playback task keeps training assistance or randomization")
        return environment
    except BaseException:
        environment.close()
        raise


def task_states(time, robot_q, object_root_pose, object_q, columns):
    """One world's recorded states (time first) under the task's names and order, and the
    length of their finite prefix: a world whose physics diverged stops at its last finite state."""
    states = {
        "time_s": time,
        "robot_q": robot_q.astype(float)[:, columns["robot"]],
        "object_root_poses": (
            object_root_pose.astype(float).reshape(len(time), -1, 7)[:, columns["roots"], :]
        ),
        "object_q": object_q.astype(float)[:, columns["joints"]],
    }
    finite = np.isfinite(
        np.concatenate(
            [value.reshape(len(time), -1) for key, value in states.items() if key != "time_s"],
            axis=1,
        )
    ).all(axis=1)
    return states, len(time) if finite.all() else int(finite.argmin())


def playback_episodes(environment, actor, program, task, columns):
    """Record the entire reference and keep each world's finite prefix in task order."""
    states, moving, failures = rollout(
        environment, actor, program.frame_count - 1, parked=columns.get("parked")
    )
    time = np.arange(states["robot_q"].shape[1]) * environment.physics_dt
    episodes = []
    for world in range(environment.num_envs):
        state, count = task_states(
            time, states["robot_q"][world], states["object_root_pose"][world],
            states["object_q"][world], columns,
        )
        check_initial_state(state, moving, program, task, columns)
        diverged = count < len(time)
        step, names = failures.get(world, (None, []))
        episodes.append({
            "states": {key: value[:count] for key, value in state.items()},
            "verdict": {
                "success": step is None and not diverged,
                "reason": "+".join(names) + (" then non_finite_state" if diverged else "") or None,
                "ended_at_s": float(time[count - 1]) if diverged else None,
                "metrics": {
                    "completion_fraction": 1.0 if step is None else step / (program.frame_count - 1)
                },
            },
        })
    return episodes


def export(context_path, checkpoint, task_path, output, *, training_seed, device="cuda:0"):
    """Write `<output>/method-rollout` for one deployed checkpoint; `output` must not exist.

    Raises:
        ValueError: The controller is not a deployable RL tracking controller of this task.
        RuntimeError: The task cannot run under the declared conditions.
    """
    output, task = Path(output).resolve(), load_task(task_path)
    # The same controller and clock as the evaluation, which this rollout stands next to.
    context, program, binding = load_deployment(context_path)
    if binding["task_id"] != task.task_id:
        raise ValueError("The controller was prepared for another task")
    if not np.isclose(program.timestamps[-1], task.duration_s, rtol=0, atol=1e-10):
        raise ValueError("Deployment reference does not cover the task duration")
    columns = state_columns(program, task)
    output.mkdir(parents=True)
    controller = export_controller(checkpoint, context, output)
    backend = context["compatibility"]["extras"]["sim_backend"]
    environment = playback_environment(context, backend, device, WORLDS[backend])
    try:
        actor = torch.jit.load(controller["actor"], map_location=environment.device).eval()
        episodes = playback_episodes(environment, actor, program, task, columns)
    finally:
        environment.close()
    return write_method_rollout(
        output / "method-rollout",
        task,
        method=METHOD,
        controller=controller,  # as reported to the evaluation
        training_seed=training_seed,
        simulator={
            "name": backend,
            "version": version("mujoco-warp" if backend == "mjwarp" else "mujoco"),
            "physics_dt_s": program.sim_dt,
            "control_dt_s": 1 / program.task_fps,
            "device": str(environment.device),
            "deterministic": backend == "mujoco",
        },
        # The only conditions the benchmark accepts: `playback_environment` switches the
        # training recipe off and `check_initial_state` checks the start.
        conditions=CONDITIONS,
        criteria=(
            "Training full-sequence success of the RL tracking task: the last reference frame "
            "is reached without a training termination (mean object keypoint error over "
            f"{program.root_drop_limit_m:g} m, part orientation error over "
            f"{program.object_orientation_threshold_deg:g} deg, object joint error over "
            f"{program.object_joint_threshold_deg:g} deg, fingertip-table force over "
            f"{program.table_contact_force_threshold_n:g} N, or a non-finite state); "
            "the rollout itself continues after a termination."
        ),
        episodes=episodes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("context", "checkpoint", "task", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(export(args.context, args.checkpoint, args.task, args.output,
                 training_seed=args.training_seed, device=args.device))


if __name__ == "__main__":
    main()
