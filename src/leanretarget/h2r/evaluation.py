"""Run a trained controller in the simulation of h2r-bench over the `h2r-evaluation-v2` protocol."""

import argparse
import hashlib
import json
import math
import socket
import struct
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from h2r_io import client
from h2r_io.robot import joint_layout

from leanretarget.artifacts import load_robot_kinematic_reference_artifact
from leanretarget.contracts.reference import POSE_UNIT, joint_columns
from leanretarget.h2r import METHOD
from leanretarget.h2r.input import h2r_binding
from leanretarget.physics_retarget.tracking.controller import TrackingController
from leanretarget.physics_retarget.tracking.deployment import read_context
from leanretarget.physics_retarget.tracking.task_spec import load_task_program

# The reference starts at the task's first frame; the evaluation starts the objects there too.
# The check reads the first observation, which sim-dr perturbs (1 mm / 10 mrad per axis), so the
# tolerance only rejects a different task or reference, not observation noise.
INITIAL_OBJECT_POSITION_TOLERANCE_M = 5e-3
INITIAL_OBJECT_ANGLE_TOLERANCE_RAD = 5e-2


def load_deployment(context_path):
    """A deployed controller's context, its task program and the binding of the task it tracks."""
    context = read_context(Path(context_path))
    program = load_task_program(context["task_spec"])
    if program.demo_initial_velocity:
        raise ValueError(
            "h2r-bench starts every sequence at rest; it cannot evaluate a controller that was "
            "trained with initial_velocity=demo"
        )
    reference = load_robot_kinematic_reference_artifact(Path(context["reference_path"]))
    return context, program, h2r_binding(reference.source.postprocessed.demo)


def export_controller(checkpoint, context, output):
    """Export the checkpoint's actor into ``output``; the record is what h2r-bench is told."""
    from leanretarget.physics_retarget.tracking.deployment import export_checkpoint

    selected = export_checkpoint(Path(checkpoint), context, output)
    return {**selected, "sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()}


def object_names(program):
    """The names the method's scene shares with the task: the part of each object root, in the
    program's root order, and the task's key of each object joint."""
    objects = json.loads(program.scene_manifest.read_text())["objects"].values()
    part = {item["root_body"]: item["root_part"] for item in objects}
    keys = {name: key for item in objects for key, name in item["joints"].items()}
    return [part[body] for body in program.object_root_bodies], keys


class Connection:
    """Request/response over the benchmark's local socket."""

    def __init__(self, path, timeout):
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.settimeout(timeout)
        self.socket.connect(str(path))

    def _receive(self, count):
        data = bytearray(count)
        view, filled = memoryview(data), 0
        while filled < count:
            received = self.socket.recv_into(view[filled:])
            if not received:
                raise EOFError("Connection closed by the peer")
            filled += received
        return data

    def read(self):
        # The benchmark's framing (client.receive) decoded without its per-number hooks,
        # which dominate the decoding of a frame; the evaluator sends finite JSON.
        size, = struct.unpack("!I", self._receive(4))
        message = json.loads(self._receive(size))
        if message["type"] == "error":
            raise ValueError(f"h2r rejected request: {message['message']}")
        return message

    def request(self, value):
        client.send(self.socket, value)
        return self.read()

    def close(self):
        self.socket.close()


class H2rStateAdapter:
    """Map named evaluation state to the existing method observation terms."""

    def __init__(self, hello, program):
        self.program = program
        names = hello["joint_names"]
        # The controller drives the task's hands; a parked hand gets constant targets.
        if set(names) != set(program.robot_joint_names) | set(program.parked_joint_names):
            raise ValueError("h2r and controller robot joints differ")
        units = dict(zip(names, hello["joint_units"], strict=True))
        if [units[name] for name in program.robot_joint_names] != list(
            program.robot_joint_units
        ) or [units[name] for name in program.parked_joint_names] != list(
            program.parked_joint_units
        ):
            raise ValueError("h2r and controller joint units differ")
        # robot_q is q-layout: seven columns per pose joint, in h2r's joint order.
        layout = joint_layout({"joint_names": names, "joint_units": hello["joint_units"]})
        self.columns = [
            column for name in program.robot_joint_names
            for column in range(layout[name][0].start, layout[name][0].stop)
        ]
        # Position-actuated joints carry h2r's control range and limit flag.
        self.scalar = [
            names.index(name) for name, unit in zip(
                program.robot_joint_names, program.robot_joint_units, strict=True
            ) if unit != POSE_UNIT
        ]
        # Root bodies come from the part map, which also covers fixed roots.
        root_parts, joint_keys = object_names(program)
        self.roots = [hello["object"]["parts"][part] for part in root_parts]
        task_joints = list(hello["object"]["joints"])
        self.object_columns = [
            task_joints.index(joint_keys[name]) for name in program.object_joint_names
        ]
        required = set(self.roots)
        if not required <= set(hello["observation"]["bodies"]):
            raise ValueError("h2r lacks required physical body frames")
        if hello["observation"]["quaternion"] != "wxyz":
            raise ValueError("Unsupported h2r quaternion convention")
        self.required_bodies = sorted(required)

    def read(self, frame):
        """One float32 row per field; several object roots keep a root axis."""
        def row(value):
            return np.asarray(value, dtype=np.float32).reshape(1, -1)

        root = np.stack([row(frame["bodies"][name]) for name in self.roots], axis=1)
        if len(self.roots) == 1:
            root = root[:, 0]
        return {
            "object_pos": root[..., :3], "object_quat": root[..., 3:7],
            "object_joint": row(np.asarray(frame["object_q"])[self.object_columns]),
            "robot_q": row(np.asarray(frame["robot_q"])[self.columns]),
        }


def _named_targets(program, row):
    """A q-layout row as h2r's named targets: a number per joint, a unit-quaternion pose list.

    A parked hand's joints take their constant parking targets.
    """
    targets = {}
    rows = [(program.robot_joint_names, program.robot_joint_units, row)]
    if program.parked_joint_names:
        rows.append((program.parked_joint_names, program.parked_joint_units, program.parked_q))
    for names, units, q in rows:
        values, column = np.asarray(q, dtype=float).tolist(), 0
        for name, unit in zip(names, units, strict=True):
            if unit == POSE_UNIT:
                pose = values[column:column + 7]
                norm = math.sqrt(sum(value * value for value in pose[3:]))
                targets[name] = pose[:3] + [value / norm for value in pose[3:]]
                column += 7
            else:
                targets[name] = values[column]
                column += 1
    return targets


def _ctrl_range(hello, program, adapter):
    """Control bounds in the controller's q layout; a pose target is unbounded."""
    bounds = np.tile([-np.inf, np.inf], (len(adapter.columns), 1))
    scalar_columns = [
        column.start for column, unit in zip(
            joint_columns(program.robot_joint_units)[0], program.robot_joint_units, strict=True
        ) if unit != POSE_UNIT
    ]
    bounds[scalar_columns] = np.asarray([hello["ctrl_range"][i] for i in adapter.scalar])
    return bounds


def _initial_object_error(program, state):
    """Largest distance of the evaluation's initial object state from the reference's frame 0."""
    position = np.asarray(state["object_pos"], dtype=float).reshape(-1, 3)
    rotation = np.asarray(state["object_quat"], dtype=float).reshape(-1, 4)
    reference = np.asarray(program.object_root_pose[0], dtype=float).reshape(-1, 7)
    # Chord form of the rotation angle: accurate for the float32 states received here.
    sign = np.sign(np.sum(rotation * reference[:, 3:], axis=1, keepdims=True))
    chord = np.linalg.norm(rotation - sign * reference[:, 3:], axis=1)
    joints = np.asarray(state["object_joint"], dtype=float).reshape(-1)
    angles = [
        *(4 * np.arcsin(np.clip(chord / 2, 0, 1))),
        *np.abs(joints - np.asarray(program.object_q[0]).reshape(-1)),
    ]
    return float(np.linalg.norm(position - reference[:, :3], axis=1).max()), float(max(angles))


def evaluate(socket_path, context_path, checkpoint, output, *, timeout_s=120.0, step_log=False):
    """Run deterministic checkpoint inference for each seed, with independent histories.

    ``step_log`` writes every step's observation and action to ``controller.jsonl``; it
    adds to the control time the evaluation measures and is off by default.
    """
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    context, program, binding = load_deployment(context_path)
    controller = export_controller(checkpoint, context, output)
    connection = Connection(socket_path, timeout_s)
    try:
        hello = connection.read()
        if hello["type"] != "hello" or hello["protocol"] != client.PROTOCOL:
            raise ValueError(
                f"Unsupported evaluation protocol {hello.get('protocol')!r}; "
                f"this client speaks {client.PROTOCOL}"
            )
        if hello["task_id"] != binding["task_id"]:
            raise ValueError(
                f"The controller was prepared for task {binding['task_id']}, "
                f"the evaluation runs task {hello['task_id']}"
            )
        # The deployment keeps its own period; the evaluation's physics step is hello["dt_s"].
        period = 1 / program.task_fps
        ticks = client.control_ticks(hello, period)
        duration = hello["dt_s"] * hello["end_tick"]
        if (not np.isclose(program.timestamps[0], 0, rtol=0, atol=1e-10)
                or not np.isclose(program.timestamps[-1], duration, rtol=0, atol=1e-10)):
            raise ValueError("Deployment reference does not cover the benchmark clock")
        adapter = H2rStateAdapter(hello, program)
        limits = np.asarray(hello["ctrl_limited"])[adapter.scalar]
        if not np.all(limits == limits[0]):
            raise ValueError("Controller requires a uniform position-target limit mode")
        initial = _named_targets(program, program.robot_q[0])
        request = client.start_request(
            hello,
            method=METHOD,
            controller=controller,
            initial_robot={episode["episode_id"]: initial for episode in hello["episodes"]},
            control_dt_s=period,
            bodies=adapter.required_bodies,
            contacts=False,
        )
        response = connection.request(request)
        controllers, initial_object_error = {}, {}
        for episode, frame in zip(hello["episodes"], response["episodes"], strict=True):
            if episode["episode_id"] != frame["episode_id"]:
                raise ValueError("Evaluation episode order changed")
            if not frame["done"]:
                state = adapter.read(frame)
                distance, angle = _initial_object_error(program, state)
                initial_object_error[frame["episode_id"]] = {
                    "position_m": distance, "angle_rad": angle,
                }
                if (distance > INITIAL_OBJECT_POSITION_TOLERANCE_M
                        or angle > INITIAL_OBJECT_ANGLE_TOLERANCE_RAD):
                    raise ValueError(
                        "The evaluation's initial object state differs from the method reference's "
                        f"first frame by {distance:g} m / {angle:g} rad"
                    )
                controllers[frame["episode_id"]] = TrackingController(
                    program, context, Path(controller["actor"]),
                    _ctrl_range(hello, program, adapter), bool(limits[0]),
                    state, seed=episode["controller_seed"],
                )
        if controllers and all(c._fast is not None for c in controllers.values()):
            # The NumPy step leaves Torch only a small one-row actor, which thread handoff
            # slows down on many-core machines. The buffer path is faster with threads.
            import torch

            torch.set_num_threads(1)
        (output / "binding.json").write_text(
            json.dumps({"hello": hello, "start": request, "control_ticks": ticks,
                        "initial_object_error": initial_object_error}, indent=2) + "\n"
        )
        log = (output / "controller.jsonl").open("x") if step_log else None
        while not response["done"]:
            commands = {}
            for frame in response["episodes"]:
                if frame["done"]:
                    continue
                identity, tick = frame["episode_id"], frame["tick"]
                if tick % ticks:
                    raise ValueError("Unexpected control event tick")
                index = tick // ticks
                controller = controllers[identity]
                if index:
                    controller.update(adapter.read(frame), index - 1)
                try:
                    raw, bounded, _, joints = controller.action(index)
                    targets = _named_targets(program, joints[0])
                    diagnostic = None if log is None else {
                        "raw_action": raw.tolist(),
                        "bounded_action": bounded.tolist(),
                        "observation": controller.last_observation[0].tolist(),
                    }
                except (ValueError, RuntimeError) as error:
                    # Invalid control ends this seed in bench; remaining seeds still execute.
                    targets, diagnostic = {}, {"error": str(error)}
                    print(f"{identity} tick {tick}: {error}", file=sys.stderr, flush=True)
                commands[identity] = {"tick": tick, "joint_targets": targets}
                if log is not None:
                    log.write(
                        json.dumps(
                            {"episode_id": identity, "tick": tick, **diagnostic}, allow_nan=False
                        )
                        + "\n"
                    )
            if log is not None:
                log.flush()
            response = connection.request({"type": "step", "commands": commands})
        if log is not None:
            log.close()
        (output / "result.json").write_text(json.dumps(response, indent=2) + "\n")
        return response
    finally:
        connection.close()


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--step-log", action="store_true",
                        help="write every step's observation and action to controller.jsonl")
    args = parser.parse_args(argv)
    print(json.dumps(evaluate(args.socket, args.context, args.checkpoint, args.output,
                             timeout_s=args.timeout_s, step_log=args.step_log), indent=2))


if __name__ == "__main__":
    main()
