"""Build the robot configuration from the task's robot package and the settings of conf/robot."""

import os
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from leanretarget.h2r.input import load_task
from leanretarget.kinematic_retarget.robot_assets import (
    URDF_FORMATS,
    absent_hand_joint_names,
    is_grouped_scale,
)


def _without(value, names):
    """Drop every mapping entry keyed by one of `names`, at any depth."""
    if isinstance(value, dict):
        return {key: _without(item, names) for key, item in value.items() if key not in names}
    if isinstance(value, list):
        return [_without(item, names) for item in value]
    return value


def _restrict_to_hands(config, hands, semantics):
    """Keep the calibration of the hands in the robot package.

    One config per hand model holds both hands. Entries of an absent hand are keyed by its
    side, its component name, or its joint/body names.
    """
    components = config["components"]
    absent = {name for name, component in components.items() if component["hand_side"] not in hands}
    omit = absent_hand_joint_names(components, absent, semantics["joint_names"])
    absent_keys = absent | {components[name]["hand_side"] for name in absent}
    # Scale maps contain joint names, even if a mistyped key happens to be "left" or "right".
    config = {
        name: deepcopy(value) if name in {"joint_scales", "normalization"}
        else _without(value, absent_keys)
        for name, value in config.items()
    }
    scales = config.get("joint_scales", {})
    named = [
        spec if use == "rl_action_residual" and not is_grouped_scale(spec)
        else spec.get("joint_overrides", {})
        for use, spec in scales.items()
    ]
    ik = scales.get("kinematic_retarget", {})
    for use in (
        "sequential_velocity", "full_traj_velocity", "full_traj_acceleration", "full_traj_step",
    ):
        named.append(ik.get(use, {}).get("joint_overrides", {}))
    named.append(config.get("normalization", {}).get("joint_scale", {}).get("joint_overrides", {}))
    for entries in named:
        for name in entries.keys() & omit:
            del entries[name]
    bodies = set(semantics["body_names"])
    for representation in config["representations"].values():
        method = representation["semantics"]
        if "fingertip_contact_bodies" in method:
            method["fingertip_contact_bodies"] = {
                tip: body for tip, body in method["fingertip_contact_bodies"].items()
                if tip in bodies
            }
    return config


def resolve_robot(configuration):
    """Bind a per-hand-model method config to the robot package of one h2r task."""
    config = deepcopy(dict(configuration))
    source = config.pop("source")
    if not source.get("task"):
        raise ValueError(
            "Set robot.source.task or LEANRETARGET_H2R_TASK to an h2r task directory"
        )
    task = load_task(source["task"])
    robot = task.robot
    if source.get("robot_id", robot.robot_id) != robot.robot_id:
        raise ValueError("The h2r robot package changed since the reference was built")
    if robot.name != config["name"]:  # A method config carries the name of its h2r robot.
        raise ValueError(
            f"Robot config {config['name']!r} does not describe the task robot {robot.name!r}"
        )
    root, semantics = robot.path, robot.semantics
    if config.get("joint_scales") is None:
        config.pop("joint_scales", None)
    config = _restrict_to_hands(config, set(robot.hands), semantics)
    mjcf = robot.mjcf

    names = semantics["joint_names"]
    units = dict(zip(names, semantics["joint_units"], strict=True))
    components = config["components"]
    if {c["hand_side"] for c in components.values()} != set(robot.hands):
        raise ValueError(
            f"Robot config {config['name']!r} lacks a component for hands {sorted(robot.hands)}"
        )
    bimanual = len(components) == 2
    joint_groups = {}
    shared = {
        role: list(group["joints"]) for role, group in semantics.get("joint_groups", {}).items()
        if group["joints"]
    }
    # Reference components partition the serialized joint columns. Shared joints
    # are stored once; their kinematic ownership is the base/body group below.
    shared_names = {joint for group in shared.values() for joint in group}
    native_wrists = {}
    for name, component in components.items():
        hand = semantics["hands"][component["hand_side"]]
        frame = hand["wrist_frame_in_body"]
        native_wrists[name] = {
            "tracking_body": hand["wrist_body"],
            "tracking_pose": {"xyz": frame[:3], "wxyz": frame[3:]},
        }
        component.setdefault("wrist_site", hand["wrist_body"])
        arm, fingers = hand["arm"]["joints"], hand["fingers"]["joints"]
        joint_groups[component["hand_side"]] = {"arm": arm, "hand": fingers}
        selected = {*arm, *fingers}
        if name == min(components):
            selected.update(shared_names)
        component["joint_names"] = [n for n in names if n in selected]
        component["joint_units"] = [units[n] for n in component["joint_names"]]
        # Open poses are method choices, stored by name rather than model order.
        pose = component.get("open_joint_positions")
        if isinstance(pose, dict):
            if set(pose) - set(component["joint_names"]):
                raise ValueError("Open pose contains unknown h2r robot joints")
            component["open_joint_positions"] = [pose.get(n) for n in component["joint_names"]]
    config["embodiment"] = "bimanual" if bimanual else next(iter(components))
    config["legacy_representation"] = "mjcf"
    common = dict(
        frame="robot_base",
        tracking_frame_type="body",
        length_unit="m",
        angle_unit="rad",
        quaternion_convention="wxyz",
        joint_names=names,
        joint_groups=joint_groups,
        link_names=semantics["body_names"],
    )
    for kind, representation in config["representations"].items():
        method = representation["semantics"]
        tracking_key = "rl_wrist_pose" if kind == "mjcf" else "wrist_tracking"
        tracking_frames = method.setdefault(tracking_key, {})
        for name, native in native_wrists.items():
            tracking_frames.setdefault(name, native)
        for name, frames in method.get("mano21_tracking_frames", {}).items():
            if frames.get("wrist") == "from_wrist_calibration":
                component = components[name]
                frames["wrist"] = _mano_wrist_point(component, tracking_frames[name])
        method.update(deepcopy(common))
        if shared:
            method["shared_joint_groups"] = deepcopy(shared)
        # Every model holds the canonical joints, with the wrist reached through the arm joints.
        method["model_joint_names"] = {name: c["joint_names"] for name, c in components.items()}
        method.setdefault("wrist_tracking", native_wrists)
        method["arm_ik"] = {
            name: {"joint_names": joint_groups[c["hand_side"]]["arm"]}
            for name, c in components.items()
        }
        representation.update(
            package="h2r_robot_package",
            asset_directory=".",
            version=robot.robot_id,
            format=kind,
        )
        if kind == "mjcf":
            representation["file"] = mjcf.relative_to(root).as_posix()
            if semantics.get("pose_servos"):
                # Gains of the servo that drives each pose joint, as the evaluation applies it.
                method["pose_servos"] = deepcopy(semantics["pose_servos"])
        elif kind in URDF_FORMATS:
            primary_entry = "bimanual" if bimanual else next(iter(components))
            by_side = {c["hand_side"]: name for name, c in components.items()}
            paths = {primary_entry: robot.urdf}
            paths.update({by_side[side]: path for side, path in robot.hand_urdfs.items()})
            representation.pop("file", None)
            representation["entries"] = {
                key: path.relative_to(root).as_posix() for key, path in paths.items()
            }
        else:
            raise ValueError(f"Unsupported h2r robot representation: {kind}")
    # The package is recorded relative to the task so the source stays machine-portable.
    package = os.path.relpath(root, task.path)
    return config, {"task": str(source["task"]), "robot_id": robot.robot_id, "package": package}


def _mano_wrist_point(component, tracking):
    """Express the MANO origin in the tracking body via the calibrated wrist frame."""
    rotation = Rotation.from_quat(component["wrist_orientation_offset_wxyz"], scalar_first=True)
    in_wrist = rotation.apply(-np.asarray(component["wrist_position_offset_xyz"]), inverse=True)
    pose = tracking["tracking_pose"]
    in_body = Rotation.from_quat(pose["wxyz"], scalar_first=True).apply(in_wrist) + pose["xyz"]
    return {"body": tracking["tracking_body"], "xyz": in_body.tolist()}
