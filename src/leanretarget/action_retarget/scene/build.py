"""Materialize the action problem: object DOFs become reference-driven mocap bodies."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from copy import deepcopy
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from leanretarget.action_retarget.layout import Layout
from leanretarget.action_retarget.problem import ActionProblem

if TYPE_CHECKING:
    from leanretarget.scene.articulated_scene import ArticulatedScene


def materialize_action_problem(
    source: ArticulatedScene,
    *,
    joint_position_scales: np.ndarray | None = None,
    tracking_scales: np.ndarray | None = None,
    velocity_scales: np.ndarray | None = None,
) -> ActionProblem:
    """Share scene assets, but remove all dynamic object DOFs and contacts for this stage.

    Root translation/rotation and object joints are interpolated before FK, so
    the articulated geometry remains consistent between reference frames.
    """
    part_body_ids = np.concatenate([obj.part_body_ids for obj in source.objects.values()])
    part_names = tuple(
        f"{instance_id}/{name}" if len(source.objects) > 1 else name
        for instance_id, obj in source.objects.items()
        for name in obj.part_names
    )
    data = mujoco.MjData(source.model)
    poses = []
    velocity = np.empty(source.model.nv)
    dt = source.model.opt.timestep
    for frame, steps in enumerate(source.control_steps):
        mujoco.mj_differentiatePos(
            source.model,
            velocity,
            steps * dt,
            source.qpos_ref[frame],
            source.qpos_ref[frame + 1],
        )
        for substep in range(steps):
            data.qpos[:] = source.qpos_ref[frame]
            mujoco.mj_integratePos(source.model, data.qpos, velocity, substep * dt)
            mujoco.mj_kinematics(source.model, data)
            poses.append(
                np.concatenate(
                    (data.xpos[part_body_ids], data.xquat[part_body_ids]),
                    axis=1,
                )
            )
    data.qpos[:] = source.qpos_ref[-1]
    mujoco.mj_kinematics(source.model, data)
    poses.append(
        np.concatenate(
            (data.xpos[part_body_ids], data.xquat[part_body_ids]),
            axis=1,
        )
    )
    part_pose = np.asarray(poses)

    tree = ET.parse(source.scene_xml)
    root = tree.getroot()
    world = root.find("worldbody")
    part_bodies = []
    for index, body_id in enumerate(part_body_ids):
        name = source.model.body(int(body_id)).name
        body = deepcopy(world.find(f".//body[@name='{name}']"))
        # Each part keeps its local geometry, now under a world-space mocap body.
        for child in list(body):
            if child.tag in {"body", "joint", "freejoint", "inertial"}:
                body.remove(child)
        body.attrib.clear()
        body.set("name", name)
        body.set("mocap", "true")
        body.set("pos", " ".join(map(str, part_pose[0, index, :3])))
        body.set("quat", " ".join(map(str, part_pose[0, index, 3:])))
        part_bodies.append(body)
    for obj in source.objects.values():
        world.remove(world.find(f"body[@name='{obj.body_name}']"))
    world.extend(part_bodies)
    # Source keyframes contain the removed object DOFs; the constraints are all between objects.
    for name in ("keyframe", "equality"):
        element = root.find(name)
        if element is not None:
            root.remove(element)
    option = root.find("option")
    option.set("timestep", str(dt))
    flag = option.find("flag")
    if flag is None:
        flag = ET.SubElement(option, "flag")
    flag.set("contact", "disable")
    scene_xml = source.scene_xml.with_name("action_scene.xml")
    tree.write(scene_xml, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(scene_xml))

    names = source.action_joint_names
    layout = Layout(model, getattr(source, "pose_servos", {}))
    qi, vi = _columns(model, names)
    old_qi, old_vi = _columns(source.model, names)
    if not np.array_equal(qi, np.arange(model.nq)) or len(vi) != model.nv:
        raise ValueError("action scene must contain only robot joints, in action order")
    qref = np.empty((len(source.qpos_ref), model.nq))
    vref = np.empty((len(source.qvel_ref), model.nv))
    qref[:, qi] = source.qpos_ref[:, old_qi]
    vref[:, vi] = source.qvel_ref[:, old_vi]
    bundle = source.bundle
    parked = bundle.parked_joint_names() if bundle.parked_components else ()
    ranges = planning_ranges(model, names, source.action_ranges, parked, source.ctrl_ref)
    tracked = [name for name in source.component_indices if name not in bundle.parked_components]
    semantics = bundle.scene_representation.semantics
    return ActionProblem(
        model=model,
        scene_xml=scene_xml,
        timestamps=source.bundle.task_timestamps[0]
        + np.r_[0, np.cumsum(source.control_steps)] * dt,
        reference_q=qref,
        reference_dq=vref,
        nominal_controls=source.ctrl_ref[:-1],
        control_substeps=source.control_steps,
        component_indices=tuple(
            _columns(model, c.joint_names)[1]
            for name, c in source.component_indices.items()
            if name not in bundle.parked_components
        ),
        action_names=source.action_names,
        action_units=source.action_units,
        action_ranges=ranges,
        part_names=part_names,
        part_pose=part_pose,
        action_joint_names=names,
        joint_position_scales=None
        if joint_position_scales is None
        else np.asarray(joint_position_scales),
        layout=layout,
        parked_joint_names=parked,
        tracking_scales=None if tracking_scales is None else np.asarray(tracking_scales),
        velocity_scales=None if velocity_scales is None else np.asarray(velocity_scales),
        finger_dofs=_finger_dofs(model, semantics),
        wrist_frames=tuple(_wrist_frame(model, semantics["rl_wrist_pose"][n]) for n in tracked),
        fingertip_points=tuple(
            _fingertips(model, semantics.get("mano21_tracking_frames", {}).get(n, {}))
            for n in tracked
            if semantics.get("mano21_tracking_frames", {}).get(n)
        ),
    )


def _finger_dofs(model, semantics):
    """Mask of the DOFs of every hand's finger joints (``joint_groups.<side>.hand``)."""
    mask = np.zeros(model.nv, dtype=bool)
    names = [
        joint for group in semantics["joint_groups"].values() for joint in group["hand"]
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint) >= 0
    ]
    mask[_columns(model, names)[1]] = True
    return mask


def _wrist_frame(model, frame):
    """(body id, xyz, wxyz) of a wrist tracking frame in its body."""
    pose = frame["tracking_pose"]
    return (
        model.body(frame["tracking_body"]).id,
        np.asarray(pose["xyz"], dtype=np.float64),
        np.asarray(pose["wxyz"], dtype=np.float64),
    )


def _fingertips(model, frames):
    """(body ids, xyz in each body) of the five ``*_tip`` tracking points of a hand."""
    tips = [frames[key] for key in sorted(frames) if key.endswith("_tip")]
    return (
        np.array([model.body(tip["body"]).id for tip in tips]),
        np.array([tip["xyz"] for tip in tips], dtype=np.float64),
    )


def _columns(model, joint_names):
    """qpos and dof columns of named joints, in their order."""
    q, v = [], []
    for name in joint_names:
        joint = model.joint(name)
        free = joint.type[0] == mujoco.mjtJoint.mjJNT_FREE
        q.extend(range(joint.qposadr[0], joint.qposadr[0] + (7 if free else 1)))
        v.extend(range(joint.dofadr[0], joint.dofadr[0] + (6 if free else 1)))
    return np.array(q, dtype=np.intp), np.array(v, dtype=np.intp)


def planning_ranges(model, names, joint_ranges, parked, reference_controls):
    """Expand joint bounds to control columns and pin parked controls to their reference."""
    widths = [7 if model.joint(n).type[0] == mujoco.mjtJoint.mjJNT_FREE else 1 for n in names]
    ranges = np.repeat(joint_ranges, widths, axis=0)
    if parked:
        held, _ = _columns(model, parked)
        controls = reference_controls[:, held]
        if np.ptp(controls, axis=0).max() != 0:
            raise ValueError("a parked hand needs constant reference controls")
        ranges[held] = controls[0, :, None]
    return ranges
