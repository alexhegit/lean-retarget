"""Meshes and poses of the geoms of a MuJoCo model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from unisim.visualization.mujoco_geom import geom_mesh

from leanretarget.contracts import RobotAssetSpec, RobotComponentTrajectory
from leanretarget.contracts.reference import joint_columns
from leanretarget.visualization.scene import Color, RigidMesh


@dataclass(frozen=True, kw_only=True)
class RobotMesh(RigidMesh):
    """A geom of a robot with the component and the link that it belongs to."""

    component_name: str
    link_name: str


def geom_poses(
    model: Any, qpos: np.ndarray, geoms: Sequence[int], mocap: np.ndarray | None = None
) -> np.ndarray:
    """World poses (geoms, T, 7) for saved states; ``mocap`` holds (T, nmocap, 7)."""
    data = mujoco.MjData(model)
    positions = np.empty((len(qpos), len(geoms), 3))
    rotations = np.empty((len(qpos), len(geoms), 9))
    for frame, state in enumerate(qpos):
        data.qpos[:] = state
        if mocap is not None:
            data.mocap_pos[:], data.mocap_quat[:] = mocap[frame, :, :3], mocap[frame, :, 3:]
        mujoco.mj_kinematics(model, data)
        positions[frame], rotations[frame] = data.geom_xpos[geoms], data.geom_xmat[geoms]
    quaternions = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat(scalar_first=True)
    poses = np.concatenate((positions, quaternions.reshape(len(qpos), len(geoms), 4)), axis=-1)
    return poses.swapaxes(0, 1)


def geom_color(model: Any, geom: int) -> Color:
    material = int(model.geom_matid[geom])
    rgba = model.geom_rgba[geom] if material < 0 else model.mat_rgba[material]
    red, green, blue = (round(255 * float(value)) for value in rgba[:3])
    return red, green, blue


def component_qpos(
    model: Any, components: Mapping[str, RobotComponentTrajectory], frames: int
) -> np.ndarray:
    """The generalized coordinates of a model for the trajectories of its robot."""
    qpos = np.tile(model.qpos0, (frames, 1))
    for component in components.values():
        columns, _ = joint_columns(component.joint_units)
        for name, column in zip(component.joint_names, columns, strict=True):
            start = model.joint(name).qposadr[0]
            qpos[:, start : start + column.stop - column.start] = component.q[:, column]
    return qpos


def robot_meshes(
    robot: RobotAssetSpec,
    components: Mapping[str, RobotComponentTrajectory],
    *,
    collision: bool = False,
) -> tuple[RobotMesh, ...]:
    """The visual or the collision geoms of a robot along the trajectories of its components."""
    model = mujoco.MjModel.from_xml_path(str(robot.resolve_representation("mjcf").model_path))
    owners = geom_owners(model, robot, collision=collision)
    if not owners:
        raise ValueError("the robot model has nothing to show")
    frames = len(next(iter(components.values())).q)
    poses = geom_poses(model, component_qpos(model, components, frames), list(owners))
    meshes = []
    for (geom, component), track in zip(owners.items(), poses, strict=True):
        vertices, faces = geom_mesh(model, geom)
        name = model.geom(geom).name or f"geom_{geom}"
        meshes.append(RobotMesh(
            name=f"/robot/{component}/{name.replace('/', '_')}",
            component_name=component, link_name=model.body(model.geom_bodyid[geom]).name,
            color=geom_color(model, geom), vertices=vertices, faces=faces, poses=track,
        ))
    return tuple(meshes)


def geom_owners(model: Any, robot: RobotAssetSpec, *, collision: bool = False) -> dict[int, str]:
    """The component of every visual or collision geom of the robot."""
    joints = {
        model.joint(name).id: component
        for component, spec in robot.components.items() for name in spec.joint_names
    }
    # A torso moves both arms, but its joints are stored in one component.
    groups = robot.resolve_representation("mjcf").semantics.get("shared_joint_groups", {})
    shared = {model.joint(name).id for names in groups.values() for name in names}
    owners = {}
    for geom in range(model.ngeom):
        # Groups 0 to 2 are visual and group 3 holds the collision shapes.
        touches = bool(model.geom_contype[geom] or model.geom_conaffinity[geom])
        group = int(model.geom_group[geom])
        if not (group == 3 or touches if collision else group <= 2):
            continue
        if int(model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        owners[geom] = _body_owner(model, int(model.geom_bodyid[geom]), joints, shared)
    return owners


def _body_owner(model: Any, body: int, joints: Mapping[int, str], shared: set[int]) -> str:
    """The component whose joints move a body; for a fixed base, of the joints it carries."""
    ancestors = [body]
    while model.body_parentid[ancestors[-1]] > 0:
        ancestors.append(int(model.body_parentid[ancestors[-1]]))
    moving = [
        joint for ancestor in ancestors for joint in range(
            model.body_jntadr[ancestor], model.body_jntadr[ancestor] + model.body_jntnum[ancestor]
        ) if joint in joints
    ]
    tree = [
        joint for joint in joints
        if model.body_rootid[model.jnt_bodyid[joint]] == model.body_rootid[body]
    ]
    own = [joint for joint in moving if joint not in shared]
    for candidates in (own, moving, tree, joints):
        names = {joints[joint] for joint in candidates}
        if len(names) == 1:
            return names.pop()
        if names:
            break
    raise ValueError(f"body {model.body(body).name!r} must belong to exactly one component")
