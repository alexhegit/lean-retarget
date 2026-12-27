"""Static video framing from the selected TRACKING reference geometry."""

from itertools import product

import mujoco
import numpy as np

from leanretarget.visualization.camera import fit_reference_camera

_CORNERS = np.array(list(product((-1, 1), repeat=3)))
_HAND_PROXIMITY_M = 0.15


def reference_camera(program, camera, *, header_height=0):
    """Resolve missing camera fields using reference FK, never live policy state."""
    model = mujoco.MjModel.from_xml_path(str(program.scene_xml))
    points = _reference_points(program, model)
    fovy = float(model.vis.global_.fovy)
    lookat, distance = fit_reference_camera(
        points, elevation=camera["elevation"], azimuth=camera["azimuth"], fovy=fovy,
        header_height=header_height, near=float(model.vis.map.znear * model.stat.extent),
        lookat=camera["lookat"],
    )
    return {
        "cam_lookat": lookat,
        "cam_distance": distance if camera["distance"] is None else camera["distance"],
        "cam_fov": fovy,
    }


def _reference_points(program, model):
    """Collect all object parts, nearby whole hands and the local table footprint."""
    # Label subtrees rather than relying on robot-specific mesh or joint names.
    roots = {
        model.body(name).id: index
        for index, name in enumerate(program.wrist_body_names, start=1)
    }
    roots.update({model.body(name).id: 0 for name in program.object_root_bodies})
    owners = np.full(model.nbody, -1, dtype=int)
    for body in range(1, model.nbody):
        owners[body] = roots.get(body, owners[model.body_parentid[body]])
    geom_owners = owners[model.geom_bodyid]
    # The native scene uses visual groups 1/2 and collision group 3.
    geoms = np.flatnonzero(
        (geom_owners >= 0) & np.isin(model.geom_group, (1, 2)) & (model.geom_rgba[:, 3] > 0)
    )
    object_mask = geom_owners[geoms] == 0
    if not object_mask.any():
        raise ValueError("reference camera requires object visual geometry")
    hand_masks = [
        geom_owners[geoms] == index for index in range(1, len(program.wrist_body_names) + 1)
    ]
    local = model.geom_aabb[geoms, None, :3] + _CORNERS * model.geom_aabb[geoms, None, 3:]
    from leanretarget.physics_retarget.tracking.terms.joint_layout import model_columns

    robot_q = np.array(model_columns(model, program.robot_joint_names)[0], dtype=int)
    object_q = np.array(
        [model.joint(name).qposadr[0] for name in program.object_joint_names], dtype=int,
    )
    object_root_q = np.array([
        np.arange(int(model.joint(name).qposadr[0]), int(model.joint(name).qposadr[0]) + 7)
        for name in program.object_root_joints
    ]).reshape(-1)
    data = mujoco.MjData(model)
    points = []
    for frame in range(program.frame_count):
        data.qpos[robot_q] = program.robot_q[frame]
        data.qpos[object_q] = program.object_q[frame]
        data.qpos[object_root_q] = program.object_root_pose[frame].reshape(-1)
        mujoco.mj_kinematics(model, data)
        world = (
            local @ data.geom_xmat[geoms].reshape(-1, 3, 3).transpose(0, 2, 1)
            + data.geom_xpos[geoms, None]
        )
        obj = world[object_mask].reshape(-1, 3)
        points.append(obj)
        lo, hi = obj.min(axis=0), obj.max(axis=0)
        for mask in hand_masks:
            if not mask.any():
                continue
            hand = world[mask].reshape(-1, 3)
            gap = np.maximum(np.maximum(lo - hand.max(axis=0), hand.min(axis=0) - hi), 0)
            if np.linalg.norm(gap) <= _HAND_PROXIMITY_M:
                points.append(hand)
    foreground = np.concatenate(points)
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_surface")
    if table >= 0:
        local = model.geom_aabb[table, :3] + _CORNERS * model.geom_aabb[table, 3:]
        world = local @ data.geom_xmat[table].reshape(3, 3).T + data.geom_xpos[table]
        lo, hi = world.min(axis=0), world.max(axis=0)
        # A large table supplies context, but its distant edges must not zoom out the subject.
        lo[:2] = np.maximum(lo[:2], foreground.min(axis=0)[:2])
        hi[:2] = np.minimum(hi[:2], foreground.max(axis=0)[:2])
        if np.all(lo[:2] < hi[:2]):
            patch = (lo + hi) / 2 + _CORNERS * (hi - lo) / 2
            foreground = np.concatenate((foreground, patch))
    return foreground
