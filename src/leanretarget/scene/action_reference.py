"""Check a saved action against the training scene and return its controls."""

import json

import numpy as np

from leanretarget.contracts.reference import POSE_UNIT
from leanretarget.scene.mujoco_scene import object_bindings


def action_controls_for_scene(action, bundle, model, sim_dt_s, *, actuator_ctrl_limited=None):
    """Return saved interval controls after checking time, actuator and physics semantics."""
    import mujoco

    from leanretarget.scene.mujoco_scene import position_targets_limited

    effective_limits = position_targets_limited(model)
    if actuator_ctrl_limited is not None and actuator_ctrl_limited != effective_limits:
        raise ValueError("Requested target-limit policy differs from the effective model")
    actuator_ctrl_limited = effective_limits
    product, arrays = action.product, action.product.arrays
    loaded = bundle.loaded_artifact
    manifest = json.loads((loaded.path / "manifest.json").read_text())
    product.validate_source(loaded.reference, manifest["artifact_fingerprint"])
    if product.robot_id != bundle.robot_asset.robot_id:
        raise ValueError("action / physics robot identity mismatch")
    for actual, expected in (
        (float(arrays["control_dt_s"]), 1 / bundle.task_fps),
        (float(arrays["sim_dt_s"]), sim_dt_s),
    ):
        if not np.isclose(actual, expected, atol=1e-9, rtol=0):
            raise ValueError("action / physics timestep mismatch; no resampling")

    times = arrays["state_timestamps"]
    query = bundle.task_timestamps
    start = int(np.argmin(np.abs(times - query[0])))
    stop = start + len(query)
    window = bundle.source_window
    source_times = arrays["reference_source_timestamps"]
    for bound in (window.requested_start_s, window.requested_end_s):
        if bound is not None and not np.any(np.isclose(source_times, bound, atol=1e-9, rtol=0)):
            raise ValueError("action reference window must fall on the saved time grid")
    if (
        len(query) < 2
        or stop > len(times)
        or not np.allclose(times[start:stop], query, atol=1e-9, rtol=0)
        or not np.allclose(np.diff(query), 1 / bundle.task_fps, atol=1e-9, rtol=0)
    ):
        raise ValueError("action / physics time grid or control coverage mismatch")

    action_model = mujoco.MjModel.from_xml_path(str(action.path / "scene/action_scene.xml"))
    # One action per robot joint: an actuator's target, or a pose joint's world pose target.
    joints = bundle.mjcf_joint_order
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    pose = {name for name in joints if int(model.joint(name).type[0]) == free}
    actuated = tuple(name for name in joints if name not in pose)
    actuator_joints = tuple(model.joint(int(i)).name for i in model.actuator_trnid[:, 0])
    action_joints = tuple(
        action_model.joint(int(i)).name for i in action_model.actuator_trnid[:, 0]
    )
    if actuator_joints != actuated or action_joints != actuated:
        raise ValueError("action / physics actuator joint mapping mismatch")
    row = {name: index for index, name in enumerate(actuator_joints)}
    names = tuple(name if name in pose else model.actuator(row[name]).name for name in joints)
    units = tuple(
        POSE_UNIT if name in pose
        else "m" if model.joint(name).type[0] == mujoco.mjtJoint.mjJNT_SLIDE else "rad"
        for name in joints
    )
    ranges = np.asarray([
        (-np.inf, np.inf) if name in pose else model.actuator_ctrlrange[row[name]]
        for name in joints
    ], dtype=np.float64).reshape(-1, 2)
    if (
        names != tuple(arrays["action_names"])
        or tuple(model.actuator(i).name for i in range(model.nu))
        != tuple(action_model.actuator(i).name for i in range(action_model.nu))
        or set(arrays["robot_joint_names"]) != set(joints)
        or units != tuple(arrays["action_units"])
        or not np.array_equal(ranges, arrays["action_ranges"])
    ):
        raise ValueError("action / physics actuator names, joint mapping, units or ranges mismatch")
    if not actuator_ctrl_limited and np.any(model.actuator_ctrllimited):
        raise ValueError("unlimited position targets require disabled actuator control limits")
    if not action_model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT:
        raise ValueError("actions solved with contacts are not supported")
    # Compare nominal physics before any training randomization or curriculum reset.
    expected_parts = []
    for instance_id, entry in bundle.objects.items():
        multiple = len(bundle.objects) > 1
        part_bodies = object_bindings(
            entry.asset, instance_id if multiple else None,
        )["part_bodies"]
        for name, body in part_bodies.items():
            expected_parts.append(f"{instance_id}/{name}" if multiple else name)
            if action_model.body(body).mocapid[0] < 0:
                raise ValueError("action reference object part was not replaced by mocap")
    if tuple(arrays["object_part_names"]) != tuple(expected_parts):
        raise ValueError("action reference object parts differ from scene")
    _validate_contact_free_robot(
        action_model, model, joints, actuator_ctrl_limited=actuator_ctrl_limited,
    )
    controls = np.array(arrays["controls"][start : stop - 1], copy=True)
    return controls


def _robot_body_names(model, joints):
    """Include fixed links and ancestors in each actuated robot tree."""
    roots = {int(model.body_rootid[model.joint(name).bodyid[0]]) for name in joints}
    return {
        model.body(i).name for i in range(1, model.nbody) if model.body_rootid[i] in roots
    }


def _validate_contact_free_robot(source, target, joints, *, actuator_ctrl_limited):
    """Compare the robot dynamics used to solve a contact-free mocap action.

    Body, joint and DOF indices can shift when the object scene changes. Contact
    geometry is irrelevant here, but its compiled contribution to inertia is not.
    """
    import mujoco

    def same(label, first, second):
        if np.shape(first) != np.shape(second) or not np.allclose(
            first, second, atol=1e-10, rtol=0,
        ):
            raise ValueError(f"action / physics robot dynamics mismatch: {label}")

    for field in (
        "timestep", "gravity", "integrator", "solver", "iterations", "ls_iterations",
        "tolerance", "ls_tolerance", "enableflags",
    ):
        same(field, getattr(source.opt, field), getattr(target.opt, field))
    contact_bit = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    same("disableflags", source.opt.disableflags & ~contact_bit,
         target.opt.disableflags & ~contact_bit)

    # Actuator order and joint mappings have already been checked against the action arrays.
    for field in (
        "actuator_trntype", "actuator_gaintype", "actuator_biastype", "actuator_dyntype",
        "actuator_gainprm", "actuator_biasprm", "actuator_dynprm", "actuator_gear",
        "actuator_ctrlrange", "actuator_forcerange", "actuator_forcelimited",
        "actuator_actrange", "actuator_actlimited", "actuator_actearly",
    ):
        same(field, getattr(source, field), getattr(target, field))
    if actuator_ctrl_limited:
        same("actuator_ctrllimited", source.actuator_ctrllimited, target.actuator_ctrllimited)

    body_names = _robot_body_names(source, joints)
    if body_names != _robot_body_names(target, joints):
        raise ValueError("action / physics robot body names mismatch")
    for name in sorted(body_names):
        a, b = source.body(name).id, target.body(name).id
        if source.body(int(source.body_parentid[a])).name != target.body(
            int(target.body_parentid[b])
        ).name:
            raise ValueError(f"action / physics robot parent mismatch: {name}")
        for field in (
            "body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat",
            "body_gravcomp", "body_jntnum",
        ):
            same(f"{name}.{field}", getattr(source, field)[a], getattr(target, field)[b])

    widths = {int(mujoco.mjtJoint.mjJNT_FREE): (7, 6), int(mujoco.mjtJoint.mjJNT_BALL): (4, 3)}
    for name in joints:
        a, b = source.joint(name), target.joint(name)
        width_q, width_v = widths.get(int(a.type[0]), (1, 1))
        if source.body(int(a.bodyid[0])).name != target.body(int(b.bodyid[0])).name:
            raise ValueError(f"action / physics robot joint body mismatch: {name}")
        for field in (
            "jnt_type", "jnt_axis", "jnt_pos", "jnt_range", "jnt_limited",
            "jnt_actfrcrange", "jnt_actfrclimited", "jnt_actgravcomp", "jnt_stiffness",
            "jnt_margin", "jnt_solref", "jnt_solimp",
        ):
            same(f"{name}.{field}", getattr(source, field)[a.id], getattr(target, field)[b.id])
        for field in (
            "dof_damping", "dof_frictionloss", "dof_armature", "dof_solref", "dof_solimp",
        ):
            same(f"{name}.{field}",
                 getattr(source, field)[a.dofadr[0]:a.dofadr[0] + width_v],
                 getattr(target, field)[b.dofadr[0]:b.dofadr[0] + width_v])
        for field in ("qpos0", "qpos_spring"):
            same(f"{name}.{field}",
                 getattr(source, field)[a.qposadr[0]:a.qposadr[0] + width_q],
                 getattr(target, field)[b.qposadr[0]:b.qposadr[0] + width_q])
