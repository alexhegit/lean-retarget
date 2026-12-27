"""Export the task MJCF with its robot into the common GPU mesh solver.

Two kinds of robot are solved in the task model: a placed D01-W (base, torso, arms and hands)
and hands on virtual wrists (one free joint commanded by its pose, or scalar joints from the world).
"""

import logging
from dataclasses import asdict
from itertools import product
from types import SimpleNamespace

import mujoco
import mujoco_warp
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from leanretarget.contracts.reference import POSE_UNIT
from leanretarget.h2r.input import load_bound_task
from leanretarget.kinematic_retarget.neutral_pose import (
    joint_position_limits,
    neutral_joint_positions,
)
from leanretarget.runtime.temporal import build_temporal_resample_plan

from .gpu.accept import GpuSolveError
from .gpu.model import assemble_model
from .inputs import parking_positions
from .kinematics import FREE, PRISMATIC, REVOLUTE, WELD, _initialize_arm, body_poses
from .placement import BasePlacement, TaskRobot
from .solve import result_arrays, solve, solver_metadata

LOG = logging.getLogger(__name__)
# The sequential start and the whole-trajectory joint optimization each take a velocity scale.
TEMPORAL_STAGES = ("sequential", "full_traj")
# Optional joint acceleration scales of the whole-trajectory optimization.
ACCELERATION_SCALES = "full_traj_acceleration"
# Joint displacement at unit radius of the whole-trajectory SQP.
STEP_SCALES = "full_traj_step"


def _tree(model, world):
    """Split compound MuJoCo joints into scalar tree edges, retaining their anchors."""
    names, parents, kinds, addresses = ["world"], [-1], [WELD], [0]
    rotations, translations = [np.eye(3)], [np.zeros(3)]
    offsets, axes = [np.zeros(3)], [np.zeros(3)]
    bodies = np.zeros(model.nbody, dtype=int)
    for b in range(1, model.nbody):
        parent = bodies[model.body_parentid[b]]
        rotation = Rotation.from_quat(model.body_quat[b], scalar_first=True).as_matrix()
        translation = model.body_pos[b]
        start = model.body_jntadr[b]
        joints = list(range(start, start + model.body_jntnum[b])) or [None]
        for j in joints:
            kind, address, axis, pivot = WELD, 0, np.zeros(3), np.zeros(3)
            if j is not None:
                kind = {
                    int(mujoco.mjtJoint.mjJNT_FREE): FREE,
                    int(mujoco.mjtJoint.mjJNT_HINGE): REVOLUTE,
                    int(mujoco.mjtJoint.mjJNT_SLIDE): PRISMATIC,
                }[model.jnt_type[j]]
                address = model.jnt_qposadr[j]
                if kind == FREE:
                    pose = world[:, address : address + 7].copy()
                    world[:, address : address + 7] = pose[:, [3, 4, 5, 6, 0, 1, 2]]
                else:
                    if model.qpos0[address] != 0:
                        raise ValueError("D01-W scalar joints require zero MJCF reference angles")
                    axis, pivot = model.jnt_axis[j], model.jnt_pos[j]
            names.append(model.body(b).name if j == joints[-1] else model.joint(j).name)
            parents.append(parent)
            kinds.append(kind)
            addresses.append(address)
            rotations.append(rotation)
            translations.append(translation + rotation @ pivot)
            offsets.append(-pivot)
            axes.append(axis)
            parent = len(names) - 1
            rotation, translation = np.eye(3), np.zeros(3)
        bodies[b] = parent
    return bodies, dict(
        body_names=names,
        parent=parents,
        kind=kinds,
        qindex=addresses,
        axis=axes,
        pre_R=rotations,
        pre_p=translations,
        post_R=[np.eye(3)] * len(names),
        post_p=offsets,
        nq=model.nq,
    )


def _collision_scene(solver, bodies, active, device, *, extent=0.0):
    """Convex geometry and the pairs that can move; ``extent`` is how far free roots travel."""
    model = solver.model
    # Use the compiled task's masks, welded/parent filters and pair exclusions.
    with wp.ScopedDevice(device):
        gpu = mujoco_warp.put_model(model)
        pairs = gpu.nxn_geom_pair_filtered.numpy()
        ancestry = gpu.body_isdofancestor.numpy()[model.geom_bodyid][:, solver.dofs[active]]
    a, b = pairs.T
    robot = solver.robot_geom
    moving = np.any(ancestry[a] != ancestry[b], axis=1)
    # Object poses are prescribed and can change even for a locked robot link.
    dynamic = model.body_rootid[model.geom_bodyid]
    moving |= (~robot[a] & (dynamic[a] != 0)) | (~robot[b] & (dynamic[b] != 0))
    pairs = pairs[(robot[a] | robot[b]) & moving]
    used, remapped = np.unique(pairs, return_inverse=True)
    geometries = []
    corners = np.array(list(product([-1, 1], repeat=3)))
    # The base is fixed. This bound encloses all robot links at any joint angle,
    # including all finite prismatic travel, in the task's horizontal floor.
    reach = (
        np.linalg.norm(model.body_pos, axis=1).sum()
        + 2 * np.linalg.norm(model.jnt_pos, axis=1).sum()
        + np.abs(model.jnt_range[model.jnt_type == int(mujoco.mjtJoint.mjJNT_SLIDE)]).sum()
        + np.linalg.norm(model.geom_pos, axis=1).max()
        + model.geom_rbound.max()
        + extent
        + 1
    )
    for g in used:
        typ, size = mujoco.mjtGeom(int(model.geom_type[g])), model.geom_size[g]
        rot = Rotation.from_quat(model.geom_quat[g], scalar_first=True).as_matrix()
        pos = model.geom_pos[g]
        if typ == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh]
            shape = ("convex", model.mesh_vert[start : start + model.mesh_vertnum[mesh]])
        elif typ == mujoco.mjtGeom.mjGEOM_PLANE:
            shape = ("convex", corners * [reach, reach, reach])
            pos = pos - rot[:, 2] * reach
        elif typ == mujoco.mjtGeom.mjGEOM_BOX:
            shape = ("convex", corners * size)
        elif typ in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            name = "cylinder" if typ == mujoco.mjtGeom.mjGEOM_CYLINDER else "capsule"
            shape = (name, *size[:2])
        else:
            raise ValueError(f"Unsupported D01-W collision geom {model.geom(g).name} (type {typ})")
        geometries.append((bodies[model.geom_bodyid[g]], rot, pos, shape))
    return geometries, remapped.reshape(-1, 2)


def _task_scene(request, component_inputs, object_inputs, table):
    """The task, its model and the qpos of every frame with the objects on their reference."""
    task = load_bound_task(request.demo.demo)
    if task.robot.robot_id != request.robot_asset.source["robot_id"]:
        raise ValueError("The task's robot differs from the configured robot asset")
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    if not table["enabled"]:
        geom = model.geom("table")
        model.geom_contype[geom.id] = model.geom_conaffinity[geom.id] = 0
    world = np.tile(model.qpos0, (len(component_inputs[0].hand_keypoints), 1))
    for item in object_inputs:
        obj = item.trajectory
        root = task.object_binding["roots"].get(item.instance_id)
        if root:
            i = model.joint(root["joint"]).qposadr.item()
            world[:, i : i + 7] = obj.root_pose
        for j, joint in enumerate(obj.joint_names):
            i = model.joint(task.object_binding["joints"][joint]).qposadr.item()
            world[:, i] = obj.q[:, j]
    return task, model, world


def _object_parts(task, model, bodies, object_inputs):
    """Solver bodies and query meshes of every object part."""
    part_bodies, meshes = [], []
    for item in object_inputs:
        for part, mesh in sorted(item.asset.parts.items()):
            part_body = model.body(task.object_binding["parts"][part]).id
            part_bodies.append(bodies[part_body])
            meshes.append((f"{item.instance_id}/{part}", mesh.vertices, mesh.faces))
    return part_bodies, meshes


def _finite_or_none(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _tightened_tolerance(tolerance, options, distances, native):
    """A solve tolerance that leaves room for MuJoCo's deeper mesh contacts.

    MuJoCo can report several depths on a mesh contact manifold. Its deepest point can exceed
    the GPU convex penetration depth for the same pose.
    """
    worst = int(native.argmin())
    violated = native < -options.penetration_tolerance_m
    discrepancy = float(np.max(distances[violated] - native[violated]))
    adjusted = max(
        0.0, tolerance - 2 * max(discrepancy, -native[worst] - options.penetration_tolerance_m)
    )
    LOG.warning(
        "MuJoCo contact minimum %.8g m at frame %d exceeds the %.8g m penetration limit "
        "(%d frames exceed the nominal tolerance); "
        "GPU minimum on that frame %.8g m, adjusted solve tolerance %.8g m",
        native[worst],
        worst,
        options.native_penetration_limit_m,
        violated.sum(),
        distances[worst],
        adjusted,
    )
    return adjusted


def _solve_clock(options, request):
    """The solve clock: the timestamps the retargeter resampled its inputs to (see
    LeanIkRetargeter._solve_task_hands); the temporal terms need it."""
    source = np.asarray(request.demo.demo.timestamps, dtype=np.float64)
    if not options.interpolate_input:
        return source
    return build_temporal_resample_plan(source, options.target_fps).target_timestamps


def solve_whole_body(options, request, component_inputs, object_inputs, table):
    if len(component_inputs) != 2:
        raise NotImplementedError(
            "lean_ik does not yet solve D01-W for single-hand tasks: its base placement needs "
            "both wrists"
        )
    if options.base_pose is None:
        raise ValueError("D01-W requires base_pose options")
    task, model, world = _task_scene(request, component_inputs, object_inputs, table)
    solver = BasePlacement(
        options,
        model,
        world,
        task.robot.semantics,
        request.robot_asset,
        [frame for item in component_inputs for frame in item.tracking_frames],
        np.concatenate([item.hand_keypoints for item in component_inputs], axis=1),
        np.stack([item.target_wrist_pose for item in component_inputs], axis=1),
    )
    object_roots = None
    if solver.base_pose.search_enabled:
        object_roots = np.stack([item.trajectory.root_pose[:, :3] for item in object_inputs], axis=1)
    world = solver.world.copy()
    bodies, tree = _tree(solver.model, world)
    active = np.r_[solver.arms, solver.fingers] if options.lock_torso else solver.active
    indices = solver.qpos[active]
    geometries, pairs = _collision_scene(solver, bodies, active, options.gpu_device)
    exported = assemble_model(
        **tree,
        optimized_indices=indices,
        geometries=geometries,
        pairs=pairs,
        point_body=bodies[solver.point_bodies],
        point_local=solver.offsets,
    )
    part_bodies, meshes = _object_parts(task, solver.model, bodies, object_inputs)
    states = []
    for i, item in enumerate(component_inputs):
        cols = solver.indices(item.component.joint_names)
        states.append(
            dict(
                name=item.component_name,
                joint_indices=solver.qpos[cols],
                lower=solver.low[cols],
                upper=solver.high[cols],
                wrist_body=bodies[solver.palm_bodies[i]],
                wrist_xyz=solver.palm_xyz[i],
                wrist_rotation=solver.palm_rot[i],
            )
        )
    config = {**asdict(options), "table": table, "joint_step": solver.joint_step[active].tolist()}
    joint_groups = np.select(
        [np.isin(active, solver.torso), np.isin(active, solver.arms)], ["body", "arm"],
        default="fingers",
    )
    posture_weights = np.array([options.posture_weights.get(group, 0.0) for group in joint_groups])
    problem = SimpleNamespace(
        config=config,
        exported=exported,
        optimized_indices=indices,
        frame_count=len(world),
        joint_groups=joint_groups,
        optimized_lower=solver.low[active],
        optimized_upper=solver.high[active],
        component_states=states,
        meshes=meshes,
        part_bodies=np.array(part_bodies),
        part_poses=body_poses(exported, world, part_bodies),
        motion_metric=1 / solver.velocity_scale["full_traj"][active] ** 2,
        sequential_motion_metric=1 / solver.velocity_scale["sequential"][active] ** 2,
        timestamps=_solve_clock(options, request),
    )
    extra_frames = []
    placement = None
    tolerance = options.penetration_tolerance_m
    for attempt in range(solver.base_pose.max_attempts):
        if placement is None:
            seed, placement = solver.placement(object_roots, extra_frames)
        problem.config = {**config, "penetration_tolerance_m": tolerance}
        if options.lock_torso:
            seed[solver.torso] = solver.torso_ref
        rest = solver.neutral_pose.copy()
        rest[solver.torso] = solver.torso_ref
        problem.posture = (posture_weights, rest[active])
        world[:, solver.qpos] = seed
        problem.source = dict(locked=world, initial=world[0].copy(), human=solver.points)
        try:
            q, costs, iterations, distances, summary = solve(problem)
        except GpuSolveError as error:
            if not solver.base_pose.search_enabled or attempt + 1 == solver.base_pose.max_attempts:
                raise
            placement = None
            extra_frames.append(error.frame)
            LOG.info("Retrying base placement after GPU solve failure: %s", error)
            continue
        minimum = None
        if options.native_penetration_check:
            result = np.tile(seed, (len(world), 1))
            result[:, active] = q
            native = np.empty(len(result))
            for frame, pose in enumerate(result):
                solver.forward(frame, pose)
                native[frame] = solver.minimum_distance()
            worst = int(native.argmin())
            minimum = native[worst]
            native_limit = options.native_penetration_limit_m
            if minimum < -native_limit:
                if attempt + 1 == solver.base_pose.max_attempts:
                    raise RuntimeError(
                        f"D01-W frame {worst}: native contact distance {minimum:.8g} m exceeds "
                        f"the {native_limit:g} m native penetration limit"
                    )
                # Reuse this base and solve with clearance for the measured discrepancy.
                tolerance = _tightened_tolerance(tolerance, options, distances, native)
                continue
            if minimum < -options.penetration_tolerance_m:
                LOG.info(
                    "Accepted MuJoCo penetration %.8g m at frame %d within the %.8g m limit "
                    "(%d frames exceed the %.8g m target)",
                    -minimum, worst, native_limit,
                    np.count_nonzero(native < -options.penetration_tolerance_m),
                    options.penetration_tolerance_m,
                )
            # Include the task contact manifold in the reported distances.
            distances = np.minimum(distances, native)
        summary["penetration_tolerance_m"] = tolerance
        summary["solve_attempts"] = attempt + 1
        metadata = solver_metadata(config, summary, "task_mjcf_convex_geometry", {})
        metadata.update(placement=placement, native_minimum=_finite_or_none(minimum))
        # Report against the requested tolerance.
        problem.config = config
        result = result_arrays(problem, q, costs, iterations, distances)
        for item in component_inputs:
            if item.validity is not None:
                result[f"component__{item.component_name}__validity"] = item.validity
        return result, metadata


# A pose joint has no limits; the solver bounds its steps from the previous pose instead.
POSE_STEP_BOUNDS = np.array([1000.0, 1000.0, 1000.0, np.pi, np.pi, np.pi])


class VirtualWristRobot(TaskRobot):
    """Hands on arms from the world: the columns the solver optimizes.

    The arm (the hand's arm group) is either one free joint commanded by its pose, solved as
    six steps (a world translation in m, then a rotation vector in rad in the hand frame), or
    scalar slide and hinge joints from the world (a serial arm). Columns
    follow each component's joint order. The scalar joints start at ``robot.neutral_pose`` when
    the robot configures one, else at zero.
    """

    def __init__(self, model, world, semantics, robot, component_inputs):
        self.model, self.world, self.data = model, world, mujoco.MjData(model)
        scales = robot.configuration["joint_scales"]["kinematic_retarget"]
        if scales[STEP_SCALES].get("unit") != "rad":
            raise ValueError(
                f"kinematic_retarget.{STEP_SCALES}.unit must be rad for the finger joints"
            )
        mujoco.mj_kinematics(model, self.data)  # qpos0: the fixed offset from each free body
        neutral = robot.configuration.get("neutral_pose")
        if neutral is not None:
            scalar_names = {
                name for component in robot.components.values()
                for name, unit in zip(component.joint_names, component.joint_units, strict=True)
                if unit != POSE_UNIT
            }
            if set(neutral) != scalar_names:
                raise ValueError(
                    "robot.neutral_pose must cover every scalar joint: "
                    f"missing={sorted(scalar_names - set(neutral))}, "
                    f"unexpected={sorted(set(neutral) - scalar_names)}"
                )
        self.hands, self.qpos = [], []
        dofs, groups, low, high = [], [], [], []
        uses = [STEP_SCALES, *(f"{stage}_velocity" for stage in TEMPORAL_STAGES)]
        uses += [ACCELERATION_SCALES] if ACCELERATION_SCALES in scales else []
        columns = {use: [] for use in uses}  # each use's scale of every optimized column
        known = {n for c in robot.components.values() for n in c.joint_names}
        for item in component_inputs:
            component = item.component
            hand = semantics["hands"][component.hand_side]
            arm = list(hand["arm"]["joints"])
            pose = [n for n, u in zip(component.joint_names, component.joint_units, strict=True)
                    if u == POSE_UNIT]
            scalar = [n for n in component.joint_names if n not in pose]
            if pose and (pose != arm or hand["arm"].get("control") != "pose"):
                raise ValueError("A pose joint must be the hand's whole arm, with control: pose")
            if any(model.joint(n).type[0] != mujoco.mjtJoint.mjJNT_FREE for n in pose) or any(
                model.joint(n).type[0] == mujoco.mjtJoint.mjJNT_FREE for n in scalar
            ):
                raise ValueError("Pose joints must be free joints and all others scalar joints")
            scalar_low, scalar_high = joint_position_limits(
                model, scalar, {item.component_name: component}
            )
            limits = dict(zip(scalar, zip(scalar_low, scalar_high, strict=True), strict=True))
            scalar_start = (
                np.clip(0.0, scalar_low, scalar_high) if neutral is None
                else neutral_joint_positions(
                    model, scalar, (), {n: neutral[n] for n in scalar}, scalar_low, scalar_high
                )
            )
            # Wrist targets use the IK calibration, which can differ from the evaluation frame.
            tracking = item.wrist_tracking
            wrist_body = model.body(tracking["tracking_body"]).id
            frame = tracking["tracking_pose"]
            entry = SimpleNamespace(
                joint_names=component.joint_names,
                pose=pose[0] if pose else None,
                arm=arm,
                scalar=scalar,
                scalar_qpos=np.array([model.joint(n).qposadr[0] for n in scalar]),
                scalar_low=scalar_low,
                scalar_high=scalar_high,
                scalar_start=scalar_start,
                wrist_body=wrist_body,
                frame_xyz=np.asarray(frame["xyz"], dtype=np.float64),
                frame_rotation=Rotation.from_quat(frame["wxyz"], scalar_first=True),
            )
            if pose:
                free_body = int(model.joint(pose[0]).bodyid[0])
                if model.body_weldid[wrist_body] != free_body:
                    raise ValueError("The wrist body must be fixed to the body of its pose joint")
                rotation = self.data.xmat[free_body].reshape(3, 3)
                entry.free_body = free_body
                entry.free_qpos = int(model.joint(pose[0]).qposadr[0])
                # The wrist body in the free body's frame.
                offset = self.data.xpos[wrist_body] - self.data.xpos[free_body]
                entry.offset_xyz = rotation.T @ offset
                entry.offset_rotation = Rotation.from_matrix(
                    rotation.T @ self.data.xmat[wrist_body].reshape(3, 3)
                )
            self.hands.append(entry)
            by_name = {use: self._scales(model, scales[use], entry, known) for use in uses}
            for name in component.joint_names:
                joint = model.joint(name)
                group = "arm" if name in arm else "fingers"
                if name == entry.pose:
                    # MuJoCo's qpos of a free joint is the pose in the component's position layout.
                    self.qpos.extend(range(joint.qposadr[0], joint.qposadr[0] + 7))
                    dofs.extend(range(joint.dofadr[0], joint.dofadr[0] + 6))
                    groups.extend([group] * 6)
                    low.extend(-POSE_STEP_BOUNDS)
                    high.extend(POSE_STEP_BOUNDS)
                else:
                    self.qpos.append(joint.qposadr[0])
                    dofs.append(joint.dofadr[0])
                    groups.append(group)
                    low.append(limits[name][0])
                    high.append(limits[name][1])
                for use in uses:
                    columns[use].extend(by_name[use][name])
        self.qpos = np.array(self.qpos)
        self.dofs, self.groups = np.array(dofs), np.array(groups)
        self.low, self.high = np.array(low, dtype=np.float64), np.array(high, dtype=np.float64)
        columns = {use: np.array(values) for use, values in columns.items()}
        self.step = columns[STEP_SCALES]
        self.velocity = {stage: columns[f"{stage}_velocity"] for stage in TEMPORAL_STAGES}
        # m/s^2 or rad/s^2; None leaves out the acceleration term.
        self.acceleration = columns.get(ACCELERATION_SCALES)
        scales = np.concatenate(list(columns.values()))
        if not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError("joint_scales.kinematic_retarget must contain finite positive values")
        frames = [frame for item in component_inputs for frame in item.tracking_frames]
        self.point_bodies = np.array([model.body(f["body"]).id for f in frames])
        self.offsets = np.array([f["xyz"] for f in frames])
        self.points = np.concatenate([item.hand_keypoints for item in component_inputs], axis=1)
        roots = {model.body_rootid[hand.wrist_body] for hand in self.hands}
        self.robot_geom = np.isin(model.body_rootid[model.geom_bodyid], list(roots))

    @staticmethod
    def _scales(model, spec, hand, known):
        """Scales of every joint by name: six for a pose joint (translation, rotation), else one.

        The arm gives ``{translation: m, rotation: rad}``: a pose joint uses both, a slide joint
        the translation and a hinge joint the rotation, so an all-hinge arm gives only the
        rotation. Overrides name joints of any hand of the robot (``known``); each hand takes its
        own.
        """
        overrides = spec.get("joint_overrides", {})
        if set(overrides) - known:
            raise ValueError("joint_scales.kinematic_retarget overrides an unknown joint")
        arm = spec["arm"]

        def pick(value, *keys):
            if (
                not isinstance(value, dict)
                or set(value) - {"translation", "rotation"}
                or set(keys) - set(value)
            ):
                raise ValueError(
                    f"kinematic_retarget arm scales need {' and '.join(keys)} "
                    "of {translation: m, rotation: rad}"
                )
            return [value[key] for key in keys]

        result = {}
        for name in hand.joint_names:
            if name == hand.pose:
                translation, rotation = pick(overrides.get(name, arm), "translation", "rotation")
                result[name] = [translation] * 3 + [rotation] * 3
            elif name in overrides:
                result[name] = [overrides[name]]
            elif name in hand.arm:
                slide = model.joint(name).type[0] == mujoco.mjtJoint.mjJNT_SLIDE
                result[name] = pick(arm, "translation" if slide else "rotation")
            else:
                result[name] = [spec["fingers"]]
        return result

    def free_body_poses(self, hand, wrist_targets):
        """Free-joint poses (xyz, wxyz) that put the wrist frame on its targets."""
        target = Rotation.from_quat(wrist_targets[:, 3:], scalar_first=True)
        wrist_body = target * hand.frame_rotation.inv()
        wrist_xyz = wrist_targets[:, :3] - wrist_body.apply(hand.frame_xyz)
        rotation = wrist_body * hand.offset_rotation.inv()
        return np.column_stack([
            wrist_xyz - rotation.apply(hand.offset_xyz), rotation.as_quat(scalar_first=True),
        ])


def _park(model, world, idle):
    """Write each idle component's parking pose into every frame of the MuJoCo qpos."""
    for name, (component, positions) in idle.items():
        scalar = [n for n, u in zip(component.joint_names, component.joint_units, strict=True)
                  if u != POSE_UNIT]
        low, high = joint_position_limits(model, scalar, {name: component})
        limits = dict(zip(scalar, zip(low, high, strict=True), strict=True))
        column = 0
        for joint, unit in zip(component.joint_names, component.joint_units, strict=True):
            width = 7 if unit == POSE_UNIT else 1
            value = positions[column : column + width]
            if joint in limits and not limits[joint][0] <= value[0] <= limits[joint][1]:
                raise ValueError(f"robot.parking_pose {joint} outside {list(limits[joint])}")
            address = model.joint(joint).qposadr[0]
            world[:, address : address + width] = value
            column += width


def _check_parking(model, frames, idle_roots, task_name):
    """Require the parked hands to touch nothing, with the used hands on their wrist targets."""
    data = mujoco.MjData(model)
    idle_geom = np.isin(model.body_rootid[model.geom_bodyid], list(idle_roots))
    for frame, qpos in enumerate(frames):
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        touching = idle_geom[data.contact.geom].any(axis=1)
        if touching.any():
            a, b = data.contact.geom[np.flatnonzero(touching)[0]]
            raise ValueError(
                f"{task_name} frame {frame}: the parked hand's geom {model.geom(a).name!r} "
                f"touches {model.geom(b).name!r}; adjust robot.parking_pose"
            )


def solve_virtual_wrists(options, request, component_inputs, object_inputs, table):
    """Solve hands on virtual wrists or serial arms in the task model.

    A hand the task does not use stays at ``robot.parking_pose`` for the whole task: it is
    neither optimized nor tracked, and collides only as a fixed body with the used hands.
    ``base_pose``, ``lock_torso`` and the posture weights describe a robot with a base, a torso
    and arms; they do not apply here.
    """
    task, model, world = _task_scene(request, component_inputs, object_inputs, table)
    used = {item.component_name for item in component_inputs}
    idle = {
        name: (component, parking_positions(request.robot_asset, component))
        for name, component in request.robot_asset.components.items() if name not in used
    }
    _park(model, world, idle)
    robot = VirtualWristRobot(
        model, world, task.robot.semantics, request.robot_asset, component_inputs
    )
    frames = len(world)
    locked = world.copy()
    bodies, tree = _tree(model, locked)  # free joints become wxyz, xyz
    free_steps, travel = {}, 0.0
    for hand, item in zip(robot.hands, component_inputs, strict=True):
        locked[:, hand.scalar_qpos] = hand.scalar_start
        travel = max(travel, float(np.linalg.norm(item.target_wrist_pose[:, :3], axis=1).max()))
        if hand.pose is None:
            continue
        hand.steps = tree["nq"]
        free_steps[bodies[hand.free_body]] = hand.steps
        tree["nq"] += 6
        pose = robot.free_body_poses(hand, item.target_wrist_pose)
        locked[:, hand.free_qpos : hand.free_qpos + 4] = pose[:, 3:]
        locked[:, hand.free_qpos + 4 : hand.free_qpos + 7] = pose[:, :3]
    if idle:
        # The used hands on their wrist targets, in MuJoCo's qpos layout.
        targets = world.copy()
        for hand, item in zip(robot.hands, component_inputs, strict=True):
            targets[:, hand.scalar_qpos] = hand.scalar_start
            if hand.pose is not None:
                targets[:, hand.free_qpos : hand.free_qpos + 7] = robot.free_body_poses(
                    hand, item.target_wrist_pose
                )
        roots = {
            model.body_rootid[model.body(task.robot.semantics["hands"][c.hand_side]["wrist_body"]).id]
            for c, _ in idle.values()
        }
        _check_parking(model, targets, roots, task.robot.name)
    locked = np.hstack([locked, np.zeros((frames, tree["nq"] - model.nq))])
    # Per joint: its optimized positions, and its positions in the component's layout.
    optimized, states = [], []
    for hand, item in zip(robot.hands, component_inputs, strict=True):
        columns = []
        for name in hand.joint_names:
            address = model.joint(name).qposadr[0]
            if name == hand.pose:
                optimized.extend(range(hand.steps, hand.steps + 6))
                columns.extend([*range(address + 4, address + 7), *range(address, address + 4)])
            else:
                optimized.append(address)
                columns.append(address)
        states.append(
            dict(
                name=item.component_name,
                joint_indices=np.array(columns),
                lower=hand.scalar_low,
                upper=hand.scalar_high,
                wrist_body=bodies[hand.wrist_body],
                wrist_xyz=hand.frame_xyz,
                wrist_rotation=hand.frame_rotation.as_matrix(),
            )
        )
    indices = np.array(optimized)
    active = np.arange(len(indices))
    geometries, pairs = _collision_scene(robot, bodies, active, options.gpu_device, extent=travel)
    exported = assemble_model(
        **tree,
        optimized_indices=indices,
        geometries=geometries,
        pairs=pairs,
        point_body=bodies[robot.point_bodies],
        point_local=robot.offsets,
        free_steps=free_steps,
    )
    # A scalar arm is fitted to its first target from its start; a pose joint is already there.
    initial = locked[0].copy()
    arm_initialization = {}
    lower, upper = np.full(tree["nq"], -np.inf), np.full(tree["nq"], np.inf)
    lower[indices], upper[indices] = robot.low, robot.high
    for hand, item, state in zip(robot.hands, component_inputs, states, strict=True):
        if hand.pose is None:
            arm_initialization[item.component_name] = _initialize_arm(
                exported,
                {**state,
                 "wrist_indices": np.array([model.joint(n).qposadr[0] for n in hand.arm])},
                initial, np.asarray(item.target_wrist_pose[0], dtype=np.float64), lower, upper,
            )
    part_bodies, meshes = _object_parts(task, model, bodies, object_inputs)
    config = {**asdict(options), "table": table, "joint_step": robot.step.tolist()}
    problem = SimpleNamespace(
        config=config,
        exported=exported,
        optimized_indices=indices,
        frame_count=frames,
        joint_groups=robot.groups,
        optimized_lower=robot.low,
        optimized_upper=robot.high,
        component_states=states,
        meshes=meshes,
        part_bodies=np.array(part_bodies),
        part_poses=body_poses(exported, locked, part_bodies),
        motion_metric=1 / robot.velocity["full_traj"] ** 2,
        sequential_motion_metric=1 / robot.velocity["sequential"] ** 2,
        timestamps=_solve_clock(options, request),
    )
    if robot.acceleration is not None:
        problem.acceleration_metric = 1 / robot.acceleration**2
        if not options.joint_optimization["enabled"]:
            LOG.warning("The acceleration term needs joint_optimization.enabled; it is skipped")
    robot_columns = np.concatenate([state["joint_indices"] for state in states])
    attempts = (options.base_pose or {}).get("max_attempts", 2)
    tolerance = options.penetration_tolerance_m
    for attempt in range(attempts):
        problem.config = {**config, "penetration_tolerance_m": tolerance}
        # The solve leaves the free-joint poses in its locked positions.
        problem.source = dict(locked=locked.copy(), initial=initial.copy(), human=robot.points)
        q, costs, iterations, distances, summary = solve(problem)
        minimum = None
        if options.native_penetration_check:
            full = problem.source["locked"].copy()
            full[:, indices] = q
            native = np.empty(frames)
            for frame, pose in enumerate(full[:, robot_columns]):
                robot.forward(frame, pose)
                native[frame] = robot.minimum_distance()
            worst = int(native.argmin())
            minimum = native[worst]
            native_limit = options.native_penetration_limit_m
            if minimum < -native_limit:
                if attempt + 1 == attempts:
                    raise RuntimeError(
                        f"{task.robot.name} frame {worst}: native contact distance "
                        f"{minimum:.8g} m exceeds the {native_limit:g} m native penetration limit"
                    )
                tolerance = _tightened_tolerance(tolerance, options, distances, native)
                continue
            # Include the task contact manifold in the reported distances.
            distances = np.minimum(distances, native)
        summary["penetration_tolerance_m"] = tolerance
        summary["solve_attempts"] = attempt + 1
        metadata = solver_metadata(
            config, summary, "task_mjcf_convex_geometry", arm_initialization
        )
        metadata["native_minimum"] = _finite_or_none(minimum)
        # Report against the requested tolerance.
        problem.config = config
        result = result_arrays(problem, q, costs, iterations, distances)
        for item in component_inputs:
            if item.validity is not None:
                result[f"component__{item.component_name}__validity"] = item.validity
        return result, metadata
