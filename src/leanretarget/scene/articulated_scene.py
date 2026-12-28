"""The robot, objects and environment of a kinematic reference as one MuJoCo scene."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leanretarget.contracts import RigidObjectTrajectory, RobotComponentTrajectory
from leanretarget.kinematic_retarget.robot_assets import robot_asset_root
from leanretarget.physics_retarget.tracking.reference import (
    ReferenceOptions,
    load_reference_bundle,
)
from leanretarget.scene.mujoco_scene import (
    TableSceneOptions,
    check_object_physics,
    nominal_scene_parameters,
    write_scene_xml,
)
from leanretarget.tabletop import resolve_table, table_from_mapping


@dataclass(frozen=True, slots=True)
class ComponentIndex:
    """Map one canonical robot component into simulator qpos and qvel arrays."""

    joint_names: tuple[str, ...]
    joint_units: tuple[str, ...]
    qpos_indices: np.ndarray
    qvel_indices: np.ndarray


@dataclass
class ArticulatedObjectIndex:
    instance_id: str
    body_name: str
    body_id: int
    qpos_indices: np.ndarray
    qvel_indices: np.ndarray
    joint_names: tuple
    joint_units: tuple
    joint_qpos_indices: np.ndarray
    joint_qvel_indices: np.ndarray
    part_names: tuple
    part_body_ids: np.ndarray


@dataclass
class ArticulatedScene:
    model: object
    scene_xml: Path
    bundle: object
    qpos_ref: np.ndarray
    qvel_ref: np.ndarray
    ctrl_ref: np.ndarray
    control_steps: np.ndarray
    component_indices: dict
    objects: dict
    action_names: tuple
    action_joint_names: tuple
    action_units: tuple
    action_ranges: np.ndarray
    scene_metadata: dict
    scene_fingerprint: str
    inventory: dict
    pose_servos: dict

    def trajectories(self, qpos, qvel):
        """Package simulated state; FK computes part poses from actual articulation."""
        import mujoco

        components = {
            name: RobotComponentTrajectory(
                joint_names=c.joint_names,
                joint_units=c.joint_units,
                q=qpos[:, c.qpos_indices],
                dq=qvel[:, c.qvel_indices],
            )
            for name, c in self.component_indices.items()
        }
        objects = {}
        data = mujoco.MjData(self.model)
        for name, obj in self.objects.items():
            poses = []
            for q in qpos:
                data.qpos[:] = q
                mujoco.mj_kinematics(self.model, data)
                poses.append(
                    np.concatenate(
                        (data.xpos[obj.part_body_ids], data.xquat[obj.part_body_ids]), axis=-1
                    )
                )
            objects[name] = RigidObjectTrajectory(
                root_pose=qpos[:, obj.qpos_indices],
                free_joint_velocity=qvel[:, obj.qvel_indices],
                joint_names=obj.joint_names,
                joint_units=obj.joint_units,
                q=qpos[:, obj.joint_qpos_indices],
                dq=qvel[:, obj.joint_qvel_indices],
                part_names=obj.part_names,
                part_pose=np.asarray(poses),
            )
        return components, objects


def materialize_articulated_scene(
    reference_path,
    scene_xml,
    *,
    scene_physics,
    simulator,
    control_dt_s=1 / 30,
    sim_dt_s=1 / 120,
    demo_initial_velocity=False,
    loaded_reference=None,
):
    """Assemble the robot with complete source object dynamics.

    ``loaded_reference`` reuses a caller's verified load of ``reference_path``.
    """
    import mujoco

    from leanretarget.artifacts import load_robot_kinematic_reference_artifact
    from leanretarget.h2r.input import load_bound_task

    loaded = loaded_reference or load_robot_kinematic_reference_artifact(Path(reference_path))
    reference = loaded.reference
    if any(
        c.validity is not None and not np.all(c.validity) for c in reference.components.values()
    ):
        raise ValueError("a valid kinematic reference is required throughout the window")
    bundle = load_reference_bundle(
        reference_path=reference_path,
        robot_id=reference.robot_id,
        loaded_reference=loaded,
        options=ReferenceOptions(
            task_fps=1 / control_dt_s, demo_initial_velocity=demo_initial_velocity
        ),
    )
    task = load_bound_task(loaded.source.postprocessed.demo)
    parameters = nominal_scene_parameters(
        bundle, task.demo.scene, scene_physics, simulator=simulator, timestep_s=sim_dt_s
    )
    from leanretarget.contracts.reference import POSE_UNIT, joint_columns

    names = bundle.mjcf_joint_order
    robot_q = {}
    for c in bundle.robot_components.values():
        for n, unit, columns in zip(c.joint_names, c.joint_units, joint_columns(c.joint_units)[0]):
            values = c.q[0, columns]
            robot_q[n] = values.tolist() if unit == POSE_UNIT else float(values[0])
    semantics = bundle.scene_representation.semantics
    frames = semantics["rl_wrist_pose"]
    arm_contract = {
        "components": [
            {"hand_side": bundle.source_components[n].hand_side, "wrist_frame": frames[n]}
            for n in bundle.robot_components
        ],
        "fingertip_bodies": [],
    }
    scene_xml = Path(scene_xml)
    scene_xml.parent.mkdir(parents=True, exist_ok=True)
    table = resolve_table(table_from_mapping(reference.provenance.configuration.get("table")), None)
    inventory = write_scene_xml(
        scene_xml=scene_xml,
        robot_xml=bundle.scene_representation.model_path,
        robot_q=robot_q,
        objects=bundle.objects,
        physical_parameters=parameters,
        table_options=TableSceneOptions(),
        table_geometry=table,
        expected_robot_joint_order=names,
        hand_joint_names=tuple(
            joint
            for component in arm_contract["components"]
            for joint in semantics["joint_groups"][component["hand_side"]]["hand"]
        ),
        arm_contract=arm_contract,
        robot_asset_root=robot_asset_root(bundle.robot_asset, bundle.scene_representation),
    )
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    model.opt.timestep = sim_dt_s
    for instance_id, bindings in inventory["objects"].items():
        check_object_physics(model, bindings, parameters["objects"][instance_id]["parts"])
    components = {}
    qpos = np.tile(model.qpos0, (bundle.frame_count, 1))
    qvel = np.zeros((bundle.frame_count, model.nv))

    def columns(joint_names):
        """qpos and dof columns of named robot joints, in their layout order."""
        q, v = [], []
        for n in joint_names:
            joint = model.joint(n)
            width = 7 if joint.type[0] == mujoco.mjtJoint.mjJNT_FREE else 1
            q.extend(range(joint.qposadr[0], joint.qposadr[0] + width))
            v.extend(range(joint.dofadr[0], joint.dofadr[0] + (6 if width == 7 else 1)))
        return np.array(q, dtype=np.intp), np.array(v, dtype=np.intp)

    for name, c in bundle.robot_components.items():
        qi, vi = columns(c.joint_names)
        components[name] = ComponentIndex(c.joint_names, c.joint_units, qi, vi)
        qpos[:, qi], qvel[:, vi] = c.q, c.dq
    from scipy.spatial.transform import Rotation

    objects = {}
    for instance_id, entry in bundle.objects.items():
        asset = entry.asset
        bindings = inventory["objects"][instance_id]
        root = model.joint(bindings["root_joint"])
        qi, vi = (
            np.arange(root.qposadr[0], root.qposadr[0] + 7),
            np.arange(root.dofadr[0], root.dofadr[0] + 6),
        )
        jq = np.array(
            [model.joint(bindings["joints"][n]).qposadr[0] for n in asset.joint_names],
            dtype=np.intp,
        )
        jv = np.array(
            [model.joint(bindings["joints"][n]).dofadr[0] for n in asset.joint_names],
            dtype=np.intp,
        )
        qpos[:, qi], qpos[:, jq] = entry.target.root_pose, entry.target.q
        qvel[:, vi] = entry.target.root_twist
        # Canonical twist is world-frame; MuJoCo free-joint angular velocity is local.
        qvel[:, vi[3:]] = (
            Rotation.from_quat(qpos[:, qi[3:]], scalar_first=True).inv().apply(qvel[:, vi[3:]])
        )
        qvel[:, jv] = entry.target.dq
        units = tuple("rad" if j.joint_type == "revolute" else "m" for j in asset.joints)
        obj = ArticulatedObjectIndex(
            entry.target.object_instance_id,
            bindings["root_body"],
            model.body(bindings["root_body"]).id,
            qi,
            vi,
            tuple(asset.joint_names),
            units,
            jq,
            jv,
            tuple(asset.parts),
            np.array([model.body(bindings["part_bodies"][n]).id for n in asset.parts]),
        )
        objects[instance_id] = obj
    # One action per robot joint, in joint order: an actuator target per scalar joint and a
    # world pose target per pose joint, whose servo gains come from the robot package.
    pose_servos = dict(semantics.get("pose_servos", {}))
    pose_joints = [n for n in names if model.joint(n).type[0] == mujoco.mjtJoint.mjJNT_FREE]
    if set(pose_joints) != set(pose_servos):
        raise ValueError("every robot pose joint needs exactly one pose servo")
    actuated = [n for n in names if n not in pose_servos]
    action_qi, _ = columns(names)
    if model.nu != len(actuated) or not np.array_equal(
        model.actuator_trnid[:, 0], [model.joint(n).id for n in actuated]
    ):
        raise ValueError("only named scalar robot joints may have actuators")
    action_units = tuple(
        {n: u for c in components.values() for n, u in zip(c.joint_names, c.joint_units)}[n]
        for n in names
    )
    actuator_names = iter(model.actuator(i).name for i in range(model.nu))
    action_names = tuple(n if n in pose_servos else next(actuator_names) for n in names)
    ranges = iter(model.actuator_ctrlrange.copy())
    action_ranges = np.array(
        [(-np.inf, np.inf) if n in pose_servos else next(ranges) for n in names], dtype=np.float64
    )
    metadata = {
        "physical_parameters": parameters,
        "robot_id": reference.robot_id,
        "robot_asset_fingerprint": reference.robot_asset_fingerprint,
        "objects": {
            obj.instance_id: {
                "capability": "articulated" if obj.joint_names else "free_rigid",
                "selected_part": "all_parts",
                "joint_names": list(obj.joint_names),
                "part_names": list(obj.part_names),
            } for obj in objects.values()
        },
    }
    intervals = np.diff(bundle.task_timestamps)
    control_steps = np.rint(intervals / sim_dt_s).astype(np.int64)
    if np.any(control_steps < 1) or not np.allclose(control_steps * sim_dt_s, intervals):
        raise ValueError("reference intervals must be divisible by the physics timestep")
    return ArticulatedScene(
        model,
        scene_xml,
        bundle,
        qpos,
        qvel,
        qpos[:, action_qi],
        control_steps,
        components,
        objects,
        action_names,
        names,
        action_units,
        action_ranges,
        metadata,
        hashlib.sha256(scene_xml.read_bytes()).hexdigest(),
        inventory,
        pose_servos,
    )
