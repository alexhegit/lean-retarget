"""Validated job-local program data for the TRACKING UniLab task."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leanretarget.contracts.reference import JOINT_UNITS, POSE_UNIT, joint_columns
from leanretarget.fields import mapping, positive_int, unit_axis
from leanretarget.physics_retarget.tracking.terms.contacts import (
    contact_sensor_extra_forward_from_mapping,
)
from leanretarget.physics_retarget.tracking.terms.control import (
    ActionScaleOptions,
    build_action_scale_contract,
)
from leanretarget.physics_retarget.tracking.terms.observation import (
    HISTORY_LENGTHS,
    SELECTION_FIELDS,
    layout_from_contract,
    observation_uses_target_history,
)
from leanretarget.physics_retarget.tracking.terms.reward import (
    REWARD_EXTENSION_FIELDS,
    RewardExtensions,
    RewardParameters,
    reward_extensions_from_mapping,
    reward_weights_from_mapping,
)

TASK_SPEC_SCHEMA = "leanretarget.rl_tracking_task_spec.v5"
# v4 and older layouts are rejected explicitly: reset settings already used the
# lifecycle vocabulary, but artifacts persisted before the vocabulary unification
# must be replayed and evaluated with the code that trained them.


@dataclass(frozen=True, slots=True)
class TrackingPartProgram:
    """One part's local/world points and world-frame reference orientations (wxyz)."""

    body_name: str
    point_names: tuple[str, ...]
    local_positions: np.ndarray
    world_positions: np.ndarray
    world_quaternions: np.ndarray
    object_instance_id: str = ""


@dataclass(frozen=True, slots=True)
class TrackingTaskProgram:
    """Finite reference arrays and scene bindings for one managed task job."""

    spec_path: Path
    scene_xml: Path
    scene_manifest: Path
    initial_keyframe: str
    sim_dt: float
    task_fps: float
    control_decimation: int
    episode_seconds: float
    max_episode_steps: int
    action_scales: np.ndarray
    action_contract: Mapping[str, object]
    root_drop_limit_m: float
    reward_scales: Mapping[str, float]
    timestamps: np.ndarray
    robot_joint_names: tuple[str, ...]
    robot_joint_units: tuple[str, ...]
    robot_joint_groups: Mapping[str, tuple[str, ...]]
    fingertip_bodies: tuple[str, ...]
    observation_contract: Mapping[str, object]
    lifecycle: Mapping[str, object]
    phase_six: Mapping[str, object]
    robot_q: np.ndarray
    robot_dq: np.ndarray
    object_instance_id: str
    object_root_body: str
    object_root_joint: str
    object_joint_names: tuple[str, ...]
    object_root_pose: np.ndarray
    object_root_twist: np.ndarray
    object_q: np.ndarray
    object_dq: np.ndarray
    tracking_parts: Mapping[str, TrackingPartProgram]
    object_roots: tuple[tuple[str, str, str], ...] = ()

    reward_parameters: RewardParameters = RewardParameters()
    reward_extensions: RewardExtensions = RewardExtensions()
    wrist_body_names: tuple[str, ...] = ()
    wrist_target_pose: np.ndarray | None = None
    # One group per fingertip; each group sums netforce over the table geoms.
    table_sensor_names: tuple[tuple[str, ...], ...] = ()
    table_contact_force_threshold_n: float = 10.0
    object_orientation_threshold_deg: float = 30.0
    object_deviation_enabled: bool = True
    object_orientation_enabled: bool = True
    object_joint_enabled: bool = True
    object_joint_threshold_deg: float = 30.0
    # Hand checks against the kinematic reference; None disables a check.
    fingertip_deviation_threshold_m: float | None = None
    wrist_deviation_threshold_m: float | None = None
    wrist_orientation_threshold_deg: float | None = None
    wrist_local_pose: np.ndarray | None = None
    # A fixed-mount arm names its root body and pose; pose arms hang from servo-driven free
    # joints instead (``pose_servos``: joint -> body and gains, h2r's semantics).
    robot_root_body: str | None = "base"
    fixed_root_pose: np.ndarray | None = None
    pose_servos: Mapping[str, Mapping[str, object]] = dataclasses.field(default_factory=dict)
    contact_reference: Mapping[str, object] | None = None
    contact_sensor_bindings: tuple[Mapping[str, object], ...] = ()
    # FlashCHORD contact reward: reference link contacts and sensor bindings, when enabled.
    flashchord_contact: object | None = None
    contact_sensor_extra_forward: bool = False
    action_base_q: np.ndarray | None = None
    action_base_wrist_pose: np.ndarray | None = None
    source_timestamps: np.ndarray | None = None
    # Per object root: contact sensors against static supports (lift-gated disturbance).
    object_support_sensor_names: tuple[tuple[str, ...], ...] = ()
    # A robot hand the task does not use: in the scene, outside the robot joints, held at
    # these constant q-layout positions (actuator targets and pose-servo targets).
    parked_joint_names: tuple[str, ...] = ()
    parked_joint_units: tuple[str, ...] = ()
    parked_q: np.ndarray | None = None
    # The sequence starts with the velocity of the demonstration instead of at rest. Stored as
    # clock.start_moving.
    demo_initial_velocity: bool = False
    # Unit axis in the object frame; rotation errors of the objects about it are ignored. Stored
    # as target.symmetry_axis.
    ignored_rotation_axis: tuple[float, float, float] | None = None

    @property
    def object_root_bodies(self):
        return tuple(root[1] for root in self.object_roots) or (self.object_root_body,)

    @property
    def object_root_joints(self):
        return tuple(root[2] for root in self.object_roots) or (self.object_root_joint,)

    @property
    def object_point_counts(self):
        ids = tuple(root[0] for root in self.object_roots)
        if len(ids) <= 1:
            return (sum(len(p.point_names) for p in self.tracking_parts.values()),)
        return tuple(sum(len(p.point_names) for p in self.tracking_parts.values()
                         if p.object_instance_id == name) for name in ids)

    @property
    def object_part_counts(self):
        ids = tuple(root[0] for root in self.object_roots)
        if len(ids) <= 1:
            return (len(self.tracking_parts),)
        return tuple(sum(p.object_instance_id == name for p in self.tracking_parts.values())
                     for name in ids)

    @property
    def has_action_reference(self) -> bool:
        return self.action_base_q is not None

    def action_base(self, indices, *, terminal_observation=False):
        """Return interval controls; only terminal observations may hold the last base."""
        if not self.has_action_reference:
            return self.robot_q[indices], self.wrist_reference[indices]
        indices = np.asarray(indices)
        if terminal_observation:
            indices = np.minimum(indices, self.frame_count - 2)
        if np.any(indices < 0) or np.any(indices >= self.frame_count - 1):
            raise ValueError("action reference has no control for the terminal state")
        return self.action_base_q[indices], self.action_base_wrist_pose[indices]

    @property
    def hand_termination_active(self) -> bool:
        return any(
            value is not None for value in (
                self.fingertip_deviation_threshold_m, self.wrist_deviation_threshold_m,
                self.wrist_orientation_threshold_deg,
            )
        )

    def reference_body_positions(self, bodies) -> np.ndarray:
        """World positions (frames, bodies, 3) of scene bodies at the kinematic reference q."""
        import mujoco

        from leanretarget.physics_retarget.tracking.terms.joint_layout import model_columns

        model = mujoco.MjModel.from_xml_path(str(self.scene_xml))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key(self.initial_keyframe).id)
        ids = [model.body(name).id for name in bodies]
        columns, _ = model_columns(model, self.robot_joint_names)
        positions = np.empty((len(self.robot_q), len(ids), 3))
        for frame, q in enumerate(self.robot_q):
            data.qpos[columns] = q
            mujoco.mj_kinematics(model, data)
            positions[frame] = data.xpos[ids]
        return positions

    @property
    def wrist_reference(self) -> np.ndarray:
        frames = self.wrist_target_pose.shape[0]
        return self.wrist_target_pose.reshape(frames, -1)

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(self.action_contract.get("action_names", self.robot_joint_names))

    @property
    def frame_count(self) -> int:
        """Return the common task-clock frame count.

        Args:
            None.

        Returns:
            Number of reference frames.
        """
        return int(self.timestamps.size)

    @property
    def residual_scale(self) -> np.ndarray:
        """Return the named residual scale vector for the actuator order."""
        return self.action_scales


def load_task_program(path: str | Path) -> TrackingTaskProgram:
    """Load and validate one job-local TRACKING task program.

    Args:
        path: Explicit task-spec path.

    Returns:
        Fully validated finite task program with detached NumPy arrays.
    """
    spec_path = _resolve_spec_path(path)
    spec = _read_object(spec_path)
    schema = spec.get("schema_version")
    if schema != TASK_SPEC_SCHEMA:
        raise ValueError(
            f"unsupported TRACKING UniLab task-spec schema {schema!r}; "
            f"this code writes {TASK_SPEC_SCHEMA!r} and rejects older layouts, "
            "so replay or evaluate older artifacts with the commit that trained them"
        )
    expected_keys = {
        "schema_version",
        "scene",
        "clock",
        "environment",
        "control",
        "observation",
        "termination",
        "reward",
        "robot",
        "target_object",
        "arrays_file",
    }
    if "contact_sensor" in spec:
        expected_keys.add("contact_sensor")
    expected_keys.update({"lifecycle", "domain_randomization"})
    if "action_reference" in spec:
        expected_keys.add("action_reference")
    if set(spec) != expected_keys:
        raise ValueError("TRACKING task spec must contain exactly the declared schema fields")
    root = spec_path.parent
    reward = mapping(spec["reward"], "reward")
    reward_extensions = reward_extensions_from_mapping(
        {key: value for key, value in reward.items() if key in REWARD_EXTENSION_FIELDS}
    )
    arrays_path = _resolve_local_path(root, spec["arrays_file"], "arrays_file")
    with np.load(arrays_path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    scene = mapping(spec["scene"], "scene")
    clock = mapping(spec["clock"], "clock")
    environment = mapping(
        spec.get(
            "environment",
            {
                "control_decimation": 1,
                "episode_seconds": 1.0,
            },
        ),
        "environment",
    )
    control = mapping(spec["control"], "control")
    if control.get("control_mode") == "floating_root_wrench":
        raise ValueError(
            "floating-root single-hand task specs are no longer supported; rebuild the task"
        )
    termination = mapping(spec["termination"], "termination")
    for name in ("object_deviation_enabled", "object_orientation_enabled", "object_joint_enabled"):
        if name in termination and type(termination[name]) is not bool:
            raise TypeError(f"termination.{name} must be boolean")
    lifecycle = _lifecycle_contract(
        spec["lifecycle"]
    )
    phase_six = _phase_six_contract(spec.get("domain_randomization"))
    robot = mapping(spec["robot"], "robot")
    target = mapping(spec["target_object"], "target_object")
    timestamps = _array(arrays, _string(clock.get("timestamps_key"), "clock.timestamps_key"))
    _validate_clock(timestamps, clock, interval_controls=True)
    source_timestamps = None
    if "source_timestamps_key" in clock:
        source_timestamps = _array(arrays, clock["source_timestamps_key"])
        if (
            source_timestamps.shape != timestamps.shape
            or not np.isfinite(source_timestamps).all()
            or np.any(np.diff(source_timestamps) <= 0)
        ):
            raise ValueError("invalid saved source timestamps")
    control_decimation, episode_seconds = _validate_environment(environment)
    robot_joint_names = _names(robot.get("joint_names"), "robot.joint_names")
    observation_contract, recovery = _observation_contract(
        spec.get("observation", {}), robot_joint_names,
        recovery_observation=lifecycle["recovery_observation"],
    )
    lifecycle = {**lifecycle, "recovery_observation": recovery}
    sides = tuple(str(component["hand_side"]) for component in observation_contract["components"])
    if (observation_contract["action_base"] == "action_reference_controls") != (
        "action_reference" in spec
    ):
        raise ValueError("action-base observation source differs from saved task arrays")
    robot_joint_units = _strings(
        observation_contract["robot_joint_units"], "observation.robot_joint_units"
    )
    raw_groups = mapping(observation_contract["joint_groups"], "observation.joint_groups")
    robot_joint_groups = {
        name: _names(raw_groups[name], f"observation.joint_groups.{name}", allow_empty=True)
        for name in ("wrist", "hand")
    }
    fingertip_bodies = _names(
        observation_contract["fingertip_bodies"], "observation.fingertip_bodies", allow_empty=True
    )
    q_width, v_width = _layout_widths(robot_joint_units)
    robot_q = _frame_array(arrays, robot.get("q_key"), timestamps.size, q_width, "robot.q")
    robot_dq = _frame_array(arrays, robot.get("dq_key"), timestamps.size, v_width, "robot.dq")
    _require_unit_poses(robot_q, robot_joint_units, "robot.q")
    object_joint_names = _names(
        target.get("joint_names"), "target_object.joint_names", allow_empty=True
    )
    if observation_contract["object_joint_count"] != len(object_joint_names):
        raise ValueError("observation object joint count differs from task object")
    roots = tuple(
        tuple(_string(root.get(key), f"target_object.{key}")
              for key in ("instance_id", "root_body", "root_joint"))
        for root in target.get("roots", [target])
    )
    if not roots or any(len({r[i] for r in roots}) != len(roots) for i in range(3)):
        raise ValueError("object root bindings must be nonempty and unique")
    if observation_contract.get("object_count", 1) != len(roots):
        raise ValueError("observation object count differs from task roots")
    support_sensor_names = _support_sensor_names(
        target.get("support_sensor_names"), len(roots), phase_six
    )
    object_root_pose = _array(arrays, target["root_pose_key"])
    object_root_twist = _array(arrays, target["root_twist_key"])
    root_shape = (timestamps.size,) + ((len(roots),) if len(roots) > 1 else ())
    if object_root_pose.shape != (*root_shape, 7) or object_root_twist.shape != (*root_shape, 6):
        raise ValueError("object root arrays differ from clock and root bindings")
    object_q = _frame_array(
        arrays, target.get("q_key"), timestamps.size, len(object_joint_names), "target_object.q"
    )
    object_dq = _frame_array(
        arrays, target.get("dq_key"), timestamps.size, len(object_joint_names), "target_object.dq"
    )
    tracking_parts = _tracking_parts(target.get("tracking_parts"), arrays, timestamps.size)
    if len(roots) > 1:
        if set(part.object_instance_id for part in tracking_parts.values()) != {
            r[0] for r in roots
        }:
            raise ValueError("tracking parts must cover every object root")
        tracking_parts = {
            name: part for root in roots for name, part in tracking_parts.items()
            if part.object_instance_id == root[0]
        }
    action_scales, action_contract = _action_contract(
        control, robot_joint_names, robot_joint_units, robot_joint_groups["wrist"]
    )
    reward_scales = reward_weights_from_mapping(
        {
            key: value
            for key, value in reward.items()
            if key not in REWARD_EXTENSION_FIELDS | {"parameters"}
        }
    )
    if (reward_extensions.joint_target_acceleration
            and "joint_target_scales" not in observation_contract):
        raise ValueError("joint target acceleration requires joint target normalization scales")
    reward_parameters = RewardParameters(
        **mapping(reward.get("parameters", {}), "reward.parameters")
    )
    contact_reference = _contact_reference(
        target.get("contact_reference"), arrays, timestamps.size, reward_extensions.contact_active
    )
    contact_sensor_bindings = _contact_sensor_bindings(robot.get("contact_sensor_bindings", ()))
    flashchord_contact = None
    if reward_extensions.contact_flashchord_active:
        from leanretarget.physics_retarget.tracking.terms.flashchord_contact import (
            flashchord_program_from_spec,
        )

        flashchord_contact = flashchord_program_from_spec(
            target.get("flashchord_contact"),
            robot.get("flashchord_contact_sensor_bindings", ()),
            arrays,
            timestamps.size,
        )
    if contact_reference is not None:
        shape = contact_reference["contact"].shape
        if any(
            binding[key] >= shape[index]
            for binding in contact_sensor_bindings
            for key, index in (("hand", 1), ("part", 2), ("group", 3))
        ):
            raise ValueError("contact sensor binding index exceeds contact reference dimensions")
    wrist_body_names = tuple(str(name) for name in robot.get("wrist_body_names", ()))
    wrist_target_key = target.get("wrist_target_pose_key")
    wrist_target_pose = None
    if wrist_body_names:
        if len(wrist_body_names) != len(sides) or not isinstance(wrist_target_key, str):
            raise ValueError("task wrist bodies and target poses must match the selected layout")
        wrist_target_pose = _frame_array(
            arrays,
            wrist_target_key,
            timestamps.size,
            7 * len(sides),
            "target_object.wrist_target_pose",
        ).reshape(timestamps.size, len(sides), 7)
    # Specs saved before per-geom table sensors list one bare name per fingertip.
    table_sensor_names = tuple(
        (names,) if isinstance(names, str) else tuple(str(name) for name in names)
        for names in robot.get("table_sensor_names", ())
    )
    action_base_q = action_base_wrist_pose = None
    if "action_reference" in spec:
        action = mapping(spec["action_reference"], "action_reference")
        if timestamps.size < 2:
            raise ValueError("action reference requires virtual-wrist position intervals")
        action_base_q = _frame_array(
            arrays,
            action.get("controls_key"),
            timestamps.size - 1,
            q_width,
            "action reference controls",
        )
        _require_unit_poses(action_base_q, robot_joint_units, "action reference controls")
        action_base_wrist_pose = _frame_array(
            arrays,
            action.get("wrist_pose_key"),
            timestamps.size - 1,
            7 * len(sides),
            "action reference wrist pose",
        )
    wrist_local_pose = None
    if wrist_body_names:
        raw_local_pose = robot.get("wrist_local_pose")
        if not isinstance(raw_local_pose, Mapping) or set(raw_local_pose) != set(sides):
            raise ValueError("task wrist local poses must match the selected sides")
        wrist_local_pose = np.asarray(
            [
                [
                    *raw_local_pose[side]["xyz"],
                    *raw_local_pose[side]["wxyz"],
                ]
                for side in sides
            ],
            dtype=np.float64,
        )
        if wrist_local_pose.shape != (len(sides), 7):
            raise ValueError("wrist local poses must contain one pose per wrist")
    pose_joints = tuple(
        name for name, unit in zip(robot_joint_names, robot_joint_units, strict=True)
        if unit == POSE_UNIT
    )
    parked_joint_names, parked_joint_units, parked_q = (), (), None
    if "parked" in robot:
        parked = mapping(robot["parked"], "robot.parked")
        parked_joint_names = _names(parked.get("joint_names"), "robot.parked.joint_names")
        parked_joint_units = _strings(parked.get("joint_units"), "robot.parked.joint_units")
        parked_q = np.asarray(parked.get("q"), dtype=np.float64)
        if (
            set(parked_joint_names) & set(robot_joint_names)
            or len(parked_joint_units) != len(parked_joint_names)
            or set(parked_joint_units) - set(JOINT_UNITS)
            or parked_q.shape != (_layout_widths(parked_joint_units)[0],)
            or not np.isfinite(parked_q).all()
        ):
            raise ValueError("robot.parked must give finite q-layout positions of other joints")
        _require_unit_poses(parked_q[None], parked_joint_units, "robot.parked.q")
    pose_servos = dict(mapping(robot.get("pose_servos", {}), "robot.pose_servos"))
    parked_poses = {
        name for name, unit in zip(parked_joint_names, parked_joint_units, strict=True)
        if unit == POSE_UNIT
    }
    if set(pose_servos) != set(pose_joints) | parked_poses:
        raise ValueError("every robot pose joint needs exactly one pose servo")
    fixed_root_pose = None
    if "fixed_root_pose" in robot:
        fixed_root_pose = np.asarray(robot["fixed_root_pose"], dtype=np.float64)
        wrist_poses = fixed_root_pose.reshape(-1, 7) if fixed_root_pose.size % 7 == 0 else None
        if (
            wrist_poses is None
            or len(wrist_poses) != len(sides)
            or not np.isfinite(fixed_root_pose).all()
            or not np.isclose(np.linalg.norm(wrist_poses[:, 3:], axis=-1), 1.0).all()
        ):
            raise ValueError("fixed robot root must have a finite pose and unit quaternion")
    elif not pose_joints:
        raise ValueError("a robot without pose joints needs its fixed root pose")
    if control.get("control_mode") != "joint_position_residual":
        raise ValueError("tracking program requires joint position control")
    ignored_rotation_axis = unit_axis(target.get("symmetry_axis"))
    if ignored_rotation_axis is not None and object_joint_names:
        raise ValueError("ignore_object_axis_rotation_error needs rigid objects")
    return TrackingTaskProgram(
        action_base_q=action_base_q,
        action_base_wrist_pose=action_base_wrist_pose,
        robot_root_body=(
            str(robot.get("root_body", "base")) if fixed_root_pose is not None else None
        ),
        fixed_root_pose=fixed_root_pose,
        pose_servos=pose_servos,
        spec_path=spec_path,
        scene_xml=_resolve_local_path(root, scene.get("scene_xml"), "scene.scene_xml"),
        scene_manifest=_resolve_local_path(
            root, scene.get("scene_manifest"), "scene.scene_manifest"
        ),
        initial_keyframe=_string(scene.get("initial_keyframe"), "scene.initial_keyframe"),
        sim_dt=_positive_float(clock.get("sim_dt"), "clock.sim_dt"),
        task_fps=_positive_float(clock.get("task_fps"), "clock.task_fps"),
        source_timestamps=source_timestamps,
        control_decimation=control_decimation,
        episode_seconds=episode_seconds,
        max_episode_steps=positive_int(clock.get("max_episode_steps"), "clock.max_episode_steps"),
        action_scales=action_scales,
        action_contract=action_contract,
        root_drop_limit_m=_positive_float(
            termination.get(
                "object_deviation_threshold_m", termination.get("root_drop_limit_m", 0.05)
            ),
            "termination.object_deviation_threshold_m",
        ),
        table_contact_force_threshold_n=_positive_float(
            termination.get("table_contact_force_threshold_n", 10.0),
            "termination.table_contact_force_threshold_n",
        ),
        object_orientation_threshold_deg=_positive_float(
            termination.get("object_orientation_threshold_deg", 30.0),
            "termination.object_orientation_threshold_deg",
        ),
        object_deviation_enabled=termination.get("object_deviation_enabled", True),
        object_orientation_enabled=termination.get("object_orientation_enabled", True),
        object_joint_enabled=termination.get("object_joint_enabled", True),
        object_joint_threshold_deg=_positive_float(
            termination.get("object_joint_threshold_deg", 30.0),
            "termination.object_joint_threshold_deg",
        ),
        **{
            name: _positive_float(termination[name], f"termination.{name}")
            for name in (
                "fingertip_deviation_threshold_m", "wrist_deviation_threshold_m",
                "wrist_orientation_threshold_deg",
            )
            if name in termination
        },
        reward_scales=reward_scales,
        reward_parameters=reward_parameters,
        reward_extensions=reward_extensions,
        timestamps=timestamps,
        robot_joint_names=robot_joint_names,
        robot_joint_units=robot_joint_units,
        robot_joint_groups=robot_joint_groups,
        fingertip_bodies=fingertip_bodies,
        observation_contract=observation_contract,
        lifecycle=lifecycle,
        phase_six=phase_six,
        robot_q=robot_q,
        robot_dq=robot_dq,
        object_roots=roots,
        object_instance_id=roots[0][0] if len(roots) == 1 else "",
        object_root_body=roots[0][1] if len(roots) == 1 else "",
        object_root_joint=roots[0][2] if len(roots) == 1 else "",
        object_joint_names=object_joint_names,
        object_root_pose=object_root_pose,
        object_root_twist=object_root_twist,
        object_q=object_q,
        object_dq=object_dq,
        tracking_parts=tracking_parts,
        wrist_body_names=wrist_body_names,
        wrist_target_pose=wrist_target_pose,
        table_sensor_names=table_sensor_names,
        wrist_local_pose=wrist_local_pose,
        contact_reference=contact_reference,
        contact_sensor_bindings=contact_sensor_bindings,
        flashchord_contact=flashchord_contact,
        contact_sensor_extra_forward=contact_sensor_extra_forward_from_mapping(
            spec.get("contact_sensor", {})
        ),
        object_support_sensor_names=support_sensor_names,
        parked_joint_names=parked_joint_names,
        parked_joint_units=parked_joint_units,
        parked_q=parked_q,
        demo_initial_velocity=clock.get("start_moving", False),
        ignored_rotation_axis=ignored_rotation_axis,
    )


def _resolve_spec_path(path: str | Path | None) -> Path:
    """Resolve the explicitly supplied task specification.

    Args:
        path: Explicit task-spec path.

    Returns:
        Existing absolute task-spec path.
    """
    raw = path
    if raw is None or not str(raw).strip():
        raise ValueError("task_spec_path must name a TRACKING task spec")
    result = Path(raw).expanduser().resolve()
    if not result.is_file():
        raise FileNotFoundError(f"TRACKING task spec does not exist: {result}")
    return result


def _read_object(path: Path) -> dict[str, object]:
    """Read one JSON object from disk.

    Args:
        path: Existing JSON file path.

    Returns:
        Parsed JSON object.
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"task spec must be a JSON object: {path}")
    return value


def _resolve_local_path(root: Path, value: object, label: str) -> Path:
    """Resolve one required job-local path without permitting parent traversal.

    Args:
        root: Job directory containing the task spec.
        value: Relative path from the JSON spec.
        label: Field name used in errors.

    Returns:
        Existing resolved path inside ``root``.
    """
    relative = Path(_string(value, label))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must remain inside the task job")
    result = (root / relative).resolve()
    if root not in result.parents or not result.is_file():
        raise FileNotFoundError(f"{label} does not name an existing task-local file: {relative}")
    return result


def _tracking_parts(
    value: object, arrays: Mapping[str, np.ndarray], frame_count: int
) -> dict[str, TrackingPartProgram]:
    """Validate named part-local point sets and their world-space trajectories.

    Args:
        value: JSON mapping of named tracking part records.
        arrays: Loaded finite task-array archive.
        frame_count: Required shared trajectory length.

    Returns:
        Mapping from stable object-part names to tracking programs.
    """
    parts = mapping(value, "target_object.tracking_parts")
    result: dict[str, TrackingPartProgram] = {}
    for part_name, raw in parts.items():
        name = _string(part_name, "tracking part name")
        part = mapping(raw, f"tracking part {name}")
        if "world_quaternions_key" not in part:
            raise ValueError(
                f"tracking part {name!r} lacks reference orientations; "
                "regenerate the native task job"
            )
        if set(part) - {"object_instance_id"} != {
            "body_name",
            "point_names",
            "local_positions_key",
            "world_positions_key",
            "world_quaternions_key",
        }:
            raise ValueError(f"tracking part {name!r} has unsupported fields")
        names = _names(part["point_names"], f"tracking part {name}.point_names", allow_empty=True)
        local = _array(arrays, _string(part["local_positions_key"], "local_positions_key"))
        world = _array(arrays, _string(part["world_positions_key"], "world_positions_key"))
        if local.shape != (len(names), 3):
            raise ValueError(f"tracking part {name!r} local positions do not match point names")
        if world.shape != (frame_count, len(names), 3):
            raise ValueError(f"tracking part {name!r} world positions do not match task clock")
        result[name] = TrackingPartProgram(
            object_instance_id=part.get("object_instance_id", ""),
            body_name=_string(part["body_name"], f"tracking part {name}.body_name"),
            point_names=names,
            local_positions=local,
            world_positions=world,
            world_quaternions=_frame_array(
                arrays,
                part["world_quaternions_key"],
                frame_count,
                4,
                f"tracking part {name}.world_quaternions",
            ),
        )
    return result


def _contact_reference(
    value: object,
    arrays: Mapping[str, np.ndarray],
    frame_count: int,
    required: bool,
) -> Mapping[str, object] | None:
    """Load the optional typed contact arrays persisted by scene materialization."""
    if value is None:
        if required:
            raise ValueError("active contact reward requires target_object.contact_reference")
        return None
    record = mapping(value, "target_object.contact_reference")
    expected = {
        "contact_key",
        "valid_key",
        "point_local_key",
        "hand_sides",
        "part_names",
        "group_names",
    }
    if set(record) != expected:
        raise ValueError("contact reference fields changed")
    contact = _bool_array(arrays, _string(record["contact_key"], "contact_key"))
    valid = _bool_array(arrays, _string(record["valid_key"], "valid_key"))
    points = _array(arrays, _string(record["point_local_key"], "point_local_key"))
    if contact.ndim != 4 or contact.shape[0] != frame_count or valid.shape != contact.shape:
        raise ValueError("contact arrays must have shape (T, H, P, G)")
    hand_sides = _names(record["hand_sides"], "contact hand sides")
    part_names = _names(record["part_names"], "contact part names")
    group_names = _names(record["group_names"], "contact group names")
    if (
        len(hand_sides) != contact.shape[1]
        or len(part_names) != contact.shape[2]
        or len(group_names) != contact.shape[3]
    ):
        raise ValueError("contact reference names do not match array dimensions")
    if points.shape != (*contact.shape, 3):
        raise ValueError("contact points must have shape (T, H, P, G, 3)")
    return {
        "contact": contact,
        "valid": valid,
        "point_local": points,
        "hand_sides": hand_sides,
        "part_names": part_names,
        "group_names": group_names,
    }


def _contact_sensor_bindings(value: object) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("robot.contact_sensor_bindings must be a sequence")
    result = []
    for item in value:
        entry = mapping(item, "contact sensor binding")
        if set(entry) != {"name", "hand", "part", "group"}:
            raise ValueError("contact sensor binding fields changed")
        if not isinstance(entry["name"], str) or any(
            isinstance(entry[key], bool) or int(entry[key]) < 0 for key in ("hand", "part", "group")
        ):
            raise ValueError("contact sensor binding indices must be nonnegative")
        result.append(
            {
                "name": str(entry["name"]),
                "hand": int(entry["hand"]),
                "part": int(entry["part"]),
                "group": int(entry["group"]),
            }
        )
    return tuple(result)


def _validate_clock(
    timestamps: np.ndarray, clock: Mapping[str, object], *, interval_controls: bool = False
) -> None:
    """Check that the persisted clock has the declared positive frame count.

    Args:
        timestamps: Task timestamp vector loaded from the array archive.
        clock: JSON clock record.

    Returns:
        None.
    """
    # Specs saved before December 2026 name the time scaling, which no longer exists.
    if clock.get("time_scaling_mode", "none") != "none":
        raise ValueError("task specs on a rescaled clock are not supported")
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError("task timestamps must be a non-empty vector")
    if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0.0):
        raise ValueError("task timestamps must be strictly increasing")
    frame_count = positive_int(clock.get("frame_count"), "clock.frame_count")
    if interval_controls and frame_count < 2:
        raise ValueError("joint-position reference requires at least two state frames")
    if frame_count != timestamps.size:
        raise ValueError("clock frame_count does not match task timestamps")
    max_episode_steps = positive_int(clock.get("max_episode_steps"), "clock.max_episode_steps")
    if max_episode_steps < frame_count - int(interval_controls):
        raise ValueError("clock.max_episode_steps must be at least the reference control count")


def _validate_environment(value: Mapping[str, object]) -> tuple[int, float]:
    """Validate the persisted environment timing profile.

    Args:
        value: Environment mapping from the task specification.

    Returns:
        Control decimation and episode duration.
    """
    expected = {"control_decimation", "episode_seconds"}
    if set(value) != expected:
        raise ValueError("task environment fields changed")
    decimation = positive_int(value["control_decimation"], "environment.control_decimation")
    episode_seconds = _positive_float(value["episode_seconds"], "environment.episode_seconds")
    return decimation, episode_seconds


def _observation_contract(
    value: object, robot_joint_names: tuple[str, ...], *,
    recovery_observation: str | None = None,
) -> tuple[dict[str, object], str | None]:
    """Validate the persisted stage-three observation contract and its recovery column."""
    from leanretarget.physics_retarget.tracking.terms.observation import (
        validate_observation_bias_contract,
    )

    contract = dict(mapping(value, "observation"))
    if contract.get("arm_hand") is not True:
        raise ValueError("task observation contract fields changed: requires the arm-hand layout")
    joint_count, tip_count = len(robot_joint_names), len(contract["fingertip_bodies"])
    q_width, v_width = _layout_widths(
        _strings(contract["robot_joint_units"], "robot joint units")
    )
    expected = {
        "robot_profile",
        "layout",
        "robot_joint_order",
        "robot_joint_units",
        "joint_groups",
        "fingertip_bodies",
        "noise",
        "bias",
        "lag",
        "phase",
        "action_semantics",
        "action_base",
        "normalization",
        "arm_hand",
        "components",
    }
    components = contract["components"]
    if not isinstance(components, list) or not 1 <= len(components) <= 2:
        raise ValueError("arm-hand observation contract requires one or two components")
    wrist_sides = []
    component_tips: list[str] = []
    for component in components:
        entry = mapping(component, "arm-hand observation component")
        if set(entry) != {"component_name", "hand_side", "wrist_frame", "fingertip_bodies"}:
            raise ValueError("arm-hand observation component fields changed")
        tips = _names(entry["fingertip_bodies"], "arm-hand component fingertips")
        if not tips:
            raise ValueError("arm-hand component requires named fingertips")
        component_tips.extend(tips)
        frame = mapping(entry["wrist_frame"], "arm-hand wrist frame")
        _text_frame_body = str(frame.get("tracking_body") or "")
        if not _text_frame_body:
            raise ValueError("arm-hand wrist frame requires a tracking body")
        local = mapping(frame.get("tracking_pose"), "arm-hand wrist tracking pose")
        pose = np.asarray([*local["xyz"], *local["wxyz"]], dtype=np.float64)
        if (
            pose.shape != (7,)
            or not np.isfinite(pose).all()
            or not np.isclose(np.linalg.norm(pose[3:]), 1.0)
        ):
            raise ValueError("arm-hand wrist frame must contain a finite xyz and unit wxyz")
        wrist_sides.append(str(entry["hand_side"]))
    if len(set(wrist_sides)) != len(wrist_sides):
        raise ValueError("arm-hand observation components must use distinct hand sides")
    if tuple(component_tips) != _names(
        contract["fingertip_bodies"], "observation.fingertip_bodies"
    ):
        raise ValueError("arm-hand component fingertips differ from the contract layout")
    expected.add("wrist_target")
    if "object_count" in contract:
        expected.add("object_count")
    expected.update((
        *HISTORY_LENGTHS, *SELECTION_FIELDS, "critic_privileged_terms", "object_joint_count",
    ))
    if observation_uses_target_history(contract) and "joint_target_scales" not in contract:
        raise ValueError("observation target history requires joint target scales")
    if contract["wrist_target"] != "robot_wrist_reference":
        raise ValueError("wrist reward must use the forward kinematics of the reference q")
    if "joint_target_scales" in contract:
        expected.add("joint_target_scales")
        scales = np.asarray(contract["joint_target_scales"], dtype=np.float64)
        if (
            scales.shape != (v_width,)
            or not np.isfinite(scales).all()
            or np.any(scales <= 0)
        ):
            raise ValueError("joint target scales require positive finite arm-hand joint scales")
    if set(contract) != expected:
        raise ValueError("task observation contract fields changed")
    if _names(contract["robot_joint_order"], "observation.robot_joint_order") != robot_joint_names:
        raise ValueError("observation and task robot joint orders differ")
    layout = layout_from_contract(contract, recovery_observation=recovery_observation)
    if contract["layout"] != layout:
        raise ValueError("observation layout differs from the selected contract")
    contract["layout"] = layout
    groups = mapping(contract["joint_groups"], "observation.joint_groups")
    if set(groups) != {"wrist", "hand"}:
        raise ValueError("observation joint groups require wrist and hand")
    grouped = _names(groups["wrist"], "wrist joints") + _names(
        groups["hand"], "hand joints"
    )
    if len(grouped) != joint_count or set(grouped) != set(robot_joint_names):
        raise ValueError("observation joint groups must cover all robot joints")
    units = _strings(contract["robot_joint_units"], "robot joint units")
    if len(units) != joint_count or set(units) - set(JOINT_UNITS):
        raise ValueError("observation joint units must match the joint count")
    if len(_names(contract["fingertip_bodies"], "fingertip bodies")) != tip_count:
        raise ValueError("observation fingertip count differs from the selected layout")
    noise = mapping(contract["noise"], "observation.noise")
    if set(noise) - {"schedule"} != {
        "enabled",
        "object_pos_scale_m",
        "object_joint_scale_rad",
        "object_orientation_scale_rad",
        "robot_joint_pos_noise_scale",
    } or not isinstance(noise["enabled"], bool):
        raise ValueError("observation noise contract fields changed")
    if noise.get("schedule", "step") != "step":
        raise ValueError("observation_noise.schedule must be step")
    scales = noise.get("robot_joint_pos_noise_scale")
    if (
        not isinstance(scales, list)
        or len(scales) != q_width
        or any(not _is_nonnegative_number(scale) for scale in scales)
        or any(
            not _is_nonnegative_number(noise[name])
            for name in (
                "object_pos_scale_m",
                "object_joint_scale_rad",
                "object_orientation_scale_rad",
            )
        )
    ):
        raise ValueError("observation joint noise scales must match the joint count")
    from leanretarget.physics_retarget.tracking.terms.observation import validate_observation_lag

    validate_observation_lag(contract["lag"])
    contract["bias"] = validate_observation_bias_contract(contract["bias"], q_width)
    if contract["phase"] != "timesteps_in_current_demo_over_current_demo_length":
        raise ValueError("observation command phase semantics changed")
    if contract["action_semantics"] not in {
        "executed_joint_position_target", "commanded_joint_position_target",
    }:
        raise ValueError("observation last-action semantics changed")
    if contract["action_base"] not in {"reference_robot_q", "action_reference_controls"}:
        raise ValueError("observation action-base semantics changed")
    if contract["normalization"] != {"actor": "empirical", "critic": "empirical"}:
        raise ValueError("actor and critic empirical normalization must be enabled")
    return dict(contract), recovery_observation


def _lifecycle_contract(value: object) -> Mapping[str, object]:
    """Validate the explicit reset lifecycle."""
    from leanretarget.physics_retarget.tracking.terms.reset import lifecycle_contract_from_profile

    return lifecycle_contract_from_profile(mapping(value, "lifecycle"))


def _phase_six_contract(
    domain_randomization: object,
) -> Mapping[str, object]:
    """Validate the phase-six physical randomization contract."""
    from leanretarget.physics_retarget.tracking.terms.randomization import (
        phase_six_contract_from_profile,
    )

    return phase_six_contract_from_profile({"domain_randomization": domain_randomization})


def _support_sensor_names(
    value: object, root_count: int, phase_six: Mapping[str, object]
) -> tuple[tuple[str, ...], ...]:
    """Lift-gated disturbance needs one list of object/static-support sensors per root."""
    from leanretarget.physics_retarget.tracking.terms.randomization import (
        object_support_sensors_required,
    )

    required = object_support_sensors_required(phase_six)
    if value is None:
        if required:
            raise ValueError("object_force.only_when_lifted requires target_object support sensors")
        return ()
    if not isinstance(value, list) or len(value) != root_count:
        raise ValueError("target_object.support_sensor_names must list sensors per object root")
    names = tuple(_names(item, "object support sensors", allow_empty=True) for item in value)
    if not required:
        raise ValueError("support sensors are authored only for lift-gated disturbance")
    return names


def _layout_widths(joint_units) -> tuple[int, int]:
    """Widths of the q and tangent layouts: seven and six columns per pose joint."""
    pose = sum(unit == POSE_UNIT for unit in joint_units)
    return len(joint_units) + 6 * pose, len(joint_units) + 5 * pose


def _require_unit_poses(values: np.ndarray, joint_units, label: str) -> None:
    """Pose columns of a q-layout array must carry unit quaternions."""
    q_columns, _ = joint_columns(joint_units)
    for unit, column in zip(joint_units, q_columns, strict=True):
        if unit == POSE_UNIT and not np.allclose(
            np.linalg.norm(values[:, column][:, 3:], axis=-1), 1.0, atol=1e-6
        ):
            raise ValueError(f"{label} pose quaternions must have unit length")


def _action_contract(
    value: Mapping[str, object],
    joint_names: tuple[str, ...],
    joint_units: tuple[str, ...],
    arm_joints: tuple[str, ...],
) -> tuple[np.ndarray, Mapping[str, object]]:
    """Validate the named position-residual contract persisted by materialization."""
    if "action_names" in value:
        vector, expected = build_action_scale_contract(
            joint_names, joint_units, arm_joints,
            ActionScaleOptions(
                joint_scales=value["joint_scales"],
                target_lpf_hz=value.get("target_lpf_hz"),
            ),
        )
        if dict(value) != {**expected, "joint_scale_vector": vector.tolist()}:
            raise ValueError("arm-hand action contract differs from its named joint scales")
        return vector, expected
    raise ValueError("task control requires a named joint action contract")


def _frame_array(
    arrays: Mapping[str, np.ndarray], key: object, frame_count: int, width: int, label: str
) -> np.ndarray:
    """Load one finite ``(T, width)`` frame-major array from the archive.

    Args:
        arrays: Loaded task-array archive.
        key: JSON archive key value.
        frame_count: Expected first dimension.
        width: Expected second dimension.
        label: Field name used in validation errors.

    Returns:
        Detached matching array.
    """
    value = _array(arrays, _string(key, f"{label}_key"))
    if value.shape != (frame_count, width):
        raise ValueError(f"{label} must have shape ({frame_count}, {width}), got {value.shape}")
    return value


def _array(arrays: Mapping[str, np.ndarray], key: str) -> np.ndarray:
    """Return a finite array stored under one declared NPZ key.

    Args:
        arrays: Loaded task-array archive.
        key: Required array key.

    Returns:
        Finite float64 array.
    """
    if key not in arrays:
        raise KeyError(f"task array archive lacks {key!r}")
    result = np.asarray(arrays[key], dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"task array {key!r} contains NaN or Inf")
    return result


def _bool_array(arrays: Mapping[str, np.ndarray], key: str) -> np.ndarray:
    if key not in arrays:
        raise KeyError(f"task array archive lacks {key!r}")
    result = np.asarray(arrays[key])
    if result.dtype != np.bool_:
        raise ValueError(f"task array {key!r} must use boolean dtype")
    return result.copy()


def _names(value: object, label: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    """Validate a stable unique sequence of non-empty names.

    Args:
        value: Candidate JSON sequence.
        label: Field name used in validation errors.
        allow_empty: Whether an empty sequence is valid.

    Returns:
        Name tuple preserving JSON order.
    """
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise TypeError(f"{label} must be a list of non-empty strings")
    result = tuple(value)
    if (not allow_empty and not result) or len(set(result)) != len(result):
        raise ValueError(f"{label} must contain unique names")
    return result


def _strings(value: object, label: str) -> tuple[str, ...]:
    """Validate a non-empty sequence of strings while permitting repeated units."""
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise TypeError(f"{label} must be a non-empty list of strings")
    return tuple(value)


def _string(value: object, label: str) -> str:
    """Require one non-empty string.

    Args:
        value: Candidate JSON value.
        label: Field name used in validation errors.

    Returns:
        Non-empty string value.
    """
    if not isinstance(value, str) or not value:
        raise TypeError(f"{label} must be a non-empty string")
    return value


def _positive_float(value: object, label: str, *, allow_zero: bool = False) -> float:
    """Require one finite positive numeric value.

    Args:
        value: Candidate JSON value.
        label: Field name used in validation errors.

    Returns:
        Finite positive float.
    """
    if isinstance(value, bool):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not np.isfinite(result) or result < 0.0 or (result == 0.0 and not allow_zero):
        bound = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} must be finite and {bound}")
    return result


def _is_nonnegative_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return bool(np.isfinite(number) and number >= 0.0)
