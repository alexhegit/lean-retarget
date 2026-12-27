"""Inputs of Lean IK on its target clock, and checks of the solver's output arrays."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from leanretarget.contracts import (
    HAND_KEYPOINT_NAMES,
    ObjectAsset,
    ObjectConvexDecomposition,
    ObjectTrajectory,
    RobotComponentSpec,
)
from leanretarget.contracts.reference import POSE_UNIT, joint_columns
from leanretarget.runtime.temporal import (
    TemporalResamplePlan,
    linear_resample,
    quaternion_slerp_resample,
)


@dataclass(frozen=True, slots=True)
class ComponentInput:
    """One hand's target arrays and robot mapping."""

    component_name: str
    hand_side: str
    component: RobotComponentSpec
    tracking_frames: tuple[Mapping[str, object], ...]  # body and xyz of each MANO21 keypoint
    wrist_tracking: Mapping[str, object]  # calibrated wrist frame: tracking_body, tracking_pose
    hand_keypoints: np.ndarray
    target_wrist_pose: np.ndarray
    validity: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class ObjectInput:
    """One independently posed object and its local geometry."""

    instance_id: str
    asset: ObjectAsset
    collision_resource: ObjectConvexDecomposition
    trajectory: ObjectTrajectory


def select_components(
    components: Mapping[str, RobotComponentSpec],
    hands: Mapping[str, object],
    component_names: tuple[str, ...] | None,
) -> tuple[str, ...]:
    """Select all and only the robot components represented by the demo hands."""
    demo_sides = set(hands)
    if component_names is None:
        selected: list[str] = []
        for side in ("left", "right"):
            if side not in demo_sides:
                continue
            matches = [
                name for name, component in components.items() if component.hand_side == side
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"robot asset must expose exactly one {side!r} hand component for "
                    "lean_ik input-driven selection"
                )
            selected.append(matches[0])
    else:
        selected = list(component_names)
        missing = [name for name in selected if name not in components]
        if missing:
            raise ValueError(
                f"robot asset has no selected component(s) {missing!r}; "
                f"available={sorted(components)!r}"
            )
        selected.sort(key=lambda name: (components[name].hand_side != "left", name))
        selected_sides = {components[name].hand_side for name in selected}
        if selected_sides != demo_sides:
            raise ValueError(
                "lean_ik component_names must match the demo hand sides "
                f"exactly (demo={sorted(demo_sides)!r}, selected={sorted(selected_sides)!r})"
            )
    if len(selected) not in {1, 2}:
        raise ValueError("lean_ik supports one or two input hand components")
    if {components[name].hand_side for name in selected} != demo_sides:
        raise ValueError(
            "lean_ik cannot silently drop a hand from the postprocessed HumanDemo"
        )
    return tuple(selected)


def component_array_key(component_name: str, field: str) -> str:
    return f"component__{component_name}__{field}"


def parking_positions(robot_asset, component):
    """A parked component's positions in its layout (a pose joint takes x, y, z, qw, qx, qy, qz)."""
    pose = robot_asset.configuration.get("parking_pose", {}).get(component.hand_side)
    if pose is None:
        raise ValueError(
            f"{robot_asset.robot_id} needs robot.parking_pose.{component.hand_side} for tasks "
            f"that do not use its {component.hand_side} hand"
        )
    return np.array([
        value for name, unit in zip(component.joint_names, component.joint_units, strict=True)
        for value in (pose[name] if unit == POSE_UNIT else [pose[name]])
    ], dtype=np.float64)


def tracking_frames(
    semantics: Mapping[str, object], component_name: str
) -> tuple[tuple[Mapping[str, object], ...], dict[str, object]]:
    """The MANO21 keypoint frames, in canonical order, and the calibrated wrist frame of a hand."""
    frames = semantics["mano21_tracking_frames"][component_name]
    if set(frames) != set(HAND_KEYPOINT_NAMES):
        raise ValueError("mano21_tracking_frames must cover canonical MANO21")
    points = tuple(frames[name] for name in HAND_KEYPOINT_NAMES)
    wrist = semantics["wrist_tracking"][component_name]
    pose = wrist["tracking_pose"]
    quaternion = np.asarray(pose["wxyz"], dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    values = [*(value for frame in points for value in frame["xyz"]), *pose["xyz"], *quaternion]
    if len(values) != 3 * len(points) + 7 or not np.isfinite(values).all() or norm == 0.0:
        raise ValueError(f"{component_name} tracking frames need finite xyz and wxyz")
    return points, {
        "tracking_body": wrist["tracking_body"],
        "tracking_pose": {"xyz": list(pose["xyz"]), "wxyz": (quaternion / norm).tolist()},
    }


def apply_wrist_offset(wrist_pose: np.ndarray, component: RobotComponentSpec) -> np.ndarray:
    """Map canonical MANO wrist poses to the configured component frame."""
    result = np.asarray(wrist_pose, dtype=np.float64).copy()
    source_orientation = result[:, 3:].copy()
    position_offset = np.asarray(component.wrist_position_offset_xyz, dtype=np.float64)
    orientation_offset = np.asarray(component.wrist_orientation_offset_wxyz, dtype=np.float64)
    result[:, :3] += np.stack(
        [_quat_rotate_vector(quaternion, position_offset) for quaternion in source_orientation]
    )
    result[:, 3:] = np.stack(
        [_quat_multiply(quaternion, orientation_offset) for quaternion in source_orientation]
    )
    result[:, 3:] /= np.linalg.norm(result[:, 3:], axis=1, keepdims=True)
    return np.ascontiguousarray(result)


def _quat_rotate_vector(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    scalar = float(quaternion[0])
    imaginary = quaternion[1:]
    first_cross = np.cross(imaginary, vector)
    return vector + 2.0 * scalar * first_cross + 2.0 * np.cross(imaginary, first_cross)


def _quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.asarray(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )


def resample_pose(values: np.ndarray, plan: TemporalResamplePlan) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    position = linear_resample(source[:, :3], plan)
    orientation = quaternion_slerp_resample(source[:, 3:], plan)
    return np.ascontiguousarray(np.concatenate([position, orientation], axis=1))


def resample_object(trajectory: ObjectTrajectory, plan: TemporalResamplePlan) -> ObjectTrajectory:
    validity = None
    if trajectory.validity is not None:
        source = np.asarray(trajectory.validity, dtype=np.bool_)
        validity = np.ascontiguousarray(source[plan.lower_indices] & source[plan.upper_indices])
    return replace(
        trajectory,
        root_pose=resample_pose(np.asarray(trajectory.root_pose), plan),
        q=linear_resample(np.asarray(trajectory.q), plan),
        validity=validity,
    )


def validate_solver_output(
    arrays: Mapping[str, np.ndarray],
    *,
    frame_count: int,
    component_inputs: tuple[ComponentInput, ...],
) -> None:
    expected: dict[str, tuple[int, ...]] = {
        "solver_cost": (frame_count,),
        "solver_iterations": (frame_count,),
        "solver_success": (frame_count,),
        "minimum_signed_distance_m": (frame_count,),
        "maximum_constraint_violation": (frame_count,),
    }
    for item in component_inputs:
        prefix = item.component_name
        # A pose joint takes seven position columns and has no limits.
        positions, _ = joint_columns(item.component.joint_units)
        joint_count = sum(unit != POSE_UNIT for unit in item.component.joint_units)
        expected.update(
            {
                component_array_key(prefix, "robot_joints"): (frame_count, positions[-1].stop),
                component_array_key(prefix, "robot_keypoints"): (frame_count, 21, 3),
                component_array_key(prefix, "robot_wrist_pose"): (frame_count, 7),
                component_array_key(prefix, "joint_lower_limits"): (joint_count,),
                component_array_key(prefix, "joint_upper_limits"): (joint_count,),
            }
        )
        validity_key = component_array_key(prefix, "validity")
        if validity_key in arrays:
            expected[validity_key] = (frame_count,)
            if np.asarray(arrays[validity_key]).dtype != np.bool_:
                raise TypeError(f"{validity_key} must be boolean")
    if set(arrays) != set(expected):
        raise ValueError(f"lean_ik solver fields differ: {sorted(arrays)}")
    for name, shape in expected.items():
        value = np.asarray(arrays[name])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"lean_ik solver output {name!r} is invalid")
    if np.asarray(arrays["solver_success"]).dtype != np.bool_:
        raise TypeError("lean_ik solver_success must be boolean")
    if not bool(np.all(arrays["solver_success"])):
        raise RuntimeError("lean_ik solver returned an unsuccessful frame")


def timestamp_derivative(
    values: np.ndarray, timestamps: np.ndarray, joint_units: tuple[str, ...] | None = None
) -> np.ndarray:
    """Backward-difference velocity; the first frame repeats the second.

    With ``joint_units``, ``values`` are in the position layout and the result is in the velocity
    layout: a pose joint gets the world linear velocity of its origin and its body-frame angular
    velocity, MuJoCo's qvel of a free joint.
    """
    positions, velocities = joint_columns(joint_units or ("rad",) * values.shape[1])
    result = np.zeros((len(values), velocities[-1].stop if velocities else 0), dtype=np.float64)
    if len(values) > 1:
        step = np.diff(timestamps)[:, None]
        for q, v in zip(positions, velocities, strict=True):
            columns = values[:, q]
            if q.stop - q.start == 1:
                result[1:, v] = np.diff(columns, axis=0) / step
                continue
            rotation = Rotation.from_quat(columns[:, 3:], scalar_first=True)
            result[1:, v.start : v.start + 3] = np.diff(columns[:, :3], axis=0) / step
            turn = (rotation[:-1].inv() * rotation[1:]).as_rotvec()
            result[1:, v.start + 3 : v.stop] = turn / step
        result[0] = result[1]
    return result


def scalar_joint_positions(values, joint_units) -> np.ndarray:
    """The position columns of the scalar joints, which are the joints with limits."""
    positions, _ = joint_columns(joint_units)
    scalar = [q.start for q in positions if q.stop - q.start == 1]
    return np.asarray(values, dtype=np.float64)[:, scalar]


def quaternion_distance_rad(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.ascontiguousarray(2.0 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=1)), 0.0, 1.0)))
