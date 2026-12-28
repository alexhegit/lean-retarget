"""Build one timestamp-aware reference bundle for bench-native TRACKING."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from leanretarget.contracts.reference import JOINT_UNITS, POSE_UNIT, joint_columns
from leanretarget.fields import mapping, read_json, unit_axis
from leanretarget.kinematic_retarget.robot_assets import URDF_FORMATS
from leanretarget.object_kinematics import quaternion_multiply

SCENE_REPRESENTATION_ID = "mjcf"


@dataclass(frozen=True, slots=True)
class SourceWindow:
    """Requested inclusive timestamp window within one kinematic reference."""

    start_s: float | None = None
    end_s: float | None = None

    def __post_init__(self) -> None:
        """Validate finite ordered optional bounds.

        Args:
            None.

        Returns:
            None.
        """
        for label, value in (("start_s", self.start_s), ("end_s", self.end_s)):
            if value is not None and (isinstance(value, bool) or not math.isfinite(float(value))):
                raise ValueError(f"source_window.{label} must be finite or null")
        if self.start_s is not None and self.end_s is not None and self.start_s > self.end_s:
            raise ValueError("source_window.start_s must not exceed end_s")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> SourceWindow:
        """Build one source window from the Explore Hydra mapping.

        Args:
            value: Mapping containing only ``start_s`` and ``end_s``.

        Returns:
            Validated source window.
        """
        unknown = set(value) - {"start_s", "end_s"}
        if unknown:
            raise ValueError(f"unknown source_window options: {sorted(unknown)}")
        return cls(
            start_s=_optional_float(value.get("start_s"), "source_window.start_s"),
            end_s=_optional_float(value.get("end_s"), "source_window.end_s"),
        )


@dataclass(frozen=True, slots=True)
class ReferenceOptions:
    """How the reference is sampled, how it starts, and what of the objects it does not define."""

    task_fps: float = 30.0
    # Start with the velocity of the demonstration instead of at rest.
    demo_initial_velocity: bool = False
    # Unit axis in the object frame; rotation errors of the objects about it are ignored.
    ignored_rotation_axis: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        """Require one positive finite task frequency.

        Args:
            None.

        Returns:
            None.
        """
        if (
            isinstance(self.task_fps, bool)
            or not math.isfinite(float(self.task_fps))
            or self.task_fps <= 0.0
        ):
            raise ValueError("reference.task_fps must be finite and positive")
        if type(self.demo_initial_velocity) is not bool:
            raise TypeError("start_moving must be true or false")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> ReferenceOptions:
        """Build the reference options from the mapping that controllers store.

        Args:
            value: Mapping with ``task_fps`` and, except in older controllers, ``start_moving``
                and ``symmetry_axis`` (the ignored rotation axis).

        Returns:
            Validated reference options.
        """
        # Configurations saved before December 2026 carry the removed time scaling, always off.
        if value.get("time_scaling", {"mode": "none"})["mode"] != "none":
            raise ValueError("the reference clock cannot be rescaled")
        unknown = set(value) - {"time_scaling", "task_fps", "start_moving", "symmetry_axis"}
        if unknown or "task_fps" not in value:
            raise ValueError("reference options are task_fps, start_moving and symmetry_axis")
        raw = value["task_fps"]
        if isinstance(raw, bool):
            raise TypeError("reference.task_fps must be numeric")
        return cls(
            task_fps=float(raw), demo_initial_velocity=value.get("start_moving", False),
            ignored_rotation_axis=unit_axis(value.get("symmetry_axis")),
        )


@dataclass(frozen=True, slots=True)
class ResolvedSourceWindow:
    """Inclusive timestamp request resolved to an exclusive reference slice."""

    requested_start_s: float | None
    requested_end_s: float | None
    start_index: int
    stop_index: int
    start_s: float
    end_s: float

    @property
    def frame_count(self) -> int:
        """Return the number of selected reference states.

        Args:
            None.

        Returns:
            Positive selected reference-state count.
        """
        return self.stop_index - self.start_index

    def to_mapping(self) -> dict[str, object]:
        """Serialize requested bounds and the resolved reference slice.

        Args:
            None.

        Returns:
            JSON-compatible window metadata.
        """
        return {
            "requested": {
                "start_s": self.requested_start_s,
                "end_s": self.requested_end_s,
            },
            "resolved": {
                "start_index": self.start_index,
                "stop_index_exclusive": self.stop_index,
                "frame_count": self.frame_count,
                "start_s": self.start_s,
                "end_s": self.end_s,
            },
        }


@dataclass(frozen=True, slots=True)
class HumanHandReference:
    """Canonical hand targets sampled on the configured task clock."""

    wrist_pose: np.ndarray
    keypoints: np.ndarray


@dataclass(frozen=True, slots=True)
class RobotComponentReference:
    """Named robot component state sampled on the configured task clock."""

    joint_names: tuple[str, ...]
    joint_units: tuple[str, ...]
    q: np.ndarray
    dq: np.ndarray


@dataclass(frozen=True, slots=True)
class ReferenceSourceComponent:
    """Generation-time component semantics retained in reference provenance."""

    hand_side: str
    joint_names: tuple[str, ...]
    joint_units: tuple[str, ...]
    wrist_position_offset_xyz: tuple[float, float, float]
    wrist_orientation_offset_wxyz: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class ObjectTrackingReference:
    """Named local/world tracking points and world-frame part orientations (wxyz)."""

    object_part: str
    point_names: tuple[str, ...]
    local_positions: np.ndarray
    world_positions: np.ndarray
    world_quaternions: np.ndarray


@dataclass(frozen=True, slots=True)
class ObjectTrajectoryReference:
    """Named target-object state and tracking points on the task clock."""

    object_instance_id: str
    asset_id: str
    root_pose: np.ndarray
    root_twist: np.ndarray
    joint_names: tuple[str, ...]
    q: np.ndarray
    dq: np.ndarray
    tracking_parts: Mapping[str, ObjectTrackingReference]


@dataclass(frozen=True, slots=True)
class SceneObjectReference:
    """One lineage-bound object, its geometry and sampled target."""

    asset: object
    collision_resource: object
    point_profile: object
    target: ObjectTrajectoryReference


@dataclass(frozen=True, slots=True)
class TrackingReferenceBundle:
    """Lineage-bound inputs retained for scene assembly and the future task."""

    loaded_artifact: object
    robot_asset: object
    source_components: Mapping[str, ReferenceSourceComponent]
    source_representation_id: str
    source_representation_semantics: Mapping[str, object]
    scene_representation: object
    objects: Mapping[str, SceneObjectReference]
    source_window: ResolvedSourceWindow
    task_fps: float
    task_timestamps: np.ndarray
    query_times: np.ndarray
    human_hands: Mapping[str, HumanHandReference]
    robot_components: Mapping[str, RobotComponentReference]
    mjcf_joint_order: tuple[str, ...]
    lineage: Mapping[str, Mapping[str, object]]
    # Components of a hand the task does not use: held at their constant reference (parking)
    # pose, with no human target. Robot components and the joint order still cover them.
    parked_components: tuple[str, ...] = ()
    demo_initial_velocity: bool = False
    ignored_rotation_axis: tuple[float, float, float] | None = None

    def parked_joint_names(self) -> tuple[str, ...]:
        """Joints of the parked components, in MJCF order."""
        parked = {
            joint for name in self.parked_components
            for joint in self.robot_components[name].joint_names
        }
        return tuple(name for name in self.mjcf_joint_order if name in parked)

    def active_view(self) -> "TrackingReferenceBundle":
        """The bundle of the hands the task uses: what a task-hand-only consumer sees."""
        if not self.parked_components:
            return self
        parked = set(self.parked_joint_names())
        return replace(
            self,
            source_components={
                name: value for name, value in self.source_components.items()
                if name not in self.parked_components
            },
            robot_components={
                name: value for name, value in self.robot_components.items()
                if name not in self.parked_components
            },
            mjcf_joint_order=tuple(n for n in self.mjcf_joint_order if n not in parked),
            parked_components=(),
        )

    def parked_q(self) -> dict[str, float | list[float]]:
        """Each parked joint's constant position: a number, or a pose joint's seven values."""
        result = {}
        for name in self.parked_components:
            component = self.robot_components[name]
            q_columns, _ = joint_columns(component.joint_units)
            for joint, unit, column in zip(
                component.joint_names, component.joint_units, q_columns, strict=True
            ):
                value = np.asarray(component.q[0, column], dtype=np.float64)
                result[joint] = value.tolist() if unit == POSE_UNIT else float(value[0])
        return result

    def _single_object(self):
        if len(self.objects) != 1:
            raise ValueError(
                "this consumer requires one object; use bundle.objects for multi-object scenes"
            )
        return next(iter(self.objects.values()))

    @property
    def object_asset(self):
        return self._single_object().asset

    @property
    def collision_resource(self):
        return self._single_object().collision_resource

    @property
    def object_point_profile(self):
        return self._single_object().point_profile

    @property
    def target_object(self):
        return self._single_object().target

    @property
    def frame_count(self) -> int:
        """Return the task-clock state count.

        Args:
            None.

        Returns:
            Number of task reference states.
        """
        return int(self.task_timestamps.size)

    def to_summary(self) -> dict[str, object]:
        """Describe dynamic names, dimensions, clocks, and lineage.

        Args:
            None.

        Returns:
            JSON-compatible Explore summary without embedding trajectory arrays.
        """
        return {
            "schema_version": "leanretarget.rl_tracking_reference.v1",
            "mode": "Explore",
            "lineage": {name: dict(record) for name, record in self.lineage.items()},
            "source_window": self.source_window.to_mapping(),
            "clock": {
                "task_fps": self.task_fps,
                "task_frame_count": self.frame_count,
                "start_s": float(self.task_timestamps[0]),
                "end_s": float(self.task_timestamps[-1]),
            },
            "canonical_hands": {
                side: {
                    "wrist_pose_shape": list(hand.wrist_pose.shape),
                    "keypoints_shape": list(hand.keypoints.shape),
                }
                for side, hand in self.human_hands.items()
            },
            "robot_components": {
                name: {
                    "joint_names": list(component.joint_names),
                    "joint_units": list(component.joint_units),
                    "q_shape": list(component.q.shape),
                    "dq_shape": list(component.dq.shape),
                }
                for name, component in self.robot_components.items()
            },
            "mjcf_joint_order": list(self.mjcf_joint_order),
            **({"parked_components": list(self.parked_components)}
               if self.parked_components else {}),
            "objects": {instance_id: {
                "instance_id": entry.target.object_instance_id,
                "asset_id": entry.target.asset_id,
                "root_pose_shape": list(entry.target.root_pose.shape),
                "root_twist_shape": list(entry.target.root_twist.shape),
                "joint_names": list(entry.target.joint_names),
                "q_shape": list(entry.target.q.shape),
                "dq_shape": list(entry.target.dq.shape),
                "tracking_parts": {
                    name: {
                        "point_names": list(part.point_names),
                        "local_positions_shape": list(part.local_positions.shape),
                        "world_positions_shape": list(part.world_positions.shape),
                    }
                    for name, part in entry.target.tracking_parts.items()
                },
            } for instance_id, entry in self.objects.items()},
            "velocity_semantics": {
                "joint": "backward_finite_difference_zero_initial",
                "root_twist": (
                    "backward_finite_difference_xyz_relative_rotation_wxyz_zero_initial"
                ),
            },
        }


def resolve_source_window(timestamps: object, requested: SourceWindow) -> ResolvedSourceWindow:
    """Resolve inclusive timestamp bounds against a strictly increasing reference.

    Args:
        timestamps: One-dimensional reference timestamps.
        requested: Optional timestamp bounds.

    Returns:
        Non-empty exclusive slice and its actual endpoint timestamps.
    """
    values = np.asarray(timestamps, dtype=np.float64)
    if (
        values.ndim != 1
        or values.size == 0
        or not np.isfinite(values).all()
        or (values.size > 1 and np.any(np.diff(values) <= 0.0))
    ):
        raise ValueError("reference timestamps must be finite and strictly increasing")
    lower = float(values[0]) if requested.start_s is None else requested.start_s
    upper = float(values[-1]) if requested.end_s is None else requested.end_s
    tolerance = 1.0e-12
    if lower < values[0] - tolerance or upper > values[-1] + tolerance:
        raise ValueError(
            "source_window must remain within reference timestamp bounds "
            f"[{values[0]}, {values[-1]}]"
        )
    start_index = int(np.searchsorted(values, lower, side="left"))
    stop_index = int(np.searchsorted(values, upper, side="right"))
    if start_index >= stop_index:
        raise ValueError("source_window does not select any reference states")
    return ResolvedSourceWindow(
        requested_start_s=requested.start_s,
        requested_end_s=requested.end_s,
        start_index=start_index,
        stop_index=stop_index,
        start_s=float(values[start_index]),
        end_s=float(values[stop_index - 1]),
    )


def build_task_timestamps(
    reference_timestamps: object,
    source_window: SourceWindow,
    task_fps: float,
) -> tuple[ResolvedSourceWindow, np.ndarray]:
    """Resolve a source window and generate its endpoint-preserving task clock.

    Args:
        reference_timestamps: Complete kinematic-reference clock.
        source_window: Requested inclusive timestamp bounds.
        task_fps: Positive configured task frequency.

    Returns:
        Resolved reference slice and uniformly spaced task timestamps, with an
        exact final endpoint when the duration is not an integer period.
    """
    from leanretarget.runtime.temporal import build_temporal_resample_plan

    options = ReferenceOptions(task_fps=task_fps)
    values = np.asarray(reference_timestamps, dtype=np.float64)
    resolved = resolve_source_window(values, source_window)
    selected = values[resolved.start_index : resolved.stop_index]
    plan = build_temporal_resample_plan(selected, options.task_fps)
    return resolved, np.ascontiguousarray(plan.target_timestamps, dtype=np.float64)


def saved_reference_window(source_times: np.ndarray, window: SourceWindow) -> ResolvedSourceWindow:
    """Select saved states on their source clock without interpolation or resampling."""
    bounds = []
    for bound in (window.start_s, window.end_s):
        if bound is None:
            bounds.append(None)
            continue
        matches = np.flatnonzero(np.isclose(source_times, bound, atol=1e-9, rtol=0))
        if len(matches) != 1:
            raise ValueError(
                "saved reference source_window must fall on the saved source time grid"
            )
        # Resolve with matched values so floating-point spelling cannot drop an endpoint.
        bounds.append(float(source_times[matches[0]]))
    resolved = resolve_source_window(source_times, SourceWindow(*bounds))
    if resolved.frame_count < 2:
        raise ValueError("saved reference source_window must include at least one control interval")
    return ResolvedSourceWindow(
        window.start_s, window.end_s, resolved.start_index, resolved.stop_index,
        resolved.start_s, resolved.end_s,
    )


def _resolve_target_object_instance_ids(
    trajectories: Mapping[str, object],
    assets: Mapping[str, object],
    collision_resources: Mapping[str, object],
    point_profiles: Mapping[str, object],
) -> tuple[str, ...]:
    """Resolve the same nonempty object set across input lineage mappings.

    Args:
        trajectories: Kinematic object trajectories keyed by instance id.
        assets: Canonical object assets keyed by instance id.
        collision_resources: Collision resources keyed by instance id.
        point_profiles: TRACKING point profiles keyed by instance id.

    Returns:
        Sorted lineage-bound object instance ids.
    """
    sources = {
        "reference objects": set(trajectories),
        "object assets": set(assets),
        "object collision resources": set(collision_resources),
        "TRACKING object point profiles": set(point_profiles),
    }
    expected_ids = next(iter(sources.values()))
    if not expected_ids or any(ids != expected_ids for ids in sources.values()):
        rendered = ", ".join(
            f"{label}={sorted(ids)!r}" for label, ids in sources.items()
        )
        raise ValueError(
            "TRACKING UniLab requires identical nonempty object sets across input "
            f"lineages; {rendered}"
        )
    return tuple(sorted(expected_ids))


def _validate_reference_to_scene_contract(
    *,
    reference_components: Mapping[str, object],
    current_components: Mapping[str, object],
    scene_representation: object,
) -> tuple[str, ...]:
    """Validate the named scalar-coordinate and wrist-frame bridge to MJCF."""
    reference_units = _component_joint_units(reference_components, "reference")
    current_units = _component_joint_units(current_components, "current robot")
    missing = set(reference_units) - set(current_units)
    extra = set(current_units) - set(reference_units)
    if missing or extra:
        raise ValueError(
            "current MJCF robot joints differ from the named reference; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    incompatible_units = sorted(
        name for name in reference_units if reference_units[name] != current_units[name]
    )
    if incompatible_units:
        raise ValueError(
            "current MJCF robot joint units differ from the named reference: "
            f"{incompatible_units}"
        )

    semantics = mapping(
        getattr(scene_representation, "semantics", None), "current MJCF semantics"
    )
    declared_joint_names = _string_sequence(
        semantics.get("joint_names"), "current MJCF semantic joint_names"
    )
    if set(declared_joint_names) != set(reference_units):
        raise ValueError("current MJCF semantic joints differ from the named reference")

    model_path = Path(getattr(scene_representation, "model_path", ""))
    try:
        root = ET.parse(model_path).getroot()
    except (ET.ParseError, OSError) as error:
        raise ValueError(f"cannot inspect current MJCF model: {model_path}") from error
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("current MJCF model lacks worldbody")
    if worldbody.findall(".//freejoint"):
        raise ValueError("current MJCF robot joints must be named <joint> elements")
    joint_nodes = worldbody.findall(".//joint")
    joint_names = tuple(str(node.get("name") or "") for node in joint_nodes)
    if any(not name for name in joint_names) or len(set(joint_names)) != len(joint_names):
        raise ValueError("current MJCF robot joint names must be non-empty and unique")
    missing = set(reference_units) - set(joint_names)
    extra = set(joint_names) - set(reference_units)
    if missing or extra:
        raise ValueError(
            "current MJCF coordinates differ from the named reference; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    if len(joint_names) != len(reference_units):
        raise ValueError(
            f"current MJCF robot must expose exactly {len(reference_units)} joints"
        )
    for node, name in zip(joint_nodes, joint_names, strict=True):
        joint_type = node.get("type", "hinge")
        if joint_type not in {"hinge", "slide", "free"}:
            raise ValueError(
                f"current MJCF joint {name!r} has unsupported type {joint_type!r}"
            )
        # A free robot joint is a pose joint, commanded by its world pose.
        expected_unit = {"slide": "m", "hinge": "rad", "free": POSE_UNIT}[joint_type]
        if reference_units[name] != expected_unit:
            raise ValueError(
                f"reference unit for MJCF {joint_type} joint {name!r} must be "
                f"{expected_unit!r}"
            )

    body_names = tuple(
        str(node.get("name") or "") for node in worldbody.findall(".//body")
    )
    if any(not name for name in body_names) or len(set(body_names)) != len(body_names):
        raise ValueError("current MJCF body names must be non-empty and unique")
    for name in reference_components:
        frame = semantics["rl_wrist_pose"][name]
        if frame["tracking_body"] not in body_names:
            raise ValueError(f"current MJCF lacks RL wrist body for {name}")
    return joint_names


def _reference_source_contract(
    configuration: Mapping[str, object], representation_id: str, robot_id: str
) -> tuple[dict[str, ReferenceSourceComponent], Mapping[str, object]]:
    """Read generation semantics without resolving or fingerprinting source files."""
    if configuration.get("name") != robot_id:
        raise ValueError("reference provenance robot identity differs from the reference")
    raw_components = mapping(
        configuration.get("components"), "reference provenance robot components"
    )
    components: dict[str, ReferenceSourceComponent] = {}
    for component_name, value in raw_components.items():
        if not isinstance(component_name, str) or not component_name:
            raise ValueError("reference provenance component names must be non-empty strings")
        raw = mapping(value, f"reference provenance component {component_name}")
        hand_side = raw.get("hand_side")
        if hand_side not in {"left", "right"}:
            raise ValueError(
                f"reference provenance component {component_name} has invalid hand_side"
            )
        joint_names = _string_sequence(
            raw.get("joint_names"), f"reference provenance {component_name} joint names"
        )
        joint_units = tuple(raw.get("joint_units", ()))
        if len(joint_units) != len(joint_names) or any(
            unit not in JOINT_UNITS for unit in joint_units
        ):
            raise ValueError(
                f"reference provenance {component_name} joint units must align and use "
                "m, rad or pose_wxyz"
            )
        position = _finite_vector(
            raw.get("wrist_position_offset_xyz"),
            3,
            f"reference provenance {component_name} wrist position offset",
        )
        orientation = _finite_vector(
            raw.get("wrist_orientation_offset_wxyz"),
            4,
            f"reference provenance {component_name} wrist orientation offset",
        )
        if not np.isclose(np.linalg.norm(orientation), 1.0, atol=1.0e-6):
            raise ValueError(
                f"reference provenance {component_name} wrist orientation must be unit wxyz"
            )
        components[component_name] = ReferenceSourceComponent(
            hand_side=str(hand_side),
            joint_names=joint_names,
            joint_units=tuple(str(unit) for unit in joint_units),
            wrist_position_offset_xyz=tuple(position.tolist()),  # type: ignore[arg-type]
            wrist_orientation_offset_wxyz=tuple(orientation.tolist()),  # type: ignore[arg-type]
        )
    representations = mapping(
        configuration.get("representations"),
        "reference provenance robot representations",
    )
    source = mapping(
        representations.get(representation_id),
        f"reference provenance representation {representation_id}",
    )
    if source.get("format") not in (*URDF_FORMATS, "mjcf"):
        raise ValueError("reference provenance source representation must use urdf or mjcf")
    return components, mapping(
        source.get("semantics"), "reference provenance source semantics"
    )


def _component_joint_units(
    components: Mapping[str, object], label: str
) -> dict[str, str]:
    """Return one unique named joint-unit mapping across robot components."""
    result: dict[str, str] = {}
    for component_name, component in components.items():
        names = tuple(getattr(component, "joint_names", ()))
        units = tuple(getattr(component, "joint_units", ()))
        if not names or len(names) != len(units):
            raise ValueError(f"{label} component {component_name!r} joint names/units differ")
        for name, unit in zip(names, units, strict=True):
            if not isinstance(name, str) or not name:
                raise ValueError(f"{label} joint names must be non-empty strings")
            if name in result:
                raise ValueError(f"{label} joint {name!r} appears in multiple components")
            if unit not in JOINT_UNITS:
                raise ValueError(f"{label} joint {name!r} has unsupported unit {unit!r}")
            result[name] = str(unit)
    return result


def _finite_vector(value: object, width: int, label: str) -> np.ndarray:
    """Require one finite fixed-width vector used by a frame bridge."""
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (width,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {width} finite values")
    return result


def load_reference_bundle(
    *,
    reference_path: str | Path,
    source_window: SourceWindow | None = None,
    options: ReferenceOptions | None = None,
    robot_id: str,
    saved_reference=None,
    loaded_reference=None,
) -> TrackingReferenceBundle:
    """Load and resample the complete lineage needed by bench-native TRACKING.

    Args:
        reference_path: Robot kinematic-reference artifact directory or manifest.
        source_window: Optional inclusive timestamp bounds, defaulting to all states.
        options: Task-clock choices for kinematic inputs.
        saved_reference: Validated v2 action product; read its target states without resampling.
        loaded_reference: The already verified artifact at ``reference_path``, if loaded.

    Returns:
        Named canonical, robot, object, and tracking references on one task clock.
    """
    from leanretarget.artifacts import load_robot_kinematic_reference_artifact
    from leanretarget.contracts import object_asset_fingerprint
    from leanretarget.kinematic_retarget.robot_assets import build_configured_robot_asset
    from leanretarget.postprocess_human_demo.processor import (
        fixed_object_point_profile_fingerprint,
    )
    from leanretarget.runtime.temporal import (
        build_temporal_resample_plan,
        linear_resample,
    )

    window = source_window or SourceWindow()
    reference_options = options or ReferenceOptions()
    loaded = loaded_reference or load_robot_kinematic_reference_artifact(
        Path(reference_path).expanduser().resolve()
    )
    reference = loaded.reference
    postprocessed = loaded.source.postprocessed
    demo = postprocessed.demo
    if reference.robot_id != robot_id:
        raise ValueError(f"TRACKING UniLab reference requires robot_id {robot_id!r}")
    if reference.frame != "benchmark_world" or demo.frame != "benchmark_world":
        raise ValueError("TRACKING UniLab inputs must use benchmark_world")
    object_ids = _resolve_target_object_instance_ids(
        reference.objects,
        loaded.source.object_assets,
        loaded.source.object_collision_resources,
        postprocessed.fixed_object_point_profiles,
    )

    source_robot_configuration = mapping(
        reference.provenance.configuration.get("robot_configuration"),
        "reference provenance robot_configuration",
    )
    source_components, source_representation_semantics = _reference_source_contract(
        source_robot_configuration, reference.robot_representation_id, robot_id
    )

    robot_asset = build_configured_robot_asset(source_robot_configuration)
    from leanretarget.h2r.input import validate_task_robot
    validate_task_robot(loaded.source.postprocessed.demo, robot_asset, reference)
    scene_representation = robot_asset.resolve_representation(
        SCENE_REPRESENTATION_ID, format_family="mjcf"
    )

    component_sides = {
        name: component.hand_side for name, component in source_components.items()
    }
    if set(reference.components) != set(component_sides):
        raise ValueError("reference components differ from provenance robot components")
    if set(reference.components) != set(robot_asset.components):
        raise ValueError("current MJCF robot components differ from the reference")
    # A robot hand the task does not use (h2r task hand_sides) is parked: its reference is
    # constant and it has no human target.
    parked_components = tuple(
        name for name, side in component_sides.items() if side not in demo.hands
    )
    for name in parked_components:
        q = np.asarray(reference.components[name].q)
        if np.ptp(q, axis=0).max(initial=0.0) != 0.0:
            raise ValueError(f"{name} is not used by the task but its reference is not constant")
    for component_name, source_component in source_components.items():
        component = reference.components[component_name]
        if component.joint_names != source_component.joint_names:
            raise ValueError(
                f"{component_name} joint order differs from reference provenance"
            )
        if component.joint_units != source_component.joint_units:
            raise ValueError(f"{component_name} joint units differ from reference provenance")
    mjcf_joint_order = _validate_reference_to_scene_contract(
        reference_components=reference.components,
        current_components=robot_asset.components,
        scene_representation=scene_representation,
    )

    provenance_options = mapping(
        reference.provenance.configuration.get("options"),
        "reference provenance options",
    )
    source_target_fps = float(provenance_options.get("target_fps", 0.0))
    if not math.isfinite(source_target_fps) or source_target_fps <= 0.0:
        raise ValueError("reference provenance must record a positive target_fps")
    # The artifact loader has already validated input_window against its source.
    input_window = reference.provenance.configuration.get("input_window")
    lineage_times = demo.timestamps
    if input_window is not None:
        lineage_times = lineage_times[input_window["start"] : input_window["end"]]
    lineage_plan = build_temporal_resample_plan(lineage_times, source_target_fps)
    if lineage_plan.target_timestamps.shape != reference.timestamps.shape or not np.allclose(
        lineage_plan.target_timestamps,
        reference.timestamps,
        atol=1.0e-12,
        rtol=0.0,
    ):
        raise ValueError("reference timestamps differ from the source resample plan")

    if saved_reference is not None:
        saved_reference.validate_source(
            reference, read_json(loaded.path / "manifest.json")["artifact_fingerprint"]
        )
        a = saved_reference.arrays
        if str(a["reference_time_scaling_mode"]) != "none":
            raise ValueError("the action was solved on a rescaled clock")
        if not np.isclose(
            float(a["control_dt_s"]), 1 / reference_options.task_fps, atol=1e-9, rtol=0
        ):
            raise ValueError("action / reference control timestep mismatch; no resampling")
        first = a["reference_robot_dq"][:2]
        if first.any() and first[0].any() != reference_options.demo_initial_velocity:
            raise ValueError(
                "initial_velocity differs from the action retarget; solve the actions again"
            )
        resolved_window = saved_reference_window(a["reference_source_timestamps"], window)
        selected = slice(resolved_window.start_index, resolved_window.stop_index)
        task_timestamps = a["state_timestamps"][selected]
        query_times = a["reference_source_timestamps"][selected]
        # Human geometry is optional visualization data, not a training target here.
        human_hands = {}
        # Saved columns follow the q/v layout of the saved joints (seven/six per pose joint).
        q_columns, v_columns = joint_columns(a["reference_robot_joint_units"])
        columns = {
            name: (q_columns[i], v_columns[i])
            for i, name in enumerate(a["reference_robot_joint_names"])
        }
        robot_components = {}
        for name, component in reference.components.items():
            q_indices = np.concatenate(
                [np.arange(columns[joint][0].start, columns[joint][0].stop)
                 for joint in component.joint_names]
            )
            v_indices = np.concatenate(
                [np.arange(columns[joint][1].start, columns[joint][1].stop)
                 for joint in component.joint_names]
            )
            robot_components[name] = RobotComponentReference(
                joint_names=component.joint_names,
                joint_units=component.joint_units,
                q=a["reference_robot_q"][selected][:, q_indices],
                dq=a["reference_robot_dq"][selected][:, v_indices],
            )
    else:
        resolved_window, task_timestamps = build_task_timestamps(
            reference.timestamps, window, reference_options.task_fps
        )
        selected = slice(resolved_window.start_index, resolved_window.stop_index)
        source_times = np.asarray(reference.timestamps, dtype=np.float64)[selected]
        query_times = task_timestamps
        reference_plan = _target_plan(source_times, query_times)
        human_plan = _target_plan(np.asarray(demo.timestamps, dtype=np.float64), query_times)
        demo_velocity = reference_options.demo_initial_velocity

        def sample_joint(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            values = np.asarray(values, dtype=np.float64)[selected]
            q = linear_resample(values, reference_plan)
            return q, _timestamp_derivative(q, task_timestamps, demo_velocity)

        def sample_pose(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            values = np.asarray(values, dtype=np.float64)[selected]
            pose = _resample_pose(values, reference_plan)
            twist = _pose_twist(pose, task_timestamps, demo_velocity)
            return pose, twist

        human_hands: dict[str, HumanHandReference] = {}
        for name, side in component_sides.items():
            if name in parked_components:
                continue
            hand = demo.hands[side]
            wrist = np.asarray(hand.wrist_pose, dtype=np.float64)
            human_hands[side] = HumanHandReference(
                wrist_pose=_resample_pose(wrist, human_plan),
                keypoints=np.ascontiguousarray(
                    linear_resample(np.asarray(hand.keypoints, dtype=np.float64), human_plan),
                    dtype=np.float64,
                ),
            )

        def sample_component(component) -> tuple[np.ndarray, np.ndarray]:
            """Scalar joints as above; a pose joint slerps and has a body-frame twist."""
            if POSE_UNIT not in component.joint_units:
                return sample_joint(component.q)
            values = np.asarray(component.q, dtype=np.float64)[selected]
            q_columns, v_columns = joint_columns(component.joint_units)
            q = np.empty((len(task_timestamps), values.shape[1]))
            dq = np.empty((len(task_timestamps), sum(c.stop - c.start for c in v_columns)))
            for unit, qc, vc in zip(component.joint_units, q_columns, v_columns, strict=True):
                if unit == POSE_UNIT:
                    q[:, qc] = _resample_pose(values[:, qc], reference_plan)
                    dq[:, vc] = _pose_body_velocity(q[:, qc], task_timestamps, demo_velocity)
                else:
                    q[:, qc] = linear_resample(values[:, qc], reference_plan)
                    dq[:, vc] = _timestamp_derivative(q[:, qc], task_timestamps, demo_velocity)
            return q, dq

        robot_components: dict[str, RobotComponentReference] = {}
        for component_name in component_sides:
            component = reference.components[component_name]
            q, dq = sample_component(component)
            robot_components[component_name] = RobotComponentReference(
                joint_names=component.joint_names,
                joint_units=component.joint_units,
                q=q,
                dq=dq,
            )

    objects = {}
    for target_object_instance_id in object_ids:
        object_asset = loaded.source.object_assets[target_object_instance_id]
        collision_resource = loaded.source.object_collision_resources[target_object_instance_id]
        object_content_fingerprint = object_asset_fingerprint(object_asset)
        if collision_resource.object_asset_fingerprint != object_content_fingerprint:
            raise ValueError("collision resource does not match the canonical target object asset")
        if collision_resource.frame != "object_part_local" or collision_resource.unit != "m":
            raise ValueError("collision resource must use meter object-part-local meshes")
        object_trajectory = reference.objects[target_object_instance_id]
        if object_trajectory.asset_id != object_asset.asset_id:
            raise ValueError("target object trajectory and canonical asset identities differ")
        if object_trajectory.joint_names != object_asset.joint_names:
            raise ValueError("target object trajectory joint order differs from its object asset")
        saved_object = (saved_reference.reference_objects[target_object_instance_id]
                        if saved_reference is not None else None)
        if saved_reference is not None and tuple(saved_object["joint_units"]) != tuple(
            "rad" if joint.joint_type == "revolute" else "m" for joint in object_asset.joints
        ):
            raise ValueError("saved reference object joint units differ from its asset")
        if saved_reference is None:
            object_root_pose, object_root_twist = sample_pose(object_trajectory.root_pose)
            object_q, object_dq = sample_joint(object_trajectory.q)
        else:
            object_root_pose = saved_object["root_pose"][selected]
            object_root_twist = saved_object["root_twist"][selected]
            object_q, object_dq = saved_object["q"][selected], saved_object["dq"][selected]

        point_profile = postprocessed.fixed_object_point_profiles[target_object_instance_id]
        point_profile.validate_object_parts(object_asset.parts)
        part_poses = _object_part_poses(object_asset, object_root_pose, object_q)
        tracking_parts: dict[str, ObjectTrackingReference] = {}
        for part_name, part in point_profile.tracking_parts.items():
            local_positions = np.ascontiguousarray(part.positions, dtype=np.float64)
            # Preserve the stable local points for task configuration and derive
            # world targets from the named articulated part, not from array slots.
            tracking_parts[part_name] = ObjectTrackingReference(
                object_part=part.object_part,
                point_names=part.point_names,
                local_positions=local_positions,
                world_positions=_transform_point_sets(part_poses[part_name], local_positions),
                world_quaternions=part_poses[part_name][:, 3:],
            )

        objects[target_object_instance_id] = SceneObjectReference(
            asset=object_asset, collision_resource=collision_resource, point_profile=point_profile,
            target=ObjectTrajectoryReference(
                object_instance_id=target_object_instance_id,
                asset_id=object_trajectory.asset_id,
                root_pose=object_root_pose, root_twist=object_root_twist,
                joint_names=object_trajectory.joint_names,
                q=object_q, dq=object_dq, tracking_parts=tracking_parts,
            ),
        )

    reference_manifest = read_json(loaded.path / "manifest.json")
    postprocessed_manifest = read_json(loaded.source_path / "manifest.json")
    human_manifest = read_json(loaded.source.source_path / "manifest.json")
    lineage = {
        "robot_kinematic_reference": {
            "path": str(loaded.path),
            "artifact_fingerprint": reference_manifest["artifact_fingerprint"],
            "reference_id": reference.reference_id,
        },
        "postprocessed_human_demo": {
            "path": str(loaded.source_path),
            "artifact_fingerprint": postprocessed_manifest["artifact_fingerprint"],
            "postprocessed_demo_id": postprocessed.postprocessed_demo_id,
        },
        "canonical_human_demo": {
            "path": str(loaded.source.source_path),
            "artifact_fingerprint": human_manifest["artifact_fingerprint"],
            "demo_id": demo.demo_id,
        },
        **{
            f"{instance_id}_object_point_profile": {
                "resource_id": entry.point_profile.resource_id,
                "fingerprint": fixed_object_point_profile_fingerprint(entry.point_profile),
            }
            for instance_id, entry in objects.items()
        },
    }
    return TrackingReferenceBundle(
        loaded_artifact=loaded,
        robot_asset=robot_asset,
        source_components=source_components,
        source_representation_id=reference.robot_representation_id,
        source_representation_semantics=source_representation_semantics,
        scene_representation=scene_representation,
        objects=objects,
        source_window=resolved_window,
        task_fps=reference_options.task_fps,
        demo_initial_velocity=reference_options.demo_initial_velocity,
        ignored_rotation_axis=reference_options.ignored_rotation_axis,
        task_timestamps=task_timestamps,
        query_times=query_times,
        human_hands=human_hands,
        robot_components=robot_components,
        mjcf_joint_order=mjcf_joint_order,
        lineage=lineage,
        parked_components=parked_components,
    )


def _target_plan(source_timestamps: np.ndarray, target_timestamps: np.ndarray) -> object:
    """Build interpolation brackets for an already configured target clock.

    Args:
        source_timestamps: Strictly increasing source clock.
        target_timestamps: Target clock lying within the source interval.

    Returns:
        ``TemporalResamplePlan`` accepted by the shared interpolation helpers.
    """
    from leanretarget.runtime.temporal import TemporalResamplePlan

    source = np.asarray(source_timestamps, dtype=np.float64)
    target = np.asarray(target_timestamps, dtype=np.float64)
    if source.ndim != 1 or source.size == 0 or np.any(np.diff(source) <= 0.0):
        raise ValueError("source timestamps must be a non-empty increasing vector")
    if target.ndim != 1 or target.size == 0 or np.any(np.diff(target) <= 0.0):
        raise ValueError("target timestamps must be a non-empty increasing vector")
    tolerance = 1.0e-10 * max(1.0, float(source[-1] - source[0]))
    if target[0] < source[0] - tolerance or target[-1] > source[-1] + tolerance:
        raise ValueError("target timestamps must remain within source bounds")
    upper = np.searchsorted(source, target, side="left").astype(np.int64)
    upper = np.clip(upper, 0, source.size - 1)
    lower = np.maximum(upper - 1, 0)
    exact_upper = np.isclose(source[upper], target, atol=tolerance, rtol=0.0)
    exact_lower = np.isclose(source[lower], target, atol=tolerance, rtol=0.0)
    exact = exact_upper | exact_lower
    matched = np.where(exact_upper, upper, lower)
    lower = np.where(exact, matched, lower)
    upper = np.where(exact, matched, upper)
    if np.any((~exact) & (upper == lower)):
        raise ValueError("target timestamp lacks a valid interpolation bracket")
    weights = np.zeros(target.size, dtype=np.float64)
    interpolated = ~exact
    weights[interpolated] = (target[interpolated] - source[lower[interpolated]]) / (
        source[upper[interpolated]] - source[lower[interpolated]]
    )
    return TemporalResamplePlan(
        target_timestamps=np.ascontiguousarray(target),
        lower_indices=np.ascontiguousarray(lower),
        upper_indices=np.ascontiguousarray(upper),
        upper_weights=np.ascontiguousarray(weights),
        exact_source_samples=np.ascontiguousarray(exact),
    )


def _resample_pose(poses: np.ndarray, plan: object) -> np.ndarray:
    """Resample one xyz+wxyz pose track.

    Args:
        poses: Source pose track with shape ``(T, 7)``.
        plan: Temporal interpolation plan.

    Returns:
        Contiguous float64 pose track on the plan target clock.
    """
    from leanretarget.runtime.temporal import (
        linear_resample,
        quaternion_slerp_resample,
    )

    values = np.asarray(poses, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 7:
        raise ValueError("pose tracks must have shape (T, 7)")
    return np.ascontiguousarray(
        np.concatenate(
            (
                linear_resample(values[:, :3], plan),
                quaternion_slerp_resample(values[:, 3:], plan),
            ),
            axis=1,
        ),
        dtype=np.float64,
    )


def _timestamp_derivative(
    values: np.ndarray, timestamps: np.ndarray, demo_initial_velocity: bool = False
) -> np.ndarray:
    """Differentiate named scalar coordinates with a zero initial velocity.

    Args:
        values: Frame-major scalar coordinates.
        timestamps: Strictly increasing timestamps aligned with ``values``.
        demo_initial_velocity: Give the first frame the velocity of the second instead of zero.

    Returns:
        Same-shape backward finite-difference velocities.
    """
    result = np.zeros_like(values, dtype=np.float64)
    if values.shape[0] > 1:
        result[1:] = np.diff(values, axis=0) / np.diff(timestamps)[:, None]
        if demo_initial_velocity:
            result[0] = result[1]
    return np.ascontiguousarray(result)


def _pose_body_velocity(
    poses: np.ndarray, timestamps: np.ndarray, demo_initial_velocity: bool = False
) -> np.ndarray:
    """Backward-difference velocity of a pose joint in MuJoCo's free-joint qvel convention.

    World linear velocity and body-frame angular velocity ``Log(q_{t-1}^-1 q_t) / dt``, zero
    at the first frame like ``_timestamp_derivative``.
    """
    result = np.zeros((poses.shape[0], 6), dtype=np.float64)
    if poses.shape[0] > 1:
        dt = np.diff(timestamps)[:, None]
        result[1:, :3] = np.diff(poses[:, :3], axis=0) / dt
        inverse = np.asarray(poses[:-1, 3:], dtype=np.float64) * [1.0, -1.0, -1.0, -1.0]
        relative = quaternion_multiply(inverse, poses[1:, 3:])
        relative = relative / np.linalg.norm(relative, axis=1, keepdims=True)
        relative = np.where(relative[:, :1] < 0.0, -relative, relative)
        norm = np.linalg.norm(relative[:, 1:], axis=1, keepdims=True)
        angle = 2.0 * np.arctan2(norm, relative[:, :1])
        safe = np.where(norm > 1e-12, norm, 1.0)
        result[1:, 3:] = np.where(norm > 1e-12, relative[:, 1:] / safe * angle, 2 * relative[:, 1:])
        result[1:, 3:] /= dt
        if demo_initial_velocity:
            result[0] = result[1]
    return np.ascontiguousarray(result)


def _pose_twist(
    poses: np.ndarray, timestamps: np.ndarray, demo_initial_velocity: bool = False
) -> np.ndarray:
    """Differentiate xyz+wxyz poses with a zero initial spatial velocity.

    Args:
        poses: Frame-major xyz+wxyz poses.
        timestamps: Strictly increasing timestamps aligned with ``poses``.
        demo_initial_velocity: Give the first frame the velocity of the second instead of zero.

    Returns:
        Linear and angular velocity vectors with shape ``(T, 6)``.
    """
    result = np.zeros((poses.shape[0], 6), dtype=np.float64)
    if poses.shape[0] == 1:
        return result
    dt = np.diff(timestamps)
    result[1:, :3] = np.diff(poses[:, :3], axis=0) / dt[:, None]
    previous_inverse = np.asarray(poses[:-1, 3:], dtype=np.float64).copy()
    previous_inverse[:, 1:] *= -1.0
    relative = quaternion_multiply(poses[1:, 3:], previous_inverse)
    relative = relative / np.linalg.norm(relative, axis=1, keepdims=True)
    relative = np.where(relative[:, :1] < 0.0, -relative, relative)
    vector_norm = np.linalg.norm(relative[:, 1:], axis=1)
    angle = 2.0 * np.arctan2(vector_norm, np.clip(relative[:, 0], 0.0, 1.0))
    rotation_vector = np.zeros((relative.shape[0], 3), dtype=np.float64)
    nonzero = vector_norm > np.finfo(np.float64).eps
    rotation_vector[nonzero] = (
        relative[nonzero, 1:] / vector_norm[nonzero, None] * angle[nonzero, None]
    )
    result[1:, 3:] = rotation_vector / dt[:, None]
    if demo_initial_velocity:
        result[0] = result[1]
    return np.ascontiguousarray(result)


def _object_part_poses(
    object_asset: object, root_pose: np.ndarray, q: np.ndarray
) -> dict[str, np.ndarray]:
    """Reconstruct every articulated object-part pose on the task clock.

    Args:
        object_asset: Canonical object asset with a named joint tree.
        root_pose: Task-clock object root pose.
        q: Task-clock object joint positions in asset order.

    Returns:
        Part pose tracks keyed by stable canonical part name.
    """
    poses: dict[str, np.ndarray] = {object_asset.root_part: root_pose}
    unresolved = list(enumerate(object_asset.joints))
    while unresolved:
        remaining: list[tuple[int, object]] = []
        progressed = False
        for joint_index, joint in unresolved:
            parent_pose = poses.get(joint.parent)
            if parent_pose is None:
                remaining.append((joint_index, joint))
                continue
            poses[joint.child] = _compose_pose(parent_pose, _joint_pose(joint, q[:, joint_index]))
            progressed = True
        if not progressed:
            raise ValueError("target object asset has a disconnected joint tree")
        unresolved = remaining
    if set(poses) != set(object_asset.parts):
        raise ValueError("target object part poses do not cover the object asset")
    return poses


def _joint_pose(joint: object, q: np.ndarray) -> np.ndarray:
    """Build one object joint-local pose track.

    Args:
        joint: Canonical revolute or prismatic joint.
        q: Scalar coordinate on the task clock.

    Returns:
        Child pose relative to the joint parent part.
    """
    motion = np.zeros((q.size, 7), dtype=np.float64)
    motion[:, 3] = 1.0
    axis = np.asarray(joint.axis, dtype=np.float64)
    if joint.joint_type == "revolute":
        half_angle = q / 2.0
        motion[:, 3] = np.cos(half_angle)
        motion[:, 4:] = np.sin(half_angle)[:, None] * axis[None, :]
    else:
        motion[:, :3] = q[:, None] * axis[None, :]
    origin = np.broadcast_to(np.asarray(joint.origin_pose), motion.shape)
    child = np.broadcast_to(np.asarray(joint.child_pose), motion.shape)
    return _compose_pose(_compose_pose(origin, motion), child)


def _compose_pose(parent: np.ndarray, child: np.ndarray) -> np.ndarray:
    """Compose aligned xyz+wxyz pose tracks.

    Args:
        parent: Parent pose track.
        child: Child-local pose track.

    Returns:
        Child pose expressed in the parent frame.
    """
    translation = parent[:, :3] + _rotate_vectors(parent[:, 3:], child[:, :3])
    quaternion = quaternion_multiply(parent[:, 3:], child[:, 3:])
    return np.ascontiguousarray(np.concatenate((translation, quaternion), axis=1))


def _transform_point_sets(poses: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform one static part-local point set through a pose track.

    Args:
        poses: Part pose track with shape ``(T, 7)``.
        points: Static local points with shape ``(N, 3)``.

    Returns:
        World-space points with shape ``(T, N, 3)``.
    """
    vectors = np.broadcast_to(points, (poses.shape[0], points.shape[0], 3))
    quaternion = poses[:, None, 3:]
    q_vector = quaternion[..., 1:]
    twice_cross = 2.0 * np.cross(q_vector, vectors)
    rotated = vectors + quaternion[..., :1] * twice_cross + np.cross(q_vector, twice_cross)
    return np.ascontiguousarray(poses[:, None, :3] + rotated)


def _rotate_vectors(quaternion: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate aligned vectors with unit wxyz quaternions.

    Args:
        quaternion: Frame-major unit wxyz quaternions.
        vectors: Frame-major vectors.

    Returns:
        Rotated vectors.
    """
    q_vector = quaternion[:, 1:]
    twice_cross = 2.0 * np.cross(q_vector, vectors)
    return np.asarray(vectors + quaternion[:, :1] * twice_cross + np.cross(q_vector, twice_cross))


def _optional_float(value: object, label: str) -> float | None:
    """Parse one optional finite float while rejecting booleans.

    Args:
        value: Candidate scalar or null.
        label: Error-message field name.

    Returns:
        Finite float or None.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{label} must be numeric or null")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite or null")
    return result


def _string_sequence(value: object, label: str) -> tuple[str, ...]:
    """Require one non-empty sequence of unique strings.

    Args:
        value: Candidate sequence.
        label: Error-message field name.

    Returns:
        Stable tuple of names.
    """
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} must be a sequence")
    result = tuple(str(item) for item in value)
    if not result or any(not item for item in result) or len(set(result)) != len(result):
        raise ValueError(f"{label} must contain unique non-empty names")
    return result
