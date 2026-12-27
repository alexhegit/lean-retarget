"""Canonical robot-kinematic reference contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np

from leanretarget.contracts.demo import (
    BENCHMARK_WORLD_FRAME,
    HAND_KEYPOINT_NAMES,
    ObjectTrajectory,
)
from leanretarget.fields import finite_array, non_empty

ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION = "9"
# A free joint commanded by its world pose (h2r `pose_wxyz`). It takes seven position columns
# (x, y, z, qw, qx, qy, qz) and six velocity columns (world linear velocity of the body origin,
# body-frame angular velocity): MuJoCo's qpos and qvel of a free joint.
POSE_UNIT = "pose_wxyz"
JOINT_UNITS = frozenset({"rad", "m", POSE_UNIT})


def joint_columns(joint_units) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    """Columns of every joint in the position and velocity layouts, in joint order."""
    positions, velocities, q, v = [], [], 0, 0
    for unit in joint_units:
        width_q, width_v = (7, 6) if unit == POSE_UNIT else (1, 1)
        positions.append(slice(q, q + width_q))
        velocities.append(slice(v, v + width_v))
        q, v = q + width_q, v + width_v
    return tuple(positions), tuple(velocities)


@dataclass(frozen=True, slots=True)
class RobotComponentSpec:
    """Describe one hand-like robot component without method-specific name rules."""

    hand_side: str
    joint_names: tuple[str, ...]
    joint_units: tuple[str, ...]
    wrist_site: str
    landmark_sites: Mapping[str, str]
    finger_joint_groups: Mapping[str, tuple[str, ...]]
    open_joint_positions: tuple[float | None, ...] = ()
    wrist_position_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_orientation_offset_wxyz: tuple[float, float, float, float] = (
        1.0,
        0.0,
        0.0,
        0.0,
    )
    # Optional relaxed pose in component joint coordinates (rad or m).
    rest_joint_positions: Mapping[str, float] = field(default_factory=dict)
    # Additional position bounds, intersected with the selected model's limits.
    joint_limit_overrides: Mapping[str, Mapping[str, float | None]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate named joints, tracking sites, and open/rest pose semantics.

        Args:
            None.

        Returns:
            None.
        """
        if self.hand_side not in {"left", "right"}:
            raise ValueError("robot component hand_side must be 'left' or 'right'")
        if not self.joint_names or len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("robot component joint_names must be non-empty and unique")
        if any(not name.strip() for name in self.joint_names):
            raise ValueError("robot component joint_names must contain non-empty strings")
        if len(self.joint_units) != len(self.joint_names) or any(
            unit not in JOINT_UNITS for unit in self.joint_units
        ):
            raise ValueError(
                "robot component joint_units must align and use 'rad', 'm' or 'pose_wxyz'"
            )
        non_empty(self.wrist_site, "robot component wrist_site")
        if not self.landmark_sites:
            raise ValueError("robot component must track at least one hand landmark")
        valid_landmarks = set(HAND_KEYPOINT_NAMES) - {"wrist"}
        for landmark, site in self.landmark_sites.items():
            if landmark not in valid_landmarks:
                raise ValueError(f"unknown canonical hand landmark {landmark!r}")
            non_empty(site, f"site for landmark {landmark!r}")
        joint_set = set(self.joint_names)
        grouped: set[str] = set()
        for finger, names in self.finger_joint_groups.items():
            non_empty(finger, "finger joint-group name")
            if not names or any(name not in joint_set for name in names):
                raise ValueError("finger joint groups must contain declared component joints")
            if grouped.intersection(names):
                raise ValueError("one robot joint cannot belong to multiple finger groups")
            grouped.update(names)
        if self.open_joint_positions and len(self.open_joint_positions) != len(
            self.joint_names
        ):
            raise ValueError("open_joint_positions must align with joint_names")
        if not all(
            value is None or np.isfinite(value) for value in self.open_joint_positions
        ):
            raise ValueError("open_joint_positions must contain finite values or None")
        if not isinstance(self.rest_joint_positions, Mapping) or not set(
            self.rest_joint_positions
        ) <= joint_set:
            raise ValueError("rest_joint_positions must map declared component joints")
        for value in self.rest_joint_positions.values():
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value)
            ):
                raise ValueError("rest_joint_positions must contain finite numeric values")
        if not isinstance(self.joint_limit_overrides, Mapping) or not set(
            self.joint_limit_overrides
        ) <= joint_set:
            raise ValueError("joint_limit_overrides must map declared component joints")
        for name, bounds in self.joint_limit_overrides.items():
            label = f"joint_limit_overrides.{name}"
            if not isinstance(bounds, Mapping) or set(bounds) - {"lower", "upper"}:
                raise ValueError(f"{label} accepts only lower and upper bounds")
            if not any(value is not None for value in bounds.values()):
                raise ValueError(f"{label} requires at least one numeric bound")
            for value in bounds.values():
                if value is not None and (
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                ):
                    raise ValueError(f"{label} requires finite numeric bounds or None")
            lower, upper = bounds.get("lower"), bounds.get("upper")
            if lower is not None and upper is not None and lower >= upper:
                raise ValueError(f"{label} requires lower < upper")
        position_offset = np.asarray(self.wrist_position_offset_xyz, dtype=np.float64)
        if position_offset.shape != (3,) or not np.isfinite(position_offset).all():
            raise ValueError("wrist position offset must contain three finite values")
        orientation_offset = np.asarray(
            self.wrist_orientation_offset_wxyz, dtype=np.float64
        )
        if orientation_offset.shape != (4,) or not np.isfinite(orientation_offset).all():
            raise ValueError("wrist orientation offset must contain four finite values")
        if not np.isclose(np.linalg.norm(orientation_offset), 1.0, atol=1.0e-6):
            raise ValueError("wrist orientation offset must be a unit wxyz quaternion")


@dataclass(frozen=True, slots=True)
class RobotAssetEntry:
    """Identify one component-scoped entry within a robot representation."""

    entry_id: str
    package_entry_path: Path
    model_path: Path

    def __post_init__(self) -> None:
        """Validate one relative package entry and its resolved model path."""
        non_empty(self.entry_id, "robot asset entry identity")
        entry = Path(self.package_entry_path)
        if entry.is_absolute() or not entry.parts or ".." in entry.parts:
            raise ValueError(
                "robot asset entry package_entry_path must be relative without '..'"
            )

    def identity_mapping(self) -> dict[str, object]:
        """Return a host-independent entry identity."""
        return {
            "entry_id": self.entry_id,
            "package_entry_path": self.package_entry_path.as_posix(),
        }


@dataclass(frozen=True, slots=True)
class RobotAssetRepresentation:
    """Identify one versioned, package-owned robot model representation."""

    representation_id: str
    version: str
    format_family: str
    package: str
    package_entry_path: Path
    model_path: Path
    dependency_closure_fingerprint: str
    representation_fingerprint: str
    consumers: tuple[str, ...]
    semantics: Mapping[str, object]
    entries: Mapping[str, RobotAssetEntry] = field(default_factory=dict)
    default_entry: str | None = None

    def __post_init__(self) -> None:
        """Validate stable identity, package path, consumers, and semantics."""
        for label, value in (
            ("representation_id", self.representation_id),
            ("representation version", self.version),
            ("representation format_family", self.format_family),
            ("representation package", self.package),
            (
                "representation dependency_closure_fingerprint",
                self.dependency_closure_fingerprint,
            ),
            ("representation fingerprint", self.representation_fingerprint),
        ):
            non_empty(value, label)
        entry = Path(self.package_entry_path)
        if entry.is_absolute() or not entry.parts or ".." in entry.parts:
            raise ValueError(
                "robot representation package_entry_path must be relative without '..'"
            )
        if not self.consumers or len(set(self.consumers)) != len(self.consumers):
            raise ValueError("robot representation consumers must be non-empty and unique")
        if any(not consumer.strip() for consumer in self.consumers):
            raise ValueError("robot representation consumers must contain non-empty strings")
        if not isinstance(self.semantics, Mapping):
            raise TypeError("robot representation semantics must be a mapping")
        required_semantics = {
            "frame",
            "length_unit",
            "angle_unit",
            "quaternion_convention",
            "joint_names",
            "link_names",
        }
        missing = required_semantics - set(self.semantics)
        if missing:
            raise ValueError(
                "robot representation semantics are missing fields: "
                f"{sorted(missing)}"
            )
        for field_name in (
            "frame",
            "length_unit",
            "angle_unit",
            "quaternion_convention",
        ):
            text_value = self.semantics[field_name]
            if not isinstance(text_value, str):
                raise TypeError(f"robot representation semantics {field_name} must be a string")
            non_empty(text_value, f"robot representation semantics {field_name}")
        for field_name in ("joint_names", "link_names"):
            sequence_value = self.semantics[field_name]
            if isinstance(sequence_value, (str, bytes)) or not isinstance(
                sequence_value, (list, tuple)
            ):
                raise TypeError(
                    f"robot representation semantics {field_name} must be a sequence"
                )
            names = tuple(sequence_value)
            if not names or any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError(
                    f"robot representation semantics {field_name} must contain names"
                )
            if len(set(names)) != len(names):
                raise ValueError(
                    f"robot representation semantics {field_name} must be unique"
                )
        canonical_link_mapping = self.semantics.get("canonical_link_mapping")
        if canonical_link_mapping is not None:
            if not isinstance(canonical_link_mapping, Mapping) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in canonical_link_mapping.items()
            ):
                raise TypeError(
                    "robot representation semantics canonical_link_mapping must be "
                    "a string mapping"
                )
            if not canonical_link_mapping:
                raise ValueError(
                    "robot representation semantics canonical_link_mapping must not be empty"
                )
            mapped_links = tuple(canonical_link_mapping.values())
            if any(not name.strip() for name in (*canonical_link_mapping, *mapped_links)):
                raise ValueError(
                    "robot representation semantics canonical_link_mapping must contain names"
                )
            if len(set(mapped_links)) != len(mapped_links):
                raise ValueError(
                    "robot representation semantics canonical_link_mapping values must be unique"
                )
            link_names = set(
                cast(list[str] | tuple[str, ...], self.semantics["link_names"])
            )
            if not set(mapped_links).issubset(link_names):
                raise ValueError(
                    "robot representation semantics canonical_link_mapping values must be "
                    "declared in link_names"
                )
        try:
            json.dumps(self.semantics, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise TypeError(
                "robot representation semantics must be finite JSON-compatible data"
            ) from error
        if self.entries:
            if any(not isinstance(key, str) for key in self.entries):
                raise TypeError("robot representation entry keys must be strings")
            for entry_id, entry_value in self.entries.items():
                non_empty(entry_id, "robot representation entry mapping key")
                if not isinstance(entry_value, RobotAssetEntry):
                    raise TypeError("robot representation entries must contain RobotAssetEntry")
                if entry_value.entry_id != entry_id:
                    raise ValueError(
                        "robot representation entry mapping key must match entry_id"
                    )
            if self.default_entry is not None:
                non_empty(self.default_entry, "robot representation default_entry")
                if self.default_entry not in self.entries:
                    raise ValueError(
                        "robot representation default_entry must name a declared entry"
                    )
        elif self.default_entry is not None:
            raise ValueError("robot representation default_entry requires entries")

    def identity_mapping(self) -> dict[str, object]:
        """Return path-stable semantic identity without host absolute paths."""
        return {
            "representation_id": self.representation_id,
            "version": self.version,
            "format_family": self.format_family,
            "package": self.package,
            "package_entry_path": self.package_entry_path.as_posix(),
            "dependency_closure_fingerprint": self.dependency_closure_fingerprint,
            "representation_fingerprint": self.representation_fingerprint,
            "consumers": list(self.consumers),
            "semantics": dict(self.semantics),
            "entries": {
                entry_id: entry.identity_mapping()
                for entry_id, entry in sorted(self.entries.items())
            },
            "default_entry": self.default_entry,
        }

    def resolve_entry(self, entry_id: str | None = None) -> RobotAssetEntry:
        """Resolve one explicit component entry, failing closed on ambiguity."""
        if not self.entries:
            if entry_id not in (None, "default"):
                raise ValueError(
                    f"robot representation {self.representation_id!r} has no entry "
                    f"{entry_id!r}"
                )
            return RobotAssetEntry(
                entry_id="default",
                package_entry_path=self.package_entry_path,
                model_path=self.model_path,
            )
        requested = self.default_entry if entry_id is None else non_empty(
            entry_id, "requested robot asset entry"
        )
        if requested is None:
            raise ValueError(
                f"robot representation {self.representation_id!r} requires an explicit entry; "
                f"available: {', '.join(sorted(self.entries))}"
            )
        try:
            return self.entries[requested]
        except KeyError as error:
            raise ValueError(
                f"robot representation {self.representation_id!r} has no entry {requested!r}; "
                f"available: {', '.join(sorted(self.entries))}"
            ) from error


@dataclass(frozen=True, slots=True)
class RobotAssetSpec:
    """Identify one robot embodiment with one or more model representations."""

    robot_id: str
    embodiment: str
    model_format: str
    model_path: Path
    asset_fingerprint: str
    components: Mapping[str, RobotComponentSpec]
    representations: Mapping[str, RobotAssetRepresentation]
    legacy_representation_id: str
    source: Mapping[str, object] = field(default_factory=dict)
    configuration: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate robot asset identity without loading the optional backend.

        Args:
            None.

        Returns:
            None.
        """
        non_empty(self.robot_id, "robot_id")
        non_empty(self.embodiment, "robot embodiment")
        non_empty(self.model_format, "robot model_format")
        non_empty(self.asset_fingerprint, "robot asset_fingerprint")
        non_empty(self.legacy_representation_id, "legacy representation identity")
        if not isinstance(self.configuration, Mapping):
            raise TypeError("robot configuration must be a mapping")
        if not self.components:
            raise ValueError("robot asset must declare at least one component")
        seen_sides: set[str] = set()
        seen_joints: set[str] = set()
        for component_name, component in self.components.items():
            non_empty(component_name, "robot component name")
            if component.hand_side in seen_sides:
                raise ValueError("robot asset cannot declare two components for one hand side")
            if seen_joints.intersection(component.joint_names):
                raise ValueError("robot component joint sets must not overlap")
            seen_sides.add(component.hand_side)
            seen_joints.update(component.joint_names)
        if self.legacy_representation_id not in self.representations:
            raise ValueError(
                "robot legacy representation must name a declared representation"
            )
        for representation_id, representation in self.representations.items():
            non_empty(representation_id, "robot representation mapping key")
            if representation.representation_id != representation_id:
                raise ValueError(
                    "robot representation mapping key must match representation_id"
                )
        legacy = self.representations[self.legacy_representation_id]
        if legacy.format_family != self.model_format or legacy.model_path != self.model_path:
            raise ValueError(
                "robot model_format/model_path must project the declared legacy representation"
            )

    def resolve_representation(
        self,
        representation_id: str,
        *,
        consumer: str | None = None,
        format_family: str | None = None,
    ) -> RobotAssetRepresentation:
        """Resolve one exact representation without format fallback or conversion."""
        requested = non_empty(representation_id, "requested robot representation")
        try:
            representation = self.representations[requested]
        except KeyError as error:
            raise ValueError(
                f"robot {self.robot_id!r} has no representation {requested!r}; "
                f"available: {', '.join(sorted(self.representations))}"
            ) from error
        if consumer is not None and consumer not in representation.consumers:
            raise ValueError(
                f"robot representation {requested!r} does not support consumer "
                f"{consumer!r}; supported: {', '.join(representation.consumers)}"
            )
        if format_family is not None and representation.format_family != format_family:
            raise ValueError(
                f"robot representation {requested!r} uses format family "
                f"{representation.format_family!r}, not {format_family!r}"
            )
        return representation

    @property
    def legacy_representation(self) -> RobotAssetRepresentation:
        """Return the explicit compatibility projection used by legacy consumers."""
        return self.resolve_representation(self.legacy_representation_id)


@dataclass(frozen=True, slots=True)
class RobotComponentTrajectory:
    """Named robot component root and joint trajectory."""

    joint_names: tuple[str, ...]
    joint_units: tuple[str, ...]
    q: np.ndarray
    root_pose: np.ndarray | None = None
    dq: np.ndarray | None = None
    root_twist: np.ndarray | None = None
    validity: np.ndarray | None = None

    def validate(self, frame_count: int, component_name: str) -> None:
        """Validate component arrays and named joint semantics.

        Args:
            frame_count: Reference frame count.
            component_name: Component name used in validation errors.

        Returns:
            None.
        """
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError(f"component '{component_name}' joint_names must be unique")
        if any(not name.strip() for name in self.joint_names):
            raise ValueError(f"component '{component_name}' joint_names must be non-empty")
        if len(self.joint_units) != len(self.joint_names) or any(
            unit not in JOINT_UNITS for unit in self.joint_units
        ):
            raise ValueError(
                f"component '{component_name}' joint_units must be 'rad', 'm' or 'pose_wxyz'"
            )
        q = finite_array(self.q, f"component '{component_name}' q")
        positions, velocities = joint_columns(self.joint_units)
        expected_q = (frame_count, positions[-1].stop if positions else 0)
        expected_dq = (frame_count, velocities[-1].stop if velocities else 0)
        if q.shape != expected_q:
            raise ValueError(f"component '{component_name}' q must have shape {expected_q}")
        for columns in positions:
            if columns.stop - columns.start == 7 and not np.allclose(
                np.linalg.norm(q[:, columns.start + 3 : columns.stop], axis=1), 1.0, atol=1.0e-5
            ):
                raise ValueError(f"component '{component_name}' pose quaternions must be unit")
        if not self.joint_names and self.root_pose is None:
            raise ValueError(
                f"component '{component_name}' must contain named joints or a root pose"
            )
        if self.dq is not None and finite_array(
            self.dq, f"component '{component_name}' dq"
        ).shape != expected_dq:
            raise ValueError(f"component '{component_name}' dq must have shape {expected_dq}")
        if self.root_pose is not None:
            pose = finite_array(self.root_pose, f"component '{component_name}' root_pose")
            if pose.shape != (frame_count, 7):
                raise ValueError(
                    f"component '{component_name}' root_pose must have shape {(frame_count, 7)}"
                )
            if not np.allclose(np.linalg.norm(pose[:, 3:], axis=1), 1.0, atol=1.0e-5):
                raise ValueError(f"component '{component_name}' root quaternions must be unit")
        if self.root_twist is not None and finite_array(
            self.root_twist, f"component '{component_name}' root_twist"
        ).shape != (frame_count, 6):
            raise ValueError(
                f"component '{component_name}' root_twist must have shape {(frame_count, 6)}"
            )
        if self.root_twist is not None and self.root_pose is None:
            raise ValueError(f"component '{component_name}' root_twist requires a root_pose")
        if self.validity is not None:
            validity = np.asarray(self.validity)
            if validity.dtype != np.bool_ or validity.shape != (frame_count,):
                raise ValueError(
                    f"component '{component_name}' validity must be bool with shape "
                    f"{(frame_count,)}"
                )


@dataclass(frozen=True, slots=True)
class KinematicComponentDiagnostics:
    """Per-frame tracking and joint-limit diagnostics for one robot component."""

    landmark_names: tuple[str, ...]
    wrist_position_error_m: np.ndarray
    wrist_orientation_error_rad: np.ndarray
    landmark_position_error_m: np.ndarray
    joint_limit_margin: np.ndarray
    solver_success: np.ndarray

    def validate(self, frame_count: int, joint_count: int, component_name: str) -> None:
        """Validate diagnostics against reference frame and joint counts.

        Args:
            frame_count: Number of reference frames.
            joint_count: Number of scalar component joints; a pose joint has no limits.
            component_name: Component identity used in error messages.

        Returns:
            None.
        """
        if not self.landmark_names or len(set(self.landmark_names)) != len(
            self.landmark_names
        ):
            raise ValueError("diagnostic landmark_names must be non-empty and unique")
        for label, value in (
            ("wrist_position_error_m", self.wrist_position_error_m),
            ("wrist_orientation_error_rad", self.wrist_orientation_error_rad),
        ):
            array = finite_array(value, f"component '{component_name}' {label}")
            if array.shape != (frame_count,) or np.any(array < 0.0):
                raise ValueError(f"component '{component_name}' {label} has invalid shape/value")
        landmark_error = finite_array(
            self.landmark_position_error_m,
            f"component '{component_name}' landmark_position_error_m",
        )
        if landmark_error.shape != (frame_count, len(self.landmark_names)) or np.any(
            landmark_error < 0.0
        ):
            raise ValueError("landmark_position_error_m must be non-negative and frame-aligned")
        margin = finite_array(
            self.joint_limit_margin, f"component '{component_name}' joint_limit_margin"
        )
        if margin.shape != (frame_count, joint_count):
            raise ValueError("joint_limit_margin must align with the scalar component joints")
        success = np.asarray(self.solver_success)
        if success.dtype != np.bool_ or success.shape != (frame_count,):
            raise ValueError("solver_success must be a frame-aligned boolean vector")


@dataclass(frozen=True, slots=True)
class KinematicRetargetingProvenance:
    """Record the method, robot asset, and options behind one robot reference."""

    retargeter: str
    retargeter_version: str
    configuration: Mapping[str, object] = field(default_factory=dict)
    operations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate retargeter identity and operation descriptions.

        Args:
            None.

        Returns:
            None.
        """
        non_empty(self.retargeter, "retargeter")
        non_empty(self.retargeter_version, "retargeter_version")
        if any(not operation.strip() for operation in self.operations):
            raise ValueError("retargeting operations must be non-empty strings")


@dataclass(frozen=True, slots=True)
class RobotKinematicReference:
    """Backend-independent robot configuration and tracked-object reference."""

    schema_version: str
    reference_id: str
    source_postprocessed_demo_id: str
    source_artifact_fingerprint: str
    timestamps: np.ndarray
    robot_id: str
    robot_asset_fingerprint: str
    components: Mapping[str, RobotComponentTrajectory]
    objects: Mapping[str, ObjectTrajectory]
    diagnostics: Mapping[str, KinematicComponentDiagnostics]
    provenance: KinematicRetargetingProvenance
    robot_representation_id: str = "legacy_model_v1"
    robot_representation_fingerprint: str = ""
    frame: str = BENCHMARK_WORLD_FRAME

    def component_validity(self, name: str) -> np.ndarray:
        """Frames of one component that are valid and, if it was solved, solved successfully."""
        component = self.components[name]
        validity = np.ones(len(self.timestamps), dtype=np.bool_)
        if component.validity is not None:
            validity &= np.asarray(component.validity, dtype=np.bool_)
        if name in self.diagnostics:
            validity &= np.asarray(self.diagnostics[name].solver_success, dtype=np.bool_)
        return validity

    def __post_init__(self) -> None:
        """Validate reference identity, timeline, components, and object tracks.

        Args:
            None.

        Returns:
            None.
        """
        non_empty(self.schema_version, "reference schema_version")
        non_empty(self.reference_id, "reference_id")
        non_empty(self.source_postprocessed_demo_id, "source_postprocessed_demo_id")
        non_empty(self.source_artifact_fingerprint, "source_artifact_fingerprint")
        non_empty(self.robot_id, "reference robot_id")
        non_empty(self.robot_asset_fingerprint, "reference robot_asset_fingerprint")
        non_empty(self.robot_representation_id, "reference robot_representation_id")
        if not self.robot_representation_fingerprint:
            object.__setattr__(
                self,
                "robot_representation_fingerprint",
                self.robot_asset_fingerprint,
            )
        non_empty(
            self.robot_representation_fingerprint,
            "reference robot_representation_fingerprint",
        )
        if self.frame != BENCHMARK_WORLD_FRAME:
            raise ValueError(f"RobotKinematicReference frame must be {BENCHMARK_WORLD_FRAME!r}")
        timestamps = finite_array(self.timestamps, "reference timestamps")
        if timestamps.ndim != 1 or timestamps.size < 1 or np.any(np.diff(timestamps) <= 0.0):
            raise ValueError("reference timestamps must be a non-empty strictly increasing vector")
        if not self.components:
            raise ValueError("RobotKinematicReference must contain at least one robot component")
        if not self.objects:
            raise ValueError("RobotKinematicReference must preserve at least one object track")
        # A hand the task does not use is kept, parked, without diagnostics.
        if not self.diagnostics or not set(self.diagnostics) <= set(self.components):
            raise ValueError("reference diagnostics keys must be a non-empty subset of components")
        frame_count = int(timestamps.shape[0])
        for name, component in self.components.items():
            non_empty(name, "robot component name")
            component.validate(frame_count, name)
            if name in self.diagnostics:
                scalar_joints = sum(unit != POSE_UNIT for unit in component.joint_units)
                self.diagnostics[name].validate(frame_count, scalar_joints, name)
        for instance_id, trajectory in self.objects.items():
            non_empty(instance_id, "reference object instance_id")
            trajectory.validate(frame_count, instance_id)
