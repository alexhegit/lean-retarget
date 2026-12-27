"""Contracts for physics-grounded retargeting products."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from leanretarget.contracts.controller import Controller, FeedforwardController, PolicyController
from leanretarget.contracts.demo import BENCHMARK_WORLD_FRAME
from leanretarget.contracts.reference import RobotComponentTrajectory
from leanretarget.fields import finite_array, non_empty

PHYSICS_RETARGET_SCHEMA_VERSION = "3"


def _timestamps(value: object, label: str) -> np.ndarray:
    """Validate a non-empty strictly increasing timestamp vector.

    Args:
        value: Candidate timestamp array.
        label: Human-readable validation label.

    Returns:
        Validated timestamp vector.
    """
    timestamps = finite_array(value, label)
    if (
        timestamps.ndim != 1
        or timestamps.size < 1
        or np.any(np.diff(timestamps) <= 0.0)
    ):
        raise ValueError(f"{label} must be a non-empty strictly increasing vector")
    return timestamps


@dataclass(frozen=True, slots=True)
class RigidObjectTrajectory:
    """Physical root and optional articulated state for one object."""

    root_pose: np.ndarray
    free_joint_velocity: np.ndarray
    joint_names: tuple[str, ...] = ()
    joint_units: tuple[str, ...] = ()
    q: np.ndarray | None = None
    dq: np.ndarray | None = None
    part_names: tuple[str, ...] = ()
    part_pose: np.ndarray | None = None
    validity: np.ndarray | None = None

    def validate(self, frame_count: int, instance_id: str) -> None:
        """Validate a rigid-object trajectory against the state timeline.

        Args:
            frame_count: Number of saved physical states.
            instance_id: Object identity used in validation errors.

        Returns:
            None.
        """
        pose = finite_array(self.root_pose, f"object '{instance_id}' root_pose")
        if pose.shape != (frame_count, 7):
            raise ValueError(
                f"object '{instance_id}' root_pose must have shape {(frame_count, 7)}"
            )
        if not np.allclose(np.linalg.norm(pose[:, 3:], axis=1), 1.0, atol=1.0e-5):
            raise ValueError(f"object '{instance_id}' root quaternions must be unit")
        velocity = finite_array(
            self.free_joint_velocity,
            f"object '{instance_id}' free_joint_velocity",
        )
        if velocity.shape != (frame_count, 6):
            raise ValueError(
                "object free_joint_velocity must have shape "
                f"{(frame_count, 6)} for '{instance_id}'"
            )
        if len(set(self.joint_names)) != len(self.joint_names) or any(
            not name.strip() for name in self.joint_names
        ):
            raise ValueError(f"object '{instance_id}' joint_names must be unique names")
        if len(self.joint_units) != len(self.joint_names) or any(
            unit not in {"m", "rad"} for unit in self.joint_units
        ):
            raise ValueError(
                f"object '{instance_id}' joint_units must align and use 'm' or 'rad'"
            )
        expected_joint_state = (frame_count, len(self.joint_names))
        if self.q is None:
            if self.joint_names:
                raise ValueError(f"object '{instance_id}' articulated state requires q")
        elif finite_array(self.q, f"object '{instance_id}' q").shape != expected_joint_state:
            raise ValueError(
                f"object '{instance_id}' q must have shape {expected_joint_state}"
            )
        if self.dq is not None and finite_array(
            self.dq, f"object '{instance_id}' dq"
        ).shape != expected_joint_state:
            raise ValueError(
                f"object '{instance_id}' dq must have shape {expected_joint_state}"
            )
        if self.dq is not None and self.q is None:
            raise ValueError(f"object '{instance_id}' dq requires q")
        if len(set(self.part_names)) != len(self.part_names) or any(
            not name.strip() for name in self.part_names
        ):
            raise ValueError(f"object '{instance_id}' part_names must be unique names")
        if self.part_pose is None:
            if self.part_names:
                raise ValueError(f"object '{instance_id}' part_names require part_pose")
        else:
            part_pose = finite_array(self.part_pose, f"object '{instance_id}' part_pose")
            expected_part_pose = (frame_count, len(self.part_names), 7)
            if not self.part_names or part_pose.shape != expected_part_pose:
                raise ValueError(
                    f"object '{instance_id}' part_pose must have shape "
                    f"{expected_part_pose} with named parts"
                )
            if not np.allclose(
                np.linalg.norm(part_pose[..., 3:], axis=-1), 1.0, atol=1.0e-5
            ):
                raise ValueError(f"object '{instance_id}' part quaternions must be unit")
        if self.validity is not None:
            validity = np.asarray(self.validity)
            if validity.dtype != np.bool_ or validity.shape != (frame_count,):
                raise ValueError(
                    f"object '{instance_id}' validity must be bool with shape "
                    f"{(frame_count,)}"
                )


@dataclass(frozen=True, slots=True)
class PhysicsTrajectory:
    """Named controls and physical states produced by one retargeting run."""

    state_timestamps: np.ndarray
    control_timestamps: np.ndarray
    action_names: tuple[str, ...]
    action_units: tuple[str, ...]
    action_ranges: np.ndarray
    controls: np.ndarray
    components: Mapping[str, RobotComponentTrajectory]
    objects: Mapping[str, RigidObjectTrajectory]
    frame: str = BENCHMARK_WORLD_FRAME
    control_mode: str = "position"
    control_interpolation: str = "zero_order_hold"

    def __post_init__(self) -> None:
        """Validate timeline, named actions, and state trajectories.

        Args:
            None.

        Returns:
            None.
        """
        if self.frame != BENCHMARK_WORLD_FRAME:
            raise ValueError(f"physics trajectory frame must be {BENCHMARK_WORLD_FRAME!r}")
        if self.control_mode != "position":
            raise ValueError("physics trajectory control_mode must be 'position'")
        if self.control_interpolation != "zero_order_hold":
            raise ValueError(
                "physics trajectory control_interpolation must be 'zero_order_hold'"
            )
        state_timestamps = _timestamps(self.state_timestamps, "state_timestamps")
        control_timestamps = _timestamps(
            self.control_timestamps, "control_timestamps"
        )
        if state_timestamps.size != control_timestamps.size + 1:
            raise ValueError(
                "state_timestamps must contain exactly one more value than controls"
            )
        if not np.allclose(control_timestamps, state_timestamps[:-1], atol=1.0e-9):
            raise ValueError("control_timestamps must equal state_timestamps[:-1]")
        if not self.action_names or len(set(self.action_names)) != len(
            self.action_names
        ):
            raise ValueError("action_names must be non-empty and unique")
        if any(not name.strip() for name in self.action_names):
            raise ValueError("action_names must contain non-empty strings")
        if len(self.action_units) != len(self.action_names) or any(
            unit not in {"m", "rad"} for unit in self.action_units
        ):
            raise ValueError("action_units must align with action_names and use 'm' or 'rad'")
        action_count = len(self.action_names)
        ranges = finite_array(self.action_ranges, "action_ranges")
        if ranges.shape != (action_count, 2) or np.any(ranges[:, 0] > ranges[:, 1]):
            raise ValueError(
                f"action_ranges must have ordered shape {(action_count, 2)}"
            )
        controls = finite_array(self.controls, "controls")
        if controls.shape != (control_timestamps.size, action_count):
            raise ValueError(
                "controls must align with control timestamps and action names"
            )
        tolerance = 1.0e-6
        if np.any(controls < ranges[:, 0] - tolerance) or np.any(
            controls > ranges[:, 1] + tolerance
        ):
            raise ValueError("controls must remain inside declared action_ranges")
        frame_count = int(state_timestamps.size)
        if not self.components:
            raise ValueError("physics trajectory must contain robot components")
        for component_name, component in self.components.items():
            non_empty(component_name, "physics component name")
            component.validate(frame_count, component_name)
            if component.dq is None:
                raise ValueError(
                    f"physics component '{component_name}' must include joint velocity"
                )
        if not self.objects:
            raise ValueError("physics trajectory must contain at least one physical object")
        for instance_id, trajectory in self.objects.items():
            non_empty(instance_id, "physics object instance_id")
            trajectory.validate(frame_count, instance_id)


@dataclass(frozen=True, slots=True)
class PhysicsRetargetProvenance:
    """Record method, backend, scene, and compatibility identities."""

    method: str
    method_family: str
    method_version: str
    upstream_commit: str
    backend: str
    backend_version: str
    device: str
    scene_fingerprint: str
    seed: int
    configuration: Mapping[str, object] = field(default_factory=dict)
    compatibility: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate durable retargeting provenance.

        Args:
            None.

        Returns:
            None.
        """
        for label, value in (
            ("method", self.method),
            ("method_family", self.method_family),
            ("method_version", self.method_version),
            ("upstream_commit", self.upstream_commit),
            ("backend", self.backend),
            ("backend_version", self.backend_version),
            ("device", self.device),
            ("scene_fingerprint", self.scene_fingerprint),
        ):
            non_empty(value, label)
        if self.method_family not in {"mpc", "rl"}:
            raise ValueError("physics retarget method_family must be 'mpc' or 'rl'")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("physics retarget seed must be an integer")
        if not isinstance(self.configuration, Mapping):
            raise TypeError("physics retarget configuration must be a mapping")
        if not isinstance(self.compatibility, Mapping):
            raise TypeError("physics retarget compatibility must be a mapping")


@dataclass(frozen=True, slots=True)
class PhysicsRetargetProduct:
    """Physics-grounded trajectory and non-primary stage diagnostics."""

    schema_version: str
    product_id: str
    source_reference_id: str
    source_artifact_fingerprint: str
    trajectory: PhysicsTrajectory | None
    provenance: PhysicsRetargetProvenance
    diagnostics: Mapping[str, object] = field(default_factory=dict)
    controller: Controller | None = None

    def __post_init__(self) -> None:
        """Validate product identity and source linkage.

        Args:
            None.

        Returns:
            None.
        """
        non_empty(self.schema_version, "physics retarget schema_version")
        non_empty(self.product_id, "physics retarget product_id")
        non_empty(self.source_reference_id, "physics retarget source_reference_id")
        non_empty(
            self.source_artifact_fingerprint,
            "physics retarget source_artifact_fingerprint",
        )
        if not isinstance(self.diagnostics, Mapping):
            raise TypeError("physics retarget diagnostics must be a mapping")
        if self.provenance.method_family == "rl" and not isinstance(
            self.controller, PolicyController
        ):
            raise ValueError("RL physics products require a policy controller")
        if self.provenance.method_family == "mpc" and self.trajectory is None:
            raise ValueError("MPC physics products require a feedforward trajectory")
        if self.controller is not None and not isinstance(
            self.controller, (FeedforwardController, PolicyController)
        ):
            raise TypeError("physics retarget controller has an unsupported type")
