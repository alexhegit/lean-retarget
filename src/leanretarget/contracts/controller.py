"""Controller contracts shared by planning and independent evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from leanretarget.contracts.demo import BENCHMARK_WORLD_FRAME
from leanretarget.fields import json_fingerprint, non_empty, string_mapping

CONTROLLER_SCHEMA_VERSION = "4"


@dataclass(frozen=True, slots=True)
class ControllerCompatibility:
    """Snapshot source and deployment identities required by one controller."""

    robot_id: str
    robot_asset_fingerprint: str
    component_joint_names: Mapping[str, tuple[str, ...]]
    object_joint_names: Mapping[str, tuple[str, ...]]
    control_dt_s: float
    robot_representation_id: str = "legacy_model_v1"
    robot_representation_fingerprint: str = ""
    source_robot_representation_id: str = ""
    source_robot_representation_fingerprint: str = ""
    representation_bridge: Mapping[str, object] = field(default_factory=dict)
    representation_consumer_contract: Mapping[str, str] = field(default_factory=dict)
    frame: str = BENCHMARK_WORLD_FRAME
    quaternion_convention: str = "wxyz"
    extras: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate controller deployment identities and timing.

        Args:
            None.

        Returns:
            None.
        """
        non_empty(self.robot_id, "controller robot_id")
        non_empty(self.robot_asset_fingerprint, "controller robot asset fingerprint")
        non_empty(self.robot_representation_id, "controller robot representation identity")
        if not self.robot_representation_fingerprint:
            object.__setattr__(
                self,
                "robot_representation_fingerprint",
                self.robot_asset_fingerprint,
            )
        non_empty(
            self.robot_representation_fingerprint,
            "controller robot representation fingerprint",
        )
        if not self.source_robot_representation_id:
            object.__setattr__(
                self,
                "source_robot_representation_id",
                self.robot_representation_id,
            )
        if not self.source_robot_representation_fingerprint:
            object.__setattr__(
                self,
                "source_robot_representation_fingerprint",
                self.robot_representation_fingerprint,
            )
        non_empty(
            self.source_robot_representation_id,
            "controller source robot representation identity",
        )
        non_empty(
            self.source_robot_representation_fingerprint,
            "controller source robot representation fingerprint",
        )
        if not isinstance(self.representation_bridge, Mapping):
            raise TypeError("controller representation_bridge must be a mapping")
        if not isinstance(self.representation_consumer_contract, Mapping) or any(
            not isinstance(role, str)
            or not role.strip()
            or not isinstance(representation, str)
            or not representation.strip()
            for role, representation in self.representation_consumer_contract.items()
        ):
            raise TypeError("controller representation_consumer_contract must map names to names")
        source_representation = (
            self.source_robot_representation_id,
            self.source_robot_representation_fingerprint,
        )
        deployment_representation = (
            self.robot_representation_id,
            self.robot_representation_fingerprint,
        )
        if source_representation != deployment_representation:
            _validate_representation_bridge(
                self.representation_bridge,
                source_representation=source_representation,
                deployment_representation=deployment_representation,
            )
            if not self.representation_consumer_contract:
                raise ValueError("cross-representation controller requires a consumer contract")
            if any(
                representation != self.robot_representation_id
                for representation in self.representation_consumer_contract.values()
            ):
                raise ValueError("controller consumers must select the deployment representation")
        else:
            json_fingerprint(
                string_mapping(self.representation_bridge, "controller representation bridge")
            )
        if self.frame != BENCHMARK_WORLD_FRAME:
            raise ValueError(f"controller frame must be {BENCHMARK_WORLD_FRAME!r}")
        if self.quaternion_convention not in {"wxyz", "xyzw"}:
            raise ValueError("controller quaternion convention must be 'wxyz' or 'xyzw'")
        if not np.isfinite(self.control_dt_s) or self.control_dt_s <= 0.0:
            raise ValueError("controller control_dt_s must be positive and finite")
        for label, groups in (
            ("component_joint_names", self.component_joint_names),
            ("object_joint_names", self.object_joint_names),
        ):
            if not isinstance(groups, Mapping):
                raise TypeError(f"controller {label} must be a mapping")
            for name, joint_names in groups.items():
                non_empty(name, f"controller {label} key")
                if len(set(joint_names)) != len(joint_names) or any(
                    not joint_name.strip() for joint_name in joint_names
                ):
                    raise ValueError(f"controller {label} values must be unique names")
        if not isinstance(self.extras, Mapping):
            raise TypeError("controller compatibility extras must be a mapping")

    def to_mapping(self) -> dict[str, object]:
        """Return a complete JSON-compatible compatibility snapshot.

        Args:
            None.

        Returns:
            Compatibility mapping suitable for artifact persistence.
        """
        return {
            "robot_id": self.robot_id,
            "robot_asset_fingerprint": self.robot_asset_fingerprint,
            "robot_representation_id": self.robot_representation_id,
            "robot_representation_fingerprint": (self.robot_representation_fingerprint),
            "source_robot_representation_id": self.source_robot_representation_id,
            "source_robot_representation_fingerprint": (
                self.source_robot_representation_fingerprint
            ),
            "representation_bridge": dict(self.representation_bridge),
            "representation_consumer_contract": dict(self.representation_consumer_contract),
            "component_joint_names": {
                name: list(joints) for name, joints in self.component_joint_names.items()
            },
            "object_joint_names": {
                name: list(joints) for name, joints in self.object_joint_names.items()
            },
            "control_dt_s": self.control_dt_s,
            "frame": self.frame,
            "quaternion_convention": self.quaternion_convention,
            "extras": dict(self.extras),
        }

    @property
    def fingerprint(self) -> str:
        """Return the deterministic compatibility snapshot fingerprint.

        Args:
            None.

        Returns:
            Lowercase SHA-256 digest.
        """
        return json_fingerprint(self.to_mapping())

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> ControllerCompatibility:
        """Reconstruct a compatibility snapshot from JSON values.

        Args:
            value: Persisted compatibility mapping.

        Returns:
            Validated controller compatibility snapshot.
        """
        return cls(
            robot_id=non_empty(str(value.get("robot_id", "")), "controller robot_id"),
            robot_asset_fingerprint=non_empty(
                str(value.get("robot_asset_fingerprint", "")),
                "controller robot asset fingerprint",
            ),
            robot_representation_id=non_empty(
                str(value["robot_representation_id"]), "controller robot representation identity"
            ),
            robot_representation_fingerprint=str(value["robot_representation_fingerprint"]),
            source_robot_representation_id=str(value["source_robot_representation_id"]),
            source_robot_representation_fingerprint=str(value["source_robot_representation_fingerprint"]),
            representation_bridge=string_mapping(
                value.get("representation_bridge", {}),
                "controller representation bridge",
            ),
            representation_consumer_contract=_string_mapping(
                value.get("representation_consumer_contract", {}),
                "controller representation consumer contract",
            ),
            component_joint_names=_joint_name_mapping(
                value.get("component_joint_names"), "component_joint_names"
            ),
            object_joint_names=_joint_name_mapping(
                value.get("object_joint_names"), "object_joint_names"
            ),
            control_dt_s=_float(value.get("control_dt_s"), "control_dt_s"),
            frame=str(value.get("frame", "")),
            quaternion_convention=str(value.get("quaternion_convention", "")),
            extras=string_mapping(value.get("extras", {}), "controller compatibility extras"),
        )


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """Portable policy observation, action, network, and normalization contract."""

    runtime: str
    network: str
    observation_names: tuple[str, ...]
    observation_shapes: Mapping[str, tuple[int, ...]]
    action_names: tuple[str, ...]
    action_units: tuple[str, ...]
    action_ranges: np.ndarray
    action_semantics: Mapping[str, object]
    normalization: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate named policy inputs and outputs.

        Args:
            None.

        Returns:
            None.
        """
        non_empty(self.runtime, "policy runtime")
        non_empty(self.network, "policy network")
        if not self.observation_names or len(set(self.observation_names)) != len(
            self.observation_names
        ):
            raise ValueError("policy observation_names must be non-empty and unique")
        if set(self.observation_shapes) != set(self.observation_names):
            raise ValueError("policy observation_shapes must cover observation_names")
        for name, shape in self.observation_shapes.items():
            non_empty(name, "policy observation name")
            if not shape or any(
                isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in shape
            ):
                raise ValueError("policy observation shapes must contain positive integers")
        if not self.action_names or len(set(self.action_names)) != len(self.action_names):
            raise ValueError("policy action_names must be non-empty and unique")
        if len(self.action_units) != len(self.action_names) or any(
            unit not in {"m", "rad", "normalized"} for unit in self.action_units
        ):
            raise ValueError("policy action_units must align and use supported units")
        ranges = np.asarray(self.action_ranges)
        expected = (len(self.action_names), 2)
        if (
            ranges.shape != expected
            or not np.issubdtype(ranges.dtype, np.number)
            or not np.isfinite(ranges).all()
            or np.any(ranges[:, 0] > ranges[:, 1])
        ):
            raise ValueError(f"policy action_ranges must have ordered shape {expected}")
        if not isinstance(self.action_semantics, Mapping):
            raise TypeError("policy action_semantics must be a mapping")
        if not isinstance(self.normalization, Mapping):
            raise TypeError("policy normalization must be a mapping")

    def to_mapping(self) -> dict[str, object]:
        """Return a complete JSON-compatible policy specification.

        Args:
            None.

        Returns:
            Persistable policy specification mapping.
        """
        return {
            "runtime": self.runtime,
            "network": self.network,
            "observation_names": list(self.observation_names),
            "observation_shapes": {
                name: list(shape) for name, shape in self.observation_shapes.items()
            },
            "action_names": list(self.action_names),
            "action_units": list(self.action_units),
            "action_ranges": np.asarray(self.action_ranges).tolist(),
            "action_semantics": dict(self.action_semantics),
            "normalization": dict(self.normalization),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> PolicySpec:
        """Reconstruct a policy specification from JSON values.

        Args:
            value: Persisted policy specification mapping.

        Returns:
            Validated policy specification.
        """
        names = _string_tuple(value.get("observation_names"), "observation_names")
        raw_shapes = string_mapping(value.get("observation_shapes"), "observation_shapes")
        return cls(
            runtime=str(value.get("runtime", "")),
            network=str(value.get("network", "")),
            observation_names=names,
            observation_shapes={
                name: _integer_tuple(raw_shapes.get(name), f"observation shape {name}")
                for name in names
            },
            action_names=_string_tuple(value.get("action_names"), "action_names"),
            action_units=_string_tuple(value.get("action_units"), "action_units"),
            action_ranges=np.asarray(value.get("action_ranges"), dtype=np.float64),
            action_semantics=string_mapping(value.get("action_semantics"), "action_semantics"),
            normalization=string_mapping(value.get("normalization"), "normalization"),
        )


@dataclass(frozen=True, slots=True)
class FeedforwardController:
    """Controller that replays the controls stored in a physics trajectory."""

    compatibility: ControllerCompatibility
    controller_type: str = "feedforward"

    def __post_init__(self) -> None:
        """Validate the stable feedforward controller identity.

        Args:
            None.

        Returns:
            None.
        """
        if self.controller_type != "feedforward":
            raise ValueError("feedforward controller_type must be 'feedforward'")


@dataclass(frozen=True, slots=True)
class PolicyController:
    """Checkpoint-backed closed-loop policy deployed through an explicit bridge."""

    checkpoint_path: Path
    checkpoint_sha256: str
    policy: PolicySpec
    compatibility: ControllerCompatibility
    trainer_configuration: Mapping[str, object] = field(default_factory=dict)
    trainer_fingerprint: str = ""
    provider_invariant_fingerprint: str = ""
    provider_deployment_compatibility_fingerprint: str = ""
    execution_metadata: Mapping[str, object] = field(default_factory=dict)
    environment_lock: Mapping[str, object] = field(default_factory=dict)
    lineage: Mapping[str, object] = field(default_factory=dict)
    policy_kind: str = "trained"
    controller_type: str = "policy"

    def __post_init__(self) -> None:
        """Validate checkpoint identity and policy controller type.

        Args:
            None.

        Returns:
            None.
        """
        if self.controller_type != "policy":
            raise ValueError("policy controller_type must be 'policy'")
        digest = self.checkpoint_sha256.strip().lower()
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("policy checkpoint_sha256 must be a lowercase SHA-256 digest")
        if not str(self.checkpoint_path):
            raise ValueError("policy checkpoint_path must be non-empty")
        if self.policy_kind != "trained":
            raise ValueError("policy_kind must be 'trained'")
        for digest_value, label in (
            (self.trainer_fingerprint or None, "trainer fingerprint"),
            (self.provider_invariant_fingerprint or None, "provider invariant fingerprint"),
            (
                self.provider_deployment_compatibility_fingerprint or None,
                "provider deployment compatibility fingerprint",
            ),
        ):
            if digest_value is not None:
                _sha256(digest_value, label)
        for mapping_value, label in (
            (self.trainer_configuration, "trainer configuration"),
            (self.execution_metadata, "execution metadata"),
            (self.environment_lock, "environment lock"),
            (self.lineage, "controller lineage"),
        ):
            json_fingerprint(string_mapping(mapping_value, label))


Controller = FeedforwardController | PolicyController


def _sha256(value: str, label: str) -> str:
    """Require one lowercase SHA-256 digest."""
    digest = value.strip().lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return digest


def _string_mapping(value: object, label: str) -> Mapping[str, str]:
    """Require one string-to-string mapping."""
    mapping = string_mapping(value, label)
    result: dict[str, str] = {}
    for key, item in mapping.items():
        if not key.strip() or not isinstance(item, str) or not item.strip():
            raise TypeError(f"{label} must map non-empty strings to non-empty strings")
        result[key] = item
    return result


def _validate_representation_bridge(
    value: Mapping[str, object],
    *,
    source_representation: tuple[str, str],
    deployment_representation: tuple[str, str],
) -> None:
    """Require passed fingerprint-bound evidence for a representation transition."""
    bridge = dict(string_mapping(value, "controller representation bridge"))
    fingerprint = _sha256(
        str(bridge.pop("evidence_fingerprint", "")),
        "representation bridge evidence fingerprint",
    )
    if json_fingerprint(bridge) != fingerprint:
        raise ValueError("controller representation bridge fingerprint mismatch")
    if bridge.get("status") != "passed":
        raise ValueError("controller representation bridge must have status 'passed'")
    source = string_mapping(bridge.get("source"), "representation bridge source")
    deployment = string_mapping(bridge.get("deployment"), "representation bridge deployment")
    if (
        source.get("representation_id"),
        source.get("representation_fingerprint"),
    ) != source_representation:
        raise ValueError("controller representation bridge source mismatch")
    if (
        deployment.get("representation_id"),
        deployment.get("representation_fingerprint"),
    ) != deployment_representation:
        raise ValueError("controller representation bridge deployment mismatch")


def _float(value: object, label: str) -> float:
    """Require one finite numeric scalar.

    Args:
        value: Candidate scalar.
        label: Human-readable validation label.

    Returns:
        Validated float.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _string_tuple(value: object, label: str) -> tuple[str, ...]:
    """Require one sequence of non-empty strings.

    Args:
        value: Candidate JSON list.
        label: Human-readable validation label.

    Returns:
        Validated string tuple.
    """
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    return tuple(non_empty(str(item), f"{label} item") for item in value)


def _integer_tuple(value: object, label: str) -> tuple[int, ...]:
    """Require one JSON list of positive integers.

    Args:
        value: Candidate JSON list.
        label: Human-readable validation label.

    Returns:
        Validated integer tuple.
    """
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in value
    ):
        raise TypeError(f"{label} must be a list of positive integers")
    return tuple(value)


def _joint_name_mapping(value: object, label: str) -> dict[str, tuple[str, ...]]:
    """Convert one JSON joint-name mapping into immutable tuples.

    Args:
        value: Candidate JSON mapping.
        label: Human-readable validation label.

    Returns:
        Validated joint-name mapping.
    """
    raw = string_mapping(value, label)
    return {name: _string_tuple(joints, f"{label}.{name}") for name, joints in raw.items()}
