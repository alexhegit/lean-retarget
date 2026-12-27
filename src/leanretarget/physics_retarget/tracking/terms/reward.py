"""Reward configuration of RL tracking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from dataclasses import field as dataclass_field
from math import radians

import numpy as np

from leanretarget.physics_retarget.tracking.terms.hand_tracking import (
    HandTrackingTerm,
    hand_tracking_from_mapping,
    joint_target_acceleration_from_mapping,
)

REWARD_WEIGHT_NAMES = (
    "object_keypoint",
    "object_linear_velocity",
    "object_angular_velocity",
    "action_l2",
    "action_out_of_bounds",
    "constant_baseline",
)
# Reward contract fields read by reward_extensions_from_mapping.
REWARD_EXTENSION_FIELDS = frozenset({
    "object_joint", "object_orientation", "hand_tracking", "joint_target_acceleration", "contact",
})


def reward_weights_from_mapping(value: Mapping[str, object]) -> dict[str, float]:
    """Validate the explicit native reward weights; zero disables a term."""
    missing = set(REWARD_WEIGHT_NAMES) - set(value)
    unknown = set(value) - set(REWARD_WEIGHT_NAMES)
    if missing or unknown:
        raise ValueError(
            f"reward weights: missing {sorted(missing)}, unknown {sorted(unknown)}"
        )
    weights = {}
    for name in REWARD_WEIGHT_NAMES:
        item = value[name]
        if isinstance(item, bool) or not np.isfinite(float(item)) or float(item) < 0:
            raise ValueError(f"reward.{name} must be finite and nonnegative")
        weights[name] = float(item)
    return weights


@dataclass(frozen=True, slots=True)
class RewardParameters:
    """Reward decay scales and failure density for the native task."""

    object_keypoint_scale_m: float = 0.02
    object_linear_velocity_scale_m_s: float = 0.1
    object_angular_velocity_scale_rad_s: float = 0.5
    action_l2_scale: float = 1.0
    action_out_of_bounds_scale: float = 1.0
    failure_penalty: float = -30.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not np.isfinite(value):
                raise ValueError(f"reward.parameters.{field.name} must be finite")
            if field.name == "failure_penalty":
                if value > 0:
                    raise ValueError("reward.parameters.failure_penalty must be nonpositive")
            elif value <= 0:
                raise ValueError(f"reward.parameters.{field.name} must be positive")


@dataclass(frozen=True, slots=True)
class FlashChordContactConfig:
    """FlashCHORD's default contact terms (wrench-space support); weights keep their sign."""

    wrench_support_weight: float = 10.0
    wrench_support_tolerance: float = 0.1
    wrench_support_var: float = 0.1
    missed_contact_weight: float = -1.0
    unintended_contact_weight: float = -10.0
    num_wrench_basis: int = 512
    num_friction_cone_edges: int = 8
    friction_coefficient: float = 0.1
    wrench_basis_seed: int = 0
    reference_contact_threshold_m: float = 0.01
    reference_surface_samples_per_part: int = 4096

    @property
    def weights(self) -> tuple[float, float, float]:
        """In the order of the reward terms; 0 turns a term off."""
        return (
            self.wrench_support_weight, self.missed_contact_weight, self.unintended_contact_weight
        )

    def __post_init__(self) -> None:
        for name in ("wrench_support_weight", "missed_contact_weight", "unintended_contact_weight"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"FlashCHORD contact {name} must be finite")
        if not np.isfinite(self.wrench_support_tolerance) or self.wrench_support_tolerance < 0.0:
            raise ValueError("FlashCHORD wrench_support.tolerance must be nonnegative")
        if not np.isfinite(self.wrench_support_var) or self.wrench_support_var <= 0.0:
            raise ValueError("FlashCHORD wrench_support.var must be positive")
        if not np.isfinite(self.friction_coefficient) or self.friction_coefficient < 0.0:
            raise ValueError("FlashCHORD friction_coefficient must be nonnegative")
        if (
            not np.isfinite(self.reference_contact_threshold_m)
            or self.reference_contact_threshold_m <= 0.0
        ):
            raise ValueError("FlashCHORD reference.contact_threshold_m must be positive")
        for name in (
            "num_wrench_basis", "num_friction_cone_edges", "reference_surface_samples_per_part",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"FlashCHORD {name} must be a positive integer")
        if isinstance(self.wrench_basis_seed, bool) or not isinstance(self.wrench_basis_seed, int):
            raise ValueError("FlashCHORD wrench_basis_seed must be an integer")


def flashchord_contact_from_mapping(value: Mapping[str, object]) -> FlashChordContactConfig:
    """Parse the enabled ``reward.contact.flashchord`` block."""
    expected = {
        "enabled", "wrench_support", "missed_contact", "unintended_contact", "num_wrench_basis",
        "num_friction_cone_edges", "friction_coefficient", "wrench_basis_seed", "reference",
    }
    if not isinstance(value, Mapping) or set(value) - expected:
        raise ValueError(f"reward.contact.flashchord fields must be a subset of {sorted(expected)}")

    def block(name: str, fields: set[str]) -> Mapping[str, object]:
        item = value.get(name, {})
        if not isinstance(item, Mapping) or set(item) - fields:
            raise ValueError(f"reward.contact.flashchord.{name} has unknown fields")
        return item

    support = block("wrench_support", {"weight", "tolerance", "var"})
    missed = block("missed_contact", {"weight"})
    unintended = block("unintended_contact", {"weight"})
    reference = block("reference", {"contact_threshold_m", "surface_samples_per_part"})
    default = FlashChordContactConfig()
    return FlashChordContactConfig(
        wrench_support_weight=float(support.get("weight", default.wrench_support_weight)),
        wrench_support_tolerance=float(
            support.get("tolerance", default.wrench_support_tolerance)
        ),
        wrench_support_var=float(support.get("var", default.wrench_support_var)),
        missed_contact_weight=float(missed.get("weight", default.missed_contact_weight)),
        unintended_contact_weight=float(
            unintended.get("weight", default.unintended_contact_weight)
        ),
        num_wrench_basis=value.get("num_wrench_basis", default.num_wrench_basis),
        num_friction_cone_edges=value.get(
            "num_friction_cone_edges", default.num_friction_cone_edges
        ),
        friction_coefficient=float(
            value.get("friction_coefficient", default.friction_coefficient)
        ),
        wrench_basis_seed=value.get("wrench_basis_seed", default.wrench_basis_seed),
        reference_contact_threshold_m=float(
            reference.get("contact_threshold_m", default.reference_contact_threshold_m)
        ),
        reference_surface_samples_per_part=reference.get(
            "surface_samples_per_part", default.reference_surface_samples_per_part
        ),
    )


@dataclass(frozen=True, slots=True)
class RewardExtensions:
    """Object-angle, contact, hand tracking and joint-target rewards for TRACKING."""

    object_joint_weight: float = 0.3
    object_joint_scale_rad: float = radians(12.0)
    object_orientation_weight: float = 0.3
    object_orientation_scale_rad: float = radians(12.0)
    contact_event_weight: float = 0.0
    contact_distance_weight: float = 0.0
    contact_distance_std_m: float = 0.03
    contact_flashchord: FlashChordContactConfig | None = None
    # Enabled terms only.
    hand_tracking: tuple[HandTrackingTerm, ...] = ()
    # Enabled costs: absolute (the joint target) and relative (target minus action base).
    joint_target_acceleration: Mapping[str, float] = dataclass_field(default_factory=dict)

    @property
    def hand_errors(self) -> frozenset[str]:
        """The hand errors the enabled terms score."""
        return frozenset(term.error for term in self.hand_tracking)

    @property
    def robot_weights(self) -> dict[str, float]:
        """Weights of the hand tracking and joint-target terms by name."""
        return {
            **{term.name: term.weight for term in self.hand_tracking},
            **{f"joint_target_acceleration_{name}": weight
               for name, weight in self.joint_target_acceleration.items()},
        }

    @property
    def contact_flashchord_active(self) -> bool:
        return self.contact_flashchord is not None and any(self.contact_flashchord.weights)

    @property
    def contact_active(self) -> bool:
        return self.contact_event_weight > 0.0 or self.contact_distance_weight > 0.0


def reward_extensions_from_mapping(value: Mapping[str, object] | None) -> RewardExtensions:
    """Parse optional reward blocks with strict local defaults."""
    raw = value or {}
    unknown = set(raw) - REWARD_EXTENSION_FIELDS
    if unknown:
        raise ValueError(f"reward contains unknown extension fields: {sorted(unknown)}")

    def section(
        parent: Mapping[str, object], name: str, fields: set[str], prefix: str = "reward"
    ) -> Mapping[str, object]:
        block = parent.get(name, {})
        if not isinstance(block, Mapping):
            raise TypeError(f"{prefix}.{name} must be a mapping")
        if set(block) - fields:
            raise ValueError(f"{prefix}.{name} has unknown fields")
        return block

    joint = section(raw, "object_joint", {"enabled", "weight", "scale_rad"})
    orientation = section(raw, "object_orientation", {"enabled", "weight", "scale_rad"})
    for name, block in (("object_joint", joint), ("object_orientation", orientation)):
        if type(block.get("enabled", True)) is not bool:
            raise TypeError(f"reward.{name}.enabled must be boolean")
    contact = section(raw, "contact", {"event", "distance", "geometry", "flashchord"})
    event = section(contact, "event", {"weight"}, "reward.contact")
    distance = section(contact, "distance", {"weight", "std_m"}, "reward.contact")
    # Task specs saved before December 26, 2026 carry the removed geometry reward, disabled.
    if contact.get("geometry", {}).get("enabled", False) is not False:
        raise ValueError("the contact geometry reward was removed")
    flashchord = contact.get("flashchord")
    if flashchord is not None:
        if not isinstance(flashchord, Mapping):
            raise TypeError("reward.contact.flashchord must be a mapping")
        if flashchord.get("enabled", False) is not True:
            raise ValueError("reward.contact.flashchord is persisted only when enabled")
        flashchord = flashchord_contact_from_mapping(flashchord)

    def nonnegative(block: Mapping[str, object], key: str, default: float, label: str) -> float:
        item = block.get(key, default)
        if isinstance(item, bool) or not np.isfinite(float(item)) or float(item) < 0.0:
            raise ValueError(f"{label} must be finite and nonnegative")
        return float(item)

    def positive(block: Mapping[str, object], key: str, default: float, label: str) -> float:
        item = block.get(key, default)
        if isinstance(item, bool) or not np.isfinite(float(item)) or float(item) <= 0.0:
            raise ValueError(f"{label} must be finite and positive")
        return float(item)

    return RewardExtensions(
        object_joint_weight=nonnegative(joint, "weight", 0.3, "reward.object_joint.weight")
        * joint.get("enabled", True),
        object_joint_scale_rad=positive(
            joint, "scale_rad", radians(12.0), "reward.object_joint.scale_rad"
        ),
        object_orientation_weight=nonnegative(
            orientation, "weight", 0.3, "reward.object_orientation.weight"
        ) * orientation.get("enabled", True),
        object_orientation_scale_rad=positive(
            orientation, "scale_rad", radians(12.0), "reward.object_orientation.scale_rad"
        ),
        contact_event_weight=nonnegative(event, "weight", 0.0, "reward.contact.event.weight"),
        contact_distance_weight=nonnegative(
            distance, "weight", 0.0, "reward.contact.distance.weight"
        ),
        contact_distance_std_m=positive(distance, "std_m", 0.03, "reward.contact.distance.std_m"),
        contact_flashchord=flashchord,
        hand_tracking=(
            hand_tracking_from_mapping(raw["hand_tracking"]) if "hand_tracking" in raw else ()
        ),
        joint_target_acceleration=(
            joint_target_acceleration_from_mapping(raw["joint_target_acceleration"])
            if "joint_target_acceleration" in raw else {}
        ),
    )
