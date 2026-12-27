"""Contracts for immutable enrichments derived from canonical human demonstrations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from leanretarget.fields import finite_array, non_empty

if TYPE_CHECKING:
    from leanretarget.contracts.contact_reference import ContactReference
    from leanretarget.postprocess_human_demo.processor import FixedObjectPointProfile

from leanretarget.contracts.demo import CanonicalSupportGeometry, HumanDemo
from leanretarget.contracts.object_collision import ObjectCollisionResourceBinding
from leanretarget.contracts.object_physics import JointPhysics, PartPhysics

POSTPROCESSED_HUMAN_DEMO_SCHEMA_VERSION = "10"


@dataclass(frozen=True, slots=True)
class PostprocessingProvenance:
    """Record how canonical data was enriched for downstream retargeting."""

    postprocessor: str
    postprocessor_version: str
    configuration: Mapping[str, object] = field(default_factory=dict)
    operations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate stable postprocessor identity and operation names.

        Args:
            None.

        Returns:
            None.
        """
        non_empty(self.postprocessor, "postprocessor")
        non_empty(self.postprocessor_version, "postprocessor_version")
        if any(not operation.strip() for operation in self.operations):
            raise ValueError("postprocessing operations must be non-empty strings")


@dataclass(frozen=True, slots=True)
class ObjectPointProfilePart:
    """One named static point set in an articulated object-part local frame."""

    object_part: str
    point_names: tuple[str, ...]
    positions: np.ndarray

    def __post_init__(self) -> None:
        """Validate stable point identities and finite ``(N,3)`` coordinates."""
        non_empty(self.object_part, "object-point object_part")
        if not self.point_names or len(set(self.point_names)) != len(self.point_names):
            raise ValueError("object-point point_names must be non-empty and unique")
        if any(not name.strip() for name in self.point_names):
            raise ValueError("object-point point_names must contain non-empty strings")
        positions = finite_array(self.positions, "object-point positions")
        expected = (len(self.point_names), 3)
        if positions.shape != expected:
            raise ValueError(f"object-point positions must have shape {expected}")


def _validate_source_frame_window(window: object) -> tuple[int, int]:
    """Validate a zero-based, half-open canonical source interval."""
    if (
        not isinstance(window, (tuple, list))
        or len(window) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in window)
        or not 0 <= window[0] < window[1]
    ):
        raise ValueError("source_frame_window requires integer bounds 0 <= start < end")
    return window[0], window[1]


def select_demo_frames(demo: HumanDemo, window: tuple[int, int] | None) -> HumanDemo:
    """Select aligned source frames, preserving timestamps and static geometry."""
    if window is None:
        return demo
    start, end = _validate_source_frame_window(window)
    if end > len(demo.timestamps):
        raise ValueError("source_frame_window end exceeds canonical source frame count")

    def sliced(track: Any, fields: tuple[str, ...]) -> Any:
        return replace(
            track,
            **{
                name: np.ascontiguousarray(np.asarray(getattr(track, name))[start:end])
                for name in fields
                if getattr(track, name) is not None
            },
        )

    return replace(
        demo,
        timestamps=np.ascontiguousarray(demo.timestamps[start:end]),
        hands={
            side: sliced(hand, ("wrist_pose", "keypoints", "orientations", "validity"))
            for side, hand in demo.hands.items()
        },
        objects={
            name: sliced(track, ("root_pose", "q", "validity"))
            for name, track in demo.objects.items()
        },
        hand_surfaces={
            side: sliced(surface, ("vertices", "validity"))
            for side, surface in demo.hand_surfaces.items()
        },
    )


def select_demo_hands(demo: HumanDemo, hand_sides: object) -> HumanDemo:
    """Select a source hand subset without changing trajectories or objects.

    Args:
        demo: Source demonstration whose arrays remain unchanged.
        hand_sides: Explicit hand sides, or None to keep every source hand.

    Returns:
        A demonstration containing only the selected hand-related mappings.
    """
    if hand_sides is None:
        return demo
    if (
        not isinstance(hand_sides, (tuple, list))
        or not hand_sides
        or any(side not in ("left", "right") for side in hand_sides)
        or len(set(hand_sides)) != len(hand_sides)
    ):
        raise ValueError("hand_sides must contain unique left/right values")
    missing = set(hand_sides) - set(demo.hands)
    if missing:
        raise ValueError(f"hand_sides references absent source hands: {sorted(missing)}")
    assignments = {
        side: object_id
        for side, object_id in demo.hand_object_assignments.items()
        if side in hand_sides
    }
    return replace(
        demo,
        hands={side: hand for side, hand in demo.hands.items() if side in hand_sides},
        hand_surfaces={
            side: surface for side, surface in demo.hand_surfaces.items() if side in hand_sides
        },
        hand_object_assignments=assignments,
    )


@dataclass(frozen=True, slots=True)
class PostprocessedHumanDemo:
    """Canonical data, optionally scoped to selected hands, plus additive capabilities."""

    schema_version: str
    postprocessed_demo_id: str
    demo: HumanDemo
    source_artifact_fingerprint: str
    provenance: PostprocessingProvenance
    fixed_object_point_profiles: Mapping[str, "FixedObjectPointProfile"] = field(
        default_factory=dict
    )
    object_collision_resources: Mapping[str, ObjectCollisionResourceBinding] = field(
        default_factory=dict
    )
    # None preserves the complete canonical source for existing postprocessors.
    hand_sides: tuple[str, ...] | None = None
    contact_reference: "ContactReference | None" = None
    # The table of the task.
    table: CanonicalSupportGeometry | None = None
    # Canonical source interval used to generate the overlay, before later IK slicing.
    source_frame_window: tuple[int, int] | None = None
    object_physics: Mapping[str, Mapping[str, PartPhysics]] = field(default_factory=dict)
    object_joint_physics: Mapping[str, Mapping[str, JointPhysics]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate declared hand selection and additive capabilities.

        Args:
            None.

        Returns:
            None.
        """
        non_empty(self.schema_version, "postprocessed schema_version")
        non_empty(self.postprocessed_demo_id, "postprocessed_demo_id")
        non_empty(self.source_artifact_fingerprint, "source_artifact_fingerprint")
        for instance, joints in self.object_joint_physics.items():
            if instance not in self.demo.objects:
                raise ValueError(f"unknown object_joint_physics instance {instance!r}")
            if set(joints) != set(self.demo.objects[instance].joint_names):
                raise ValueError(f"object_joint_physics joints differ for {instance!r}")
            if any(j.damping is None or j.friction is None for j in joints.values()):
                raise ValueError("resolved joint physics requires damping and friction")
        for instance, parts in self.object_physics.items():
            if instance not in self.demo.objects:
                raise ValueError(f"unknown object_physics instance {instance!r}")
            for properties in parts.values():
                properties.require_complete()
        if self.source_frame_window is not None:
            _validate_source_frame_window(self.source_frame_window)
        if self.table is not None:
            from leanretarget.tabletop import resolve_table

            resolve_table(self.table)
        if self.hand_sides is not None:
            select_demo_hands(self.demo, self.hand_sides)
            if set(self.hand_sides) != set(self.demo.hands):
                raise ValueError("postprocessed hand_sides must match demo hands exactly")
        for object_key, point_profile in self.fixed_object_point_profiles.items():
            non_empty(object_key, "Fixed object-point profile key")
            if object_key != point_profile.object_instance_id:
                raise ValueError(
                    "Fixed object-point profile mapping key must equal object identity"
                )
            if object_key not in self.demo.objects:
                raise ValueError("Fixed object-point profile references an absent canonical object")
        for object_key, binding in self.object_collision_resources.items():
            non_empty(object_key, "object collision resource binding key")
            if object_key != binding.object_instance_id:
                raise ValueError("object collision resource mapping key must equal object identity")
            if object_key not in self.demo.objects:
                raise ValueError(
                    "object collision resource binding references an absent canonical object"
                )
