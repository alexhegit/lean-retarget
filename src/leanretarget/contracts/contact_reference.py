"""Shared human-segment and robot-group contact references."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SEGMENT_NAMES = tuple(
    f"{finger}_{segment}"
    for finger in FINGERS
    for segment in (
        ("metacarpal", "proximal", "distal")
        if finger == "thumb"
        else ("proximal", "middle", "distal")
    )
)
SEGMENT_ENDPOINTS = tuple(
    (1 + 4 * finger + slot, 2 + 4 * finger + slot) for finger in range(5) for slot in range(3)
)
CONTACT_LINK_NAMES = (*SEGMENT_NAMES, "palm")


@dataclass(frozen=True)
class SurfacePartition:
    """Fixed native MANO labels and barycentric samples; palm is label 15."""

    topology_fingerprint: str
    model_fingerprint: str
    vertex_segment_ids: np.ndarray
    face_indices: np.ndarray
    barycentric: np.ndarray
    sample_segment_ids: np.ndarray

    def validate(self, surface) -> None:
        if (
            not surface.verified
            or surface.provenance.get("vertex_order") != "licensed_mano_778_native"
            or surface.topology_fingerprint != self.topology_fingerprint
            or surface.source_fingerprint != self.model_fingerprint
        ):
            raise ValueError("Contact partition does not match the canonical MANO surface")
        if self.vertex_segment_ids.shape != (778,):
            raise ValueError("Contact partition requires native MANO 778 vertex order")
        n = len(self.face_indices)
        if n == 0 or self.barycentric.shape != (n, 3) or self.sample_segment_ids.shape != (n,):
            raise ValueError("Contact sample shapes do not agree")
        if (
            self.face_indices.dtype.kind not in "iu"
            or np.any(self.face_indices < 0)
            or np.any(self.face_indices >= 1538)
        ):
            raise ValueError("Contact samples must exclude the artificial wrist cap")
        if (
            not np.isfinite(self.barycentric).all()
            or np.any(self.barycentric < 0)
            or not np.allclose(self.barycentric.sum(axis=1), 1)
        ):
            raise ValueError("invalid contact barycentric samples")
        for ids in (self.vertex_segment_ids, self.sample_segment_ids):
            if ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids > 15)):
                raise ValueError("invalid contact segment labels")
        if set(range(15)) - set(self.sample_segment_ids):
            raise ValueError("Contact samples must cover every finger segment")

    def positions(self, surface, frame: int) -> np.ndarray:
        triangles = surface.vertices[frame, surface.faces[self.face_indices]]
        return np.einsum("ni,nij->nj", self.barycentric, triangles)


@dataclass(frozen=True)
class ObjectContacts:
    asset_fingerprint: str
    part_names: tuple[str, ...]
    is_contact: np.ndarray
    point_local: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class ContactReference:
    """Geometric reference, never an assertion of physical contact."""

    kind: str
    timestamps: np.ndarray
    source_frame_indices: np.ndarray
    hand_sides: tuple[str, ...]
    names: tuple[str, ...]
    objects: Mapping[str, ObjectContacts]
    parameters: Mapping[str, object]
    partitions: Mapping[str, SurfacePartition] = field(default_factory=dict)
    mapping_snapshot: Mapping[str, object] = field(default_factory=dict)
    robot_id: str = ""
    robot_asset_fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.kind not in {"human_segments", "robot_groups"}:
            raise ValueError("unknown contact kind")
        t = len(self.timestamps)
        if (
            t == 0
            or self.timestamps.shape != (t,)
            or not np.isfinite(self.timestamps).all()
            or np.any(np.diff(self.timestamps) <= 0)
        ):
            raise ValueError("Contact timestamps must increase strictly")
        if (
            self.source_frame_indices.shape != (t,)
            or self.source_frame_indices.dtype.kind not in "iu"
            or np.any(self.source_frame_indices < 0)
            or np.any(np.diff(self.source_frame_indices) < 0)
        ):
            raise ValueError("invalid contact source frame indices")
        if (
            not self.hand_sides
            or len(set(self.hand_sides)) != len(self.hand_sides)
            or set(self.hand_sides) - {"left", "right"}
            or not self.names
            or len(set(self.names)) != len(self.names)
        ):
            raise ValueError("invalid contact hand or segment/group names")
        if self.kind == "human_segments":
            if self.names not in (SEGMENT_NAMES, CONTACT_LINK_NAMES) or set(self.partitions) != set(
                self.hand_sides
            ):
                raise ValueError("human contacts require all named segments and partitions")
        elif not self.mapping_snapshot or not self.robot_id or not self.robot_asset_fingerprint:
            raise ValueError("robot contacts require a mapping snapshot and robot identity")
        if not self.objects:
            raise ValueError("Contact references require at least one object")
        for contact in self.objects.values():
            shape = (t, len(self.hand_sides), len(contact.part_names), len(self.names))
            if (
                not contact.part_names
                or len(set(contact.part_names)) != len(contact.part_names)
                or len(contact.asset_fingerprint) != 64
            ):
                raise ValueError("invalid contact object identity")
            if (
                contact.is_contact.shape != shape
                or contact.valid.shape != shape
                or contact.point_local.shape != (*shape, 3)
                or contact.is_contact.dtype != np.bool_
                or contact.valid.dtype != np.bool_
            ):
                raise ValueError("Contact arrays must have aligned T,H,P,S/G axes")
            if np.any(contact.is_contact & ~contact.valid):
                raise ValueError("invalid input cannot be labelled as contact")
            if not np.isfinite(contact.point_local).all() or np.any(
                contact.point_local[~contact.is_contact] != 0
            ):
                raise ValueError("Contact points must be finite with zero inactive placeholders")

    def validate_source(self, demo, assets) -> None:
        from leanretarget.contracts import object_asset_fingerprint

        if self.kind != "human_segments" or not np.array_equal(self.timestamps, demo.timestamps):
            raise ValueError("Human contact timeline mismatch")
        if set(self.hand_sides) != set(demo.hands):
            raise ValueError("Contact hand sides mismatch")
        for side in self.hand_sides:
            self.partitions[side].validate(demo.hand_surfaces[side])
        for name, contact in self.objects.items():
            asset = assets[demo.objects[name].asset_id]
            if (
                tuple(asset.parts) != contact.part_names
                or object_asset_fingerprint(asset) != contact.asset_fingerprint
            ):
                raise ValueError(
                    "Contact object parts or identity differ from the canonical source"
                )
