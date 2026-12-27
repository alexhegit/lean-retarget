"""Asset-scoped collision meshes and native capsules in object-part frames."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from leanretarget.contracts.demo import ObjectMesh
from leanretarget.fields import as_text, json_sha256, sha256_digest

OBJECT_CONVEX_DECOMPOSITION_SCHEMA_VERSION = "1"
OBJECT_COLLISION_RESOURCE_ARTIFACT_TYPE = "leanretarget.object_collision_resource"
OBJECT_COLLISION_RESOURCE_ARTIFACT_SCHEMA_VERSION = "1"
OBJECT_COLLISION_FRAME = "object_part_local"
OBJECT_COLLISION_UNIT = "m"


def _json_mapping(value: Mapping[str, object], label: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    try:
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} must be JSON serializable") from error


def mesh_fingerprint(mesh: ObjectMesh) -> dict[str, str]:
    """Return stable byte hashes for one object-part mesh."""
    return {
        "vertices_sha256": hashlib.sha256(
            np.ascontiguousarray(mesh.vertices, dtype="<f8").tobytes()
        ).hexdigest(),
        "faces_sha256": hashlib.sha256(
            np.ascontiguousarray(mesh.faces, dtype="<i8").tobytes()
        ).hexdigest(),
    }


def collision_piece_sort_key(
    piece: ConvexCollisionPiece | CapsuleCollisionPiece,
) -> tuple[str, str, str, str]:
    if isinstance(piece, CapsuleCollisionPiece):
        return piece.object_part, json_sha256(piece.to_mapping()), "", piece.name
    fingerprints = mesh_fingerprint(piece.mesh)
    return (
        piece.object_part,
        str(fingerprints["vertices_sha256"]),
        str(fingerprints["faces_sha256"]),
        piece.name,
    )


@dataclass(frozen=True, slots=True)
class ConvexCollisionPiece:
    """One convex mesh in an object part's local frame."""

    name: str
    object_part: str
    mesh: ObjectMesh

    def __post_init__(self) -> None:
        as_text(self.name, "convex collision piece name")
        as_text(self.object_part, "convex collision piece object_part")
        self.mesh.validate(f"convex collision piece {self.name!r}")

    def to_mapping(self) -> dict[str, object]:
        return {"name": self.name, "object_part": self.object_part, **mesh_fingerprint(self.mesh)}


@dataclass(frozen=True, slots=True)
class CapsuleCollisionPiece:
    """Native capsule: half_length_m is half the distance between hemisphere centers."""

    name: str
    object_part: str
    radius_m: float
    half_length_m: float
    pos_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        as_text(self.name, "capsule collision piece name")
        as_text(self.object_part, "capsule collision piece object_part")
        for key in ("radius_m", "half_length_m"):
            value = float(getattr(self, key))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"capsule {key} must be positive and finite")
            object.__setattr__(self, key, value)
        for key, size in (("pos_m", 3), ("quat_wxyz", 4)):
            value = np.asarray(getattr(self, key), dtype=float)
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"capsule {key} must contain {size} finite values")
            object.__setattr__(self, key, tuple(float(v) for v in value))
        if not np.isclose(np.linalg.norm(self.quat_wxyz), 1, rtol=0, atol=1e-8):
            raise ValueError("capsule quaternion must be normalized")

    def to_mapping(self) -> dict[str, object]:
        return {
            "name": self.name,
            "object_part": self.object_part,
            "type": "capsule",
            "radius_m": self.radius_m,
            "half_length_m": self.half_length_m,
            "pos_m": list(self.pos_m),
            "quat_wxyz": list(self.quat_wxyz),
        }


@dataclass(frozen=True, slots=True)
class ObjectConvexDecomposition:
    """Asset-scoped collision pieces; retain the existing mesh resource identity."""

    object_asset_id: str
    object_asset_fingerprint: str
    recipe_id: str
    source_mesh_variant: str
    generator: str
    generator_version: str
    configuration: Mapping[str, object]
    frame: str = OBJECT_COLLISION_FRAME
    unit: str = OBJECT_COLLISION_UNIT
    pieces: tuple[ConvexCollisionPiece | CapsuleCollisionPiece, ...] = ()
    derivation_fingerprint: str = ""
    resource_fingerprint: str = ""

    def __post_init__(self) -> None:
        as_text(self.object_asset_id, "object collision object_asset_id")
        sha256_digest(self.object_asset_fingerprint, "object collision object_asset_fingerprint")
        as_text(self.recipe_id, "object collision recipe_id")
        as_text(self.source_mesh_variant, "object collision source_mesh_variant")
        as_text(self.generator, "object collision generator")
        as_text(self.generator_version, "object collision generator_version")
        if self.frame != OBJECT_COLLISION_FRAME:
            raise ValueError("object collision frame must be 'object_part_local'")
        if self.unit != OBJECT_COLLISION_UNIT:
            raise ValueError("object collision unit must be 'm'")
        _json_mapping(self.configuration, "object collision configuration")
        if not self.pieces:
            raise ValueError("object collision decomposition must contain pieces")
        names = tuple((piece.object_part, piece.name) for piece in self.pieces)
        if len(set(names)) != len(names):
            raise ValueError("object collision piece names must be unique per object part")
        if self.pieces != tuple(sorted(self.pieces, key=collision_piece_sort_key)):
            raise ValueError("object collision pieces must use deterministic order")
        sha256_digest(self.derivation_fingerprint, "object collision derivation_fingerprint")
        sha256_digest(self.resource_fingerprint, "object collision resource_fingerprint")
        if self.expected_derivation_fingerprint() != self.derivation_fingerprint:
            raise ValueError("object collision derivation_fingerprint does not match provenance")
        if self.expected_resource_fingerprint() != self.resource_fingerprint:
            raise ValueError("object collision resource_fingerprint does not match pieces")

    def provenance_mapping(self) -> dict[str, object]:
        """Return metadata that identifies generation, but not output mesh bytes."""
        return {
            "object_asset_id": self.object_asset_id,
            "object_asset_fingerprint": self.object_asset_fingerprint,
            "recipe_id": self.recipe_id,
            "source_mesh_variant": self.source_mesh_variant,
            "generator": self.generator,
            "generator_version": self.generator_version,
            "configuration": dict(self.configuration),
            "frame": self.frame,
            "unit": self.unit,
        }

    def expected_derivation_fingerprint(self) -> str:
        return json_sha256(self.provenance_mapping())

    def expected_resource_fingerprint(self) -> str:
        return json_sha256(
            {
                "derivation_fingerprint": self.derivation_fingerprint,
                "pieces": [piece.to_mapping() for piece in self.pieces],
            }
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            **self.provenance_mapping(),
            "pieces": [piece.to_mapping() for piece in self.pieces],
            "derivation_fingerprint": self.derivation_fingerprint,
            "resource_fingerprint": self.resource_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class ObjectCollisionResourceBinding:
    """Sequence-local binding from an object instance to an asset resource."""

    object_instance_id: str
    object_asset_fingerprint: str
    resource_fingerprint: str
    resource_ref: Mapping[str, object] | None = None
    resource: ObjectConvexDecomposition | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        as_text(self.object_instance_id, "object collision binding object_instance_id")
        sha256_digest(self.object_asset_fingerprint, "object collision binding asset fingerprint")
        sha256_digest(self.resource_fingerprint, "object collision binding resource fingerprint")
        if self.resource is None and self.resource_ref is None:
            raise ValueError("object collision binding needs a resource or resource_ref")
        if self.resource is not None:
            if self.resource.object_asset_fingerprint != self.object_asset_fingerprint:
                raise ValueError("object collision binding asset lineage mismatch")
            if self.resource.resource_fingerprint != self.resource_fingerprint:
                raise ValueError("object collision binding resource fingerprint mismatch")
        if self.resource_ref is not None:
            _validate_resource_ref(self.resource_ref, self.resource_fingerprint)

    def to_mapping(self) -> dict[str, object]:
        if self.resource_ref is None:
            raise ValueError("object collision binding has no persisted resource_ref")
        return {
            "object_instance_id": self.object_instance_id,
            "object_asset_fingerprint": self.object_asset_fingerprint,
            "resource_fingerprint": self.resource_fingerprint,
            "resource": dict(self.resource_ref),
        }

    def with_ref(self, resource_ref: Mapping[str, object]) -> "ObjectCollisionResourceBinding":
        return ObjectCollisionResourceBinding(
            object_instance_id=self.object_instance_id,
            object_asset_fingerprint=self.object_asset_fingerprint,
            resource_fingerprint=self.resource_fingerprint,
            resource_ref=dict(resource_ref),
            resource=self.resource,
        )


def _validate_resource_ref(reference: Mapping[str, object], fingerprint: str) -> None:
    artifact_type = as_text(
        reference.get("artifact_type"), "object collision resource artifact_type"
    )
    if artifact_type != OBJECT_COLLISION_RESOURCE_ARTIFACT_TYPE:
        raise ValueError("object collision binding references an unsupported artifact type")
    schema_version = as_text(
        reference.get("schema_version"), "object collision resource schema_version"
    )
    if schema_version != OBJECT_COLLISION_RESOURCE_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("object collision binding references an unsupported artifact schema")
    if (
        sha256_digest(
            reference.get("fingerprint"), "object collision resource reference fingerprint"
        )
        != fingerprint
    ):
        raise ValueError("object collision resource reference fingerprint mismatch")
    path = as_text(reference.get("path"), "object collision resource reference path")
    from pathlib import Path

    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("object collision resource reference path must be scoped and relative")
