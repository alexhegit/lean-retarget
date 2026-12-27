"""Fixed object points and optional human contacts over an imported h2r scene."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from leanretarget.contracts import (
    POSTPROCESSED_HUMAN_DEMO_SCHEMA_VERSION,
    HumanDemo,
    ObjectAsset,
    ObjectCollisionResourceBinding,
    ObjectMesh,
    ObjectPointProfilePart,
    PostprocessedHumanDemo,
    PostprocessingProvenance,
    object_asset_fingerprint,
)
from leanretarget.contracts.object_physics import JointPhysics
from leanretarget.contracts.postprocessed_demo import select_demo_hands

if TYPE_CHECKING:
    from leanretarget.postprocess_human_demo.contacts import HumanContactConfig

LOGGER = logging.getLogger(__name__)


def _non_empty(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty")


def _json_mapping(value: Mapping[str, object], label: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    try:
        json.dumps(value, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} must be JSON serializable") from error


@dataclass(frozen=True, slots=True)
class FixedObjectPointProfile:
    """Tracking points of each object part, sampled from its surface."""

    object_instance_id: str
    tracking_parts: Mapping[str, ObjectPointProfilePart]
    frame: str = "object_part_local"
    unit: str = "m"
    generator: str = "leanretarget.human_features.surface_sampler"
    resource_id: str = "fixed_object_points_v1"
    configuration: Mapping[str, object] = field(default_factory=dict)
    provenance: Mapping[str, object] = field(default_factory=dict)
    source_fingerprints: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _non_empty(self.object_instance_id, "Fixed-point object_instance_id")
        if not isinstance(self.tracking_parts, Mapping) or not self.tracking_parts:
            raise ValueError("Fixed-point tracking_parts must be non-empty")
        for key, part in self.tracking_parts.items():
            _non_empty(str(key), "Fixed-point tracking_parts part key")
            if not isinstance(part, ObjectPointProfilePart):
                raise TypeError("Fixed-point tracking_parts values must be ObjectPointProfilePart")
            if key != part.object_part:
                raise ValueError(
                    "Fixed-point tracking_parts key must equal ObjectPointProfilePart.object_part"
                )
        if self.frame != "object_part_local":
            raise ValueError("Fixed-point object-point frame must be 'object_part_local'")
        if self.unit != "m":
            raise ValueError("Fixed-point object-point unit must be 'm'")
        _non_empty(self.generator, "Fixed-point object-point generator")
        _non_empty(self.resource_id, "Fixed-point object-point resource_id")
        _json_mapping(self.configuration, "Fixed-point object-point configuration")
        _json_mapping(self.provenance, "Fixed-point object-point provenance")
        if not isinstance(self.source_fingerprints, Mapping):
            raise TypeError("Fixed-point source_fingerprints must be a mapping")
        if set(self.source_fingerprints) != set(self.tracking_parts):
            raise ValueError("Fixed-point source_fingerprints must cover every object part")
        for fingerprint in self.source_fingerprints.values():
            if (
                not isinstance(fingerprint, str)
                or len(fingerprint) != 64
                or any(character not in "0123456789abcdef" for character in fingerprint)
            ):
                raise ValueError("Fixed-point source_fingerprints must be SHA-256 hex")

    def validate_object_parts(
        self, available_parts: Collection[str] | Mapping[str, object]
    ) -> None:
        """Require exact (not subset) coverage of a canonical object's parts."""
        names = tuple(available_parts)
        if set(self.tracking_parts) != set(names) or len(self.tracking_parts) != len(names):
            raise ValueError("Fixed-point object-point profile must cover all canonical parts")
        if isinstance(available_parts, Mapping) and tuple(self.tracking_parts) != names:
            raise ValueError(
                "Fixed-point object-point profile must cover canonical parts in stable order"
            )


def fixed_object_point_profile_fingerprint(
    profile: FixedObjectPointProfile,
    *,
    saved_interaction_parts: Mapping[str, ObjectPointProfilePart | None] | None = None,
) -> str:
    """Fingerprint identity, stable part order, arrays, config, provenance and sources.

    Artifacts saved before December 26, 2026 also hold hand-proximal interaction points, which
    are part of their fingerprint; ``saved_interaction_parts`` reproduces it.
    """

    def _part_payload(part: ObjectPointProfilePart | None) -> dict[str, object] | None:
        if part is None:
            return None
        array = np.ascontiguousarray(part.positions)
        return {
            "object_part": part.object_part,
            "point_names": list(part.point_names),
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }

    payload = {
        "object_instance_id": profile.object_instance_id,
        "frame": profile.frame,
        "unit": profile.unit,
        "generator": profile.generator,
        "resource_id": profile.resource_id,
        "configuration": dict(profile.configuration),
        "provenance": dict(profile.provenance),
        "source_fingerprints": dict(profile.source_fingerprints),
        "part_order": list(profile.tracking_parts),
        "tracking_parts": {
            key: _part_payload(part) for key, part in profile.tracking_parts.items()
        },
    }
    if saved_interaction_parts is not None:
        payload["interaction_parts"] = {
            key: _part_payload(part) for key, part in saved_interaction_parts.items()
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class HumanFeatureConfig:
    """Hydra-resolved deterministic sampler options."""

    hand_sides: tuple[str, ...] | None = None
    candidate_count_per_part: int = 512
    tracking_count: int = 25

    def __post_init__(self) -> None:
        for label, value in (
            ("candidate_count_per_part", self.candidate_count_per_part),
            ("tracking_count", self.tracking_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{label} must be a positive integer")
        sides = self.hand_sides
        if sides is not None and (
            not isinstance(sides, (tuple, list))
            or not sides
            or any(side not in ("left", "right") for side in sides)
            or len(set(sides)) != len(sides)
        ):
            raise ValueError("hand_sides must contain unique left/right values")


class HumanFeaturePostprocessor:
    """Generate fixed object points and optional human contact references."""

    postprocessor_key = "human_features"
    postprocessor_version = "1"

    def __init__(
        self,
        config: HumanFeatureConfig | None = None,
        contact_config: HumanContactConfig | None = None,
    ) -> None:
        self.config = config or HumanFeatureConfig()
        self.contact_config = contact_config

    @classmethod
    def from_options(cls, options: Mapping[str, object]) -> HumanFeaturePostprocessor:
        """Build from ``postprocess``; contacts are off unless enabled there."""
        from leanretarget.postprocess_human_demo.contacts import HumanContactConfig

        resolved: dict[str, Any] = dict(options)
        contacts = dict(resolved.pop("contacts", {}))
        enabled = contacts.pop("enabled", False)
        if not isinstance(enabled, bool):
            raise TypeError("contacts.enabled must be boolean")
        return cls(
            HumanFeatureConfig(**resolved), HumanContactConfig(**contacts) if enabled else None
        )

    def postprocess(
        self,
        demo: HumanDemo,
        object_assets: Mapping[str, ObjectAsset],
        *,
        source_artifact_fingerprint: str,
        collision_bindings: Mapping[str, ObjectCollisionResourceBinding],
    ) -> PostprocessedHumanDemo:
        """Prepare an imported demonstration for the later stages.

        Args:
            demo: Imported demonstration.
            object_assets: Meshes and joints of its objects.
            source_artifact_fingerprint: Identity of the imported artifact.
            collision_bindings: Collision shapes of its objects, passed on unchanged.

        Returns:
            The demonstration with points on the objects, optional human contact and the
            physical values of the scene.
        """
        demo = select_demo_hands(demo, self.config.hand_sides)
        profiles: dict[str, FixedObjectPointProfile] = {}
        for object_id in sorted(demo.objects):
            trajectory = demo.objects[object_id]
            try:
                asset = object_assets[trajectory.asset_id]
            except KeyError as error:
                raise ValueError(f"Fixed-point object {object_id!r} asset is missing") from error
            started = perf_counter()
            profiles[object_id] = self._point_profile(asset, object_id, source_artifact_fingerprint)
            LOGGER.info("Object points: %s %.3fs", object_id, perf_counter() - started)
        operations = [
            "deterministic_area_uniform_surface_candidates",
            "object_part_local_euclidean_fps",
        ]
        contacts = None
        if self.contact_config is not None:
            from leanretarget.postprocess_human_demo.contacts import (
                build_partitions,
                extract_contacts,
            )

            started = perf_counter()
            partitions = build_partitions(demo, self.contact_config)
            LOGGER.info("Contact partitions: %.3fs", perf_counter() - started)
            started = perf_counter()
            contacts = extract_contacts(demo, object_assets, partitions, self.contact_config)
            LOGGER.info("Contact extraction: %.3fs", perf_counter() - started)
            operations.append("fixed_mano_segment_surface_proximity")
        configuration = {
            "objects": sorted(demo.objects),
            "options": {**asdict(self.config), "hand_sides": tuple(demo.hands)},
            # Worker count and the local MANO asset location control execution only;
            # numerical artifact identity is unchanged.
            **(
                {
                    "contacts": {
                        key: value
                        for key, value in asdict(self.contact_config).items()
                        if key not in {"workers", "mano_assets_root"}
                    }
                }
                if self.contact_config
                else {}
            ),
        }
        config_hash = hashlib.sha256(
            json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        return PostprocessedHumanDemo(
            schema_version=POSTPROCESSED_HUMAN_DEMO_SCHEMA_VERSION,
            postprocessed_demo_id=f"{demo.demo_id}::{self.postprocessor_key}::{config_hash}",
            demo=demo,
            hand_sides=tuple(demo.hands),
            source_artifact_fingerprint=source_artifact_fingerprint,
            provenance=PostprocessingProvenance(
                postprocessor=self.postprocessor_key,
                postprocessor_version=self.postprocessor_version,
                configuration=configuration,
                operations=tuple(operations),
            ),
            fixed_object_point_profiles=profiles,
            object_collision_resources=collision_bindings,
            object_physics={
                name: dict(trajectory.physical_properties)
                for name, trajectory in demo.objects.items()
            },
            object_joint_physics={
                name: {
                    joint.name: JointPhysics(
                        limits=joint.limits, damping=joint.damping, friction=joint.friction
                    )
                    for joint in object_assets[trajectory.asset_id].joints
                }
                for name, trajectory in demo.objects.items()
            },
            # The table comes first among the supports.
            table=demo.support_geometries[0] if demo.support_geometries else None,
            contact_reference=contacts,
        )

    def _point_profile(
        self,
        asset: ObjectAsset,
        object_id: str,
        source_artifact_fingerprint: str,
    ) -> FixedObjectPointProfile:
        """Sample fixed points independently of collision and physical properties."""
        tracking_parts: dict[str, ObjectPointProfilePart] = {}
        source_fingerprints: dict[str, str] = {}
        resolved_counts: dict[str, dict[str, int]] = {}
        for part_name in asset.parts:
            mesh = asset.parts[part_name]
            try:
                candidates, centroid = _surface_candidates(
                    mesh, self.config.candidate_count_per_part
                )
            except ValueError as error:
                raise ValueError(
                    f"Fixed-point object {object_id!r} part {part_name!r} surface "
                    f"candidate generation failed: {error}"
                ) from error
            tracking_count = self.config.tracking_count
            if tracking_count > len(candidates):
                raise ValueError(
                    f"Fixed-point object {object_id!r} part {part_name!r} tracking "
                    f"count {tracking_count} exceeds candidate count {len(candidates)}"
                )
            tracking = _fps(candidates, tracking_count, centroid)
            tracking_parts[part_name] = ObjectPointProfilePart(
                object_part=part_name,
                point_names=tuple(
                    f"{part_name}_tracking_{index:04d}" for index in range(tracking.shape[0])
                ),
                positions=tracking,
            )
            source_fingerprints[part_name] = _mesh_fingerprint(mesh)
            resolved_counts[part_name] = {
                "candidate_count": len(candidates),
                "tracking_count": tracking_count,
            }
        provenance = {
            "source_artifact_fingerprint": source_artifact_fingerprint,
            "object_asset_fingerprint": object_asset_fingerprint(asset),
            "resolved_part_counts": resolved_counts,
        }
        return FixedObjectPointProfile(
            object_instance_id=object_id,
            tracking_parts=tracking_parts,
            configuration={
                "candidate_count_per_part": self.config.candidate_count_per_part,
                "tracking_count": self.config.tracking_count,
            },
            provenance=provenance,
            source_fingerprints=source_fingerprints,
        )


def _mesh_fingerprint(mesh: ObjectMesh) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(mesh.faces, dtype=np.int64).tobytes())
    return digest.hexdigest()


def _surface_candidates(mesh: ObjectMesh, count: int) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    if not np.isfinite(areas).all() or np.any(areas <= 0.0):
        raise ValueError("Fixed-point object mesh must contain finite non-zero-area triangles")
    weights = areas / float(areas.sum())
    exact = weights * count
    allocations = np.floor(exact).astype(np.int64)
    remainder = int(count - int(allocations.sum()))
    if remainder:
        order = sorted(
            range(len(areas)), key=lambda index: (-(exact[index] - allocations[index]), index)
        )
        for index in order[:remainder]:
            allocations[index] += 1
    points: list[np.ndarray] = []
    for face_index, (triangle, sample_count) in enumerate(zip(triangles, allocations, strict=True)):
        for sample_index in range(int(sample_count)):
            u = (sample_index + 0.5) / max(int(sample_count), 1)
            v = _van_der_corput(face_index * max(int(sample_count), 1) + sample_index + 1)
            root_u = np.sqrt(u)
            points.append(
                (1.0 - root_u) * triangle[0] + root_u * ((1.0 - v) * triangle[1] + v * triangle[2])
            )
    if not points:
        raise ValueError("Fixed-point surface candidate generation produced no points")
    candidates: list[np.ndarray] = []
    for point in points:
        if not any(np.array_equal(point, prior) for prior in candidates):
            candidates.append(point)
    result = np.ascontiguousarray(np.asarray(candidates, dtype=np.float64))
    centroid = np.average(triangles.mean(axis=1), axis=0, weights=areas)
    return result, np.asarray(centroid, dtype=np.float64)


def _van_der_corput(value: int) -> float:
    result = 0.0
    denominator = 1.0
    number = value
    while number:
        number, remainder = divmod(number, 2)
        denominator *= 2.0
        result += remainder / denominator
    return result


def _fps(points: np.ndarray, count: int, centroid: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if count > len(values):
        raise ValueError(f"FPS count {count} exceeds candidate count {len(values)}")
    first = int(np.argmin(np.sum((values - centroid) ** 2, axis=1)))
    selected = [first]
    minimum = np.sum((values - values[first]) ** 2, axis=1)
    minimum[first] = -1.0
    while len(selected) < count:
        index = int(np.argmax(minimum))
        selected.append(index)
        minimum = np.minimum(minimum, np.sum((values - values[index]) ** 2, axis=1))
        minimum[selected] = -1.0
    return np.ascontiguousarray(values[selected], dtype=np.float64)


__all__ = [
    "FixedObjectPointProfile",
    "HumanFeatureConfig",
    "HumanFeaturePostprocessor",
    "fixed_object_point_profile_fingerprint",
]
