"""Persistent collision meshes and native capsule parameters."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leanretarget.artifacts.store import (
    artifact_ref,
    ensure_artifact_store,
    find_artifact_store,
    resolve_artifact_ref,
    safe_component,
)
from leanretarget.contracts import (
    OBJECT_COLLISION_RESOURCE_ARTIFACT_SCHEMA_VERSION,
    OBJECT_COLLISION_RESOURCE_ARTIFACT_TYPE,
    OBJECT_CONVEX_DECOMPOSITION_SCHEMA_VERSION,
    CapsuleCollisionPiece,
    ConvexCollisionPiece,
    ObjectAsset,
    ObjectCollisionResourceBinding,
    ObjectConvexDecomposition,
    ObjectMesh,
    mesh_fingerprint,
    object_asset_fingerprint,
)
from leanretarget.contracts.object_collision import collision_piece_sort_key
from leanretarget.fields import as_text, file_sha256, mapping, read_json, sha256_digest


@dataclass(frozen=True, slots=True)
class LoadedObjectCollisionResourceArtifact:
    """Loaded and verified resource together with its store path."""

    resource: ObjectConvexDecomposition
    path: Path
    dataset_id: str


@dataclass(frozen=True, slots=True)
class ObjectCollisionResourceArtifactWriter:
    """Write immutable object collision resources beside canonical object assets."""

    artifact_root: Path

    @property
    def data_root(self) -> Path:
        return self.artifact_root.expanduser().resolve()

    def destination_path(self, dataset_id: str, resource: ObjectConvexDecomposition) -> Path:
        return self.derivation_path(
            dataset_id, resource.object_asset_id, resource.derivation_fingerprint
        )

    def derivation_path(
        self, dataset_id: str, object_asset_id: str, derivation_fingerprint: str
    ) -> Path:
        return (
            self.data_root
            / "object_collision_resources"
            / safe_component(dataset_id, "dataset_id")
            / safe_component(object_asset_id, "object_asset_id")
            / sha256_digest(derivation_fingerprint, "derivation_fingerprint")
        ).resolve()

    def write(
        self,
        resource: ObjectConvexDecomposition,
        dataset_id: str,
        overwrite: bool = False,
    ) -> Path:
        del overwrite
        ensure_artifact_store(self.data_root)
        destination = self.destination_path(dataset_id, resource)
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".object-collision-", dir=destination.parent))
        try:
            files: dict[str, dict[str, str]] = {}
            piece_records: list[dict[str, object]] = []
            for piece in resource.pieces:
                if isinstance(piece, CapsuleCollisionPiece):
                    piece_records.append(piece.to_mapping())
                    continue
                relative = (
                    Path("meshes")
                    / safe_component(piece.object_part, "object_part")
                    / f"{safe_component(piece.name, 'collision piece')}.obj"
                )
                path = stage / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_obj(path, piece.mesh)
                relative_text = relative.as_posix()
                files[relative_text] = {"sha256": file_sha256(path)}
                piece_records.append(
                    {
                        "name": piece.name,
                        "object_part": piece.object_part,
                        "path": relative_text,
                        **mesh_fingerprint(piece.mesh),
                    }
                )
            core: dict[str, object] = {
                "artifact_type": OBJECT_COLLISION_RESOURCE_ARTIFACT_TYPE,
                "artifact_schema_version": OBJECT_COLLISION_RESOURCE_ARTIFACT_SCHEMA_VERSION,
                "resource_schema_version": OBJECT_CONVEX_DECOMPOSITION_SCHEMA_VERSION,
                "dataset_id": dataset_id,
                **resource.provenance_mapping(),
                "pieces": piece_records,
                "derivation_fingerprint": resource.derivation_fingerprint,
                "resource_fingerprint": resource.resource_fingerprint,
                "files": files,
            }
            # The manifest is the identity source and is intentionally not self-checksummed.
            manifest = {**core, "artifact_fingerprint": resource.resource_fingerprint}
            _write_json(stage / "resource.json", manifest)
            if destination.exists():
                loaded = load_object_collision_resource_artifact(destination)
                if loaded.resource.resource_fingerprint != resource.resource_fingerprint:
                    raise ValueError(
                        "object collision derivation path already contains different resource"
                    )
                shutil.rmtree(stage)
                return destination
            stage.rename(destination)
            return destination
        finally:
            if stage.exists():
                shutil.rmtree(stage)


def load_object_collision_resource_artifact(
    path: Path,
    *,
    expected_object_asset_fingerprint: str | None = None,
    expected_resource_fingerprint: str | None = None,
) -> LoadedObjectCollisionResourceArtifact:
    """Load one resource and validate all lineage, ordering, and mesh checksums."""
    resource_path = path.expanduser().resolve()
    if resource_path.is_file():
        if resource_path.name != "resource.json":
            raise ValueError("object collision resource path must be a directory or resource.json")
        manifest_path = resource_path
        resource_path = resource_path.parent
    else:
        manifest_path = resource_path / "resource.json"
    manifest = read_json(manifest_path)
    if manifest.get("artifact_type") != OBJECT_COLLISION_RESOURCE_ARTIFACT_TYPE:
        raise ValueError("unsupported object collision resource artifact_type")
    if (
        str(manifest.get("artifact_schema_version", ""))
        != OBJECT_COLLISION_RESOURCE_ARTIFACT_SCHEMA_VERSION
    ):
        raise ValueError("unsupported object collision resource artifact schema")
    if (
        str(manifest.get("resource_schema_version", ""))
        != OBJECT_CONVEX_DECOMPOSITION_SCHEMA_VERSION
    ):
        raise ValueError("unsupported object collision resource contract schema")
    artifact_fingerprint = sha256_digest(
        manifest.get("artifact_fingerprint"), "artifact_fingerprint"
    )
    resource_fingerprint = sha256_digest(
        manifest.get("resource_fingerprint"), "resource_fingerprint"
    )
    if artifact_fingerprint != resource_fingerprint:
        raise ValueError("object collision artifact/resource fingerprint mismatch")
    if (
        expected_resource_fingerprint is not None
        and resource_fingerprint != expected_resource_fingerprint
    ):
        raise ValueError("object collision resource fingerprint does not match binding")
    files = mapping(manifest.get("files"), "object collision files")
    raw_pieces = manifest.get("pieces")
    if not isinstance(raw_pieces, list) or not raw_pieces:
        raise ValueError("object collision resource pieces must be a non-empty list")
    pieces: list[ConvexCollisionPiece | CapsuleCollisionPiece] = []
    piece_paths: set[str] = set()
    for raw in raw_pieces:
        record = mapping(raw, "object collision piece")
        name = safe_component(str(record.get("name", "")), "collision piece")
        object_part = safe_component(
            str(record.get("object_part", "")), "object_part"
        )
        if record.get("type") == "capsule":
            pieces.append(
                CapsuleCollisionPiece(
                    name=name,
                    object_part=object_part,
                    radius_m=record["radius_m"],
                    half_length_m=record["half_length_m"],
                    pos_m=record["pos_m"],
                    quat_wxyz=record["quat_wxyz"],
                )
            )
            continue
        if "type" in record:
            raise ValueError(f"unsupported collision piece type: {record['type']}")
        relative = _safe_relative(record.get("path"), "object collision piece path")
        expected_relative = Path("meshes") / object_part / f"{name}.obj"
        if relative != expected_relative or relative.as_posix() in piece_paths:
            raise ValueError("object collision piece path does not match its identity")
        piece_paths.add(relative.as_posix())
        mesh_path = (resource_path / relative).resolve()
        if not mesh_path.is_relative_to(resource_path):
            raise ValueError("object collision mesh path escapes resource")
        _verify_file(mesh_path, files, relative.as_posix())
        mesh = _read_obj(mesh_path)
        if mesh_fingerprint(mesh) != {
            "vertices_sha256": str(record.get("vertices_sha256", "")),
            "faces_sha256": str(record.get("faces_sha256", "")),
        }:
            raise ValueError(f"object collision mesh fingerprint mismatch: {mesh_path}")
        pieces.append(
            ConvexCollisionPiece(
                name=name,
                object_part=object_part,
                mesh=mesh,
            )
        )
    if set(files) != piece_paths:
        raise ValueError("object collision files must exactly match declared pieces")
    if pieces != sorted(pieces, key=collision_piece_sort_key):
        raise ValueError("object collision manifest pieces are not deterministically ordered")
    resource = ObjectConvexDecomposition(
        object_asset_id=str(manifest.get("object_asset_id", "")),
        object_asset_fingerprint=sha256_digest(
            manifest.get("object_asset_fingerprint"), "object_asset_fingerprint"
        ),
        recipe_id=str(manifest.get("recipe_id", "")),
        source_mesh_variant=str(manifest.get("source_mesh_variant", "")),
        generator=str(manifest.get("generator", "")),
        generator_version=str(manifest.get("generator_version", "")),
        configuration=mapping(manifest.get("configuration"), "object collision configuration"),
        frame=str(manifest.get("frame", "")),
        unit=str(manifest.get("unit", "")),
        pieces=tuple(pieces),
        derivation_fingerprint=sha256_digest(
            manifest.get("derivation_fingerprint"), "derivation_fingerprint"
        ),
        resource_fingerprint=resource_fingerprint,
    )
    if (
        expected_object_asset_fingerprint is not None
        and resource.object_asset_fingerprint != expected_object_asset_fingerprint
    ):
        raise ValueError("object collision source asset fingerprint mismatch")
    dataset_id = as_text(manifest.get("dataset_id"), "object collision dataset_id")
    store_root = find_artifact_store(resource_path)
    expected_parts = (
        "object_collision_resources",
        safe_component(dataset_id, "dataset_id"),
        safe_component(resource.object_asset_id, "object_asset_id"),
        resource.derivation_fingerprint,
    )
    relative_parts = resource_path.relative_to(store_root).parts
    if relative_parts[-len(expected_parts) :] != expected_parts:
        raise ValueError("object collision resource path does not match its identity")
    return LoadedObjectCollisionResourceArtifact(resource, resource_path, dataset_id)


def resolve_object_collision_resource_ref(
    root: Path,
    reference: Mapping[str, object],
    *,
    expected_object_asset_fingerprint: str | None = None,
    expected_resource_fingerprint: str | None = None,
) -> LoadedObjectCollisionResourceArtifact:
    """Resolve and verify an ``ArtifactRef`` from a postprocessed binding."""
    resolved = resolve_artifact_ref(root, reference)
    return load_object_collision_resource_artifact(
        resolved,
        expected_object_asset_fingerprint=expected_object_asset_fingerprint,
        expected_resource_fingerprint=expected_resource_fingerprint,
    )


def object_collision_resource_ref(
    root: Path, path: Path
) -> dict[str, str]:
    load_object_collision_resource_artifact(path)
    manifest = read_json(path / "resource.json")
    return artifact_ref(root, path, manifest).to_manifest()


def persist_collision_bindings(
    bindings: Mapping[str, ObjectCollisionResourceBinding],
    dataset_id: str,
    object_instances: Mapping[str, object],
    object_assets: Mapping[str, ObjectAsset],
    store_root: Path,
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]]]:
    """Persist generated resources and return lightweight bindings plus parent refs."""
    normalized: dict[str, dict[str, object]] = {}
    parents: dict[str, dict[str, object]] = {}
    writer = ObjectCollisionResourceArtifactWriter(store_root)
    for object_instance_id, binding in sorted(bindings.items()):
        trajectory = object_instances.get(object_instance_id)
        asset_id = str(getattr(trajectory, "asset_id", ""))
        if not asset_id or asset_id not in object_assets:
            raise ValueError(
                "object collision binding references unknown object instance "
                f"{object_instance_id!r}"
            )
        if object_asset_fingerprint(object_assets[asset_id]) != binding.object_asset_fingerprint:
            raise ValueError("object collision binding does not match canonical object asset")
        resource = binding.resource
        if resource is not None:
            if resource.object_asset_id != asset_id:
                raise ValueError(
                    f"object collision resource asset mismatch for {object_instance_id!r}"
                )
            resource_path = writer.write(resource, dataset_id)
            reference = object_collision_resource_ref(store_root, resource_path)
        elif binding.resource_ref is not None:
            loaded = resolve_object_collision_resource_ref(
                store_root,
                binding.resource_ref,
                expected_object_asset_fingerprint=binding.object_asset_fingerprint,
                expected_resource_fingerprint=binding.resource_fingerprint,
            )
            reference = dict(binding.resource_ref)
            resource = loaded.resource
        else:
            raise ValueError("object collision binding has no resource payload")
        if resource.object_asset_fingerprint != binding.object_asset_fingerprint:
            raise ValueError("object collision binding source asset mismatch")
        _validate_collision_resource_asset(resource, object_assets[asset_id])
        normalized_binding = binding.with_ref(reference)
        normalized[object_instance_id] = normalized_binding.to_mapping()
        parents[str(reference["path"])] = dict(reference)
    return normalized, [parents[key] for key in sorted(parents)]


def load_collision_bindings(
    store_root: Path,
    records: Mapping[str, object],
    parents: object,
    object_assets: Mapping[str, ObjectAsset],
    object_instances: Mapping[str, object],
) -> tuple[dict[str, ObjectCollisionResourceBinding], dict[str, ObjectConvexDecomposition]]:
    """Load the resources that an artifact refers to; they must be among its parents."""
    bindings: dict[str, ObjectCollisionResourceBinding] = {}
    resources: dict[str, ObjectConvexDecomposition] = {}
    for object_instance_id, raw in records.items():
        record = mapping(raw, f"object collision binding '{object_instance_id}'")
        instance_id = str(record.get("object_instance_id", ""))
        if instance_id != str(object_instance_id):
            raise ValueError("object collision binding key does not match object_instance_id")
        trajectory = object_instances.get(instance_id)
        asset_id = str(getattr(trajectory, "asset_id", ""))
        if not asset_id or asset_id not in object_assets:
            raise ValueError(f"object collision binding references unknown object {instance_id!r}")
        asset_fingerprint = str(record.get("object_asset_fingerprint", ""))
        expected_asset_fingerprint = object_asset_fingerprint(object_assets[asset_id])
        if asset_fingerprint != expected_asset_fingerprint:
            raise ValueError("object collision binding source asset fingerprint mismatch")
        resource_fingerprint = str(record.get("resource_fingerprint", ""))
        resource_ref = mapping(record.get("resource"), "object collision resource ref")
        loaded = resolve_object_collision_resource_ref(
            store_root,
            resource_ref,
            expected_object_asset_fingerprint=asset_fingerprint,
            expected_resource_fingerprint=resource_fingerprint,
        )
        if loaded.resource.object_asset_id != asset_id:
            raise ValueError("object collision resource asset_id does not match object instance")
        _validate_collision_resource_asset(loaded.resource, object_assets[asset_id])
        binding = ObjectCollisionResourceBinding(
            object_instance_id=instance_id,
            object_asset_fingerprint=asset_fingerprint,
            resource_fingerprint=resource_fingerprint,
            resource_ref=resource_ref,
        )
        if not isinstance(parents, list) or binding.resource_ref not in parents:
            raise ValueError("object collision resource reference is absent from parents")
        bindings[instance_id] = binding
        resources[instance_id] = loaded.resource
    return bindings, resources


def _validate_collision_resource_asset(
    resource: ObjectConvexDecomposition, asset: ObjectAsset
) -> None:
    if (
        resource.object_asset_id != asset.asset_id
        or resource.object_asset_fingerprint != object_asset_fingerprint(asset)
    ):
        raise ValueError("object collision resource source asset mismatch")
    piece_parts = {piece.object_part for piece in resource.pieces}
    if not piece_parts.issubset(asset.parts):
        raise ValueError("object collision resource references an unknown object part")
    if asset.joints and piece_parts != set(asset.parts):
        raise ValueError("articulated object collision resource must cover every part")


def _write_obj(path: Path, mesh: ObjectMesh) -> None:
    lines = [f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in mesh.vertices]
    lines.extend(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n" for a, b, c in mesh.faces)
    path.write_text("".join(lines), encoding="utf-8")


def _read_obj(path: Path) -> ObjectMesh:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(value) - 1 for value in line.split()[1:4]])
    return ObjectMesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
    )


def _safe_relative(value: object, label: str) -> Path:
    path = Path(as_text(value, label))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"{label} must be scoped and relative")
    return path


def _verify_file(path: Path, files: Mapping[str, object], relative: str) -> None:
    record = mapping(files.get(relative), f"file {relative}")
    if not path.is_file() or file_sha256(path) != str(record.get("sha256", "")):
        raise ValueError(f"object collision checksum mismatch: {relative}")


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
