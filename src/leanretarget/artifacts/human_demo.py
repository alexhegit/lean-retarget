"""Versioned storage for minimal canonical HumanDemo products."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from leanretarget.artifacts.object_collision import (
    load_collision_bindings,
    persist_collision_bindings,
)
from leanretarget.artifacts.store import (
    artifact_ref,
    ensure_artifact_store,
    find_artifact_store,
    fingerprint_destination,
    resolve_artifact_ref,
)
from leanretarget.contracts import (
    CanonicalSupportGeometry,
    HandSurface,
    HandTrajectory,
    HumanDemo,
    HumanDemoSource,
    ObjectAsset,
    ObjectCollisionResourceBinding,
    ObjectConvexDecomposition,
    ObjectJoint,
    ObjectMesh,
    ObjectMeshVariant,
    ObjectTrajectory,
    PreprocessingProvenance,
)
from leanretarget.contracts.object_physics import PartPhysics
from leanretarget.fields import as_text, file_sha256, json_sha256, mapping, read_json

# 12: also refers to the collision shapes of the objects.
ARTIFACT_SCHEMA_VERSION = "12"
_READABLE_ARTIFACT_SCHEMA_VERSIONS = {"11", ARTIFACT_SCHEMA_VERSION}
OBJECT_ASSET_SCHEMA_VERSION = "4"


@dataclass(frozen=True, slots=True)
class LoadedHumanDemoArtifact:
    """A canonical demo together with the independently stored assets it references."""

    demo: HumanDemo
    object_assets: Mapping[str, ObjectAsset]
    path: Path
    # By object instance; empty in version 11.
    collision_bindings: Mapping[str, ObjectCollisionResourceBinding] = field(default_factory=dict)
    object_collision_resources: Mapping[str, ObjectConvexDecomposition] = field(
        default_factory=dict
    )


@dataclass(frozen=True, slots=True)
class HumanDemoArtifactWriter:
    """Persist canonical trajectories and immutable object assets."""

    artifact_root: Path

    @property
    def data_root(self) -> Path:
        """Resolve the shared immutable artifact store root.

        Args:
            None.

        Returns:
            Absolute artifact store root.
        """
        return self.artifact_root.expanduser().resolve()

    def destination_parent(self, demo: HumanDemo) -> Path:
        """Resolve the semantic parent for canonical variants of one demo.

        Args:
            demo: Canonical demonstration whose identity owns the destination.

        Returns:
            Absolute parent containing fingerprinted canonical artifacts.
        """
        return (
            self.data_root
            / "canonical_human_demos"
            / _safe_component(demo.dataset_id, "HumanDemo dataset_id")
            / _sequence_key(demo.source)
        ).resolve()

    def write(
        self,
        demo: HumanDemo,
        object_assets: Mapping[str, ObjectAsset],
        collision_bindings: Mapping[str, ObjectCollisionResourceBinding] | None = None,
    ) -> Path:
        """Write one demo with the meshes and collision shapes of its objects."""
        required_asset_ids = {trajectory.asset_id for trajectory in demo.objects.values()}
        if set(object_assets) != required_asset_ids:
            raise ValueError(
                "object_assets keys must exactly match assets referenced by demo.objects"
            )
        for asset_id, asset in object_assets.items():
            if asset_id != asset.asset_id:
                raise ValueError("object_assets mapping key must equal ObjectAsset.asset_id")

        store_root = ensure_artifact_store(self.data_root)
        destination_parent = self.destination_parent(demo)
        destination_parent.mkdir(parents=True, exist_ok=True)

        asset_records: dict[str, dict[str, str]] = {}
        parent_records: list[dict[str, str]] = []
        for asset_id, asset in object_assets.items():
            asset_dir, fingerprint = _write_or_reuse_object_asset(
                store_root, demo.dataset_id, asset
            )
            asset_manifest = read_json(asset_dir / "asset.json")
            reference = artifact_ref(store_root, asset_dir, asset_manifest)
            asset_records[asset_id] = reference.to_manifest()
            parent_records.append(reference.to_manifest())

        collision_records, collision_parents = persist_collision_bindings(
            collision_bindings or {}, demo.dataset_id, demo.objects, object_assets, store_root
        )
        parent_records.extend(collision_parents)

        trajectory_arrays, hands_manifest, objects_manifest = _trajectory_payload(demo)
        stage_dir = Path(tempfile.mkdtemp(prefix=".canonical-", dir=destination_parent))
        try:
            trajectory_path = stage_dir / "trajectory.npz"
            np.savez_compressed(trajectory_path, **trajectory_arrays)  # type: ignore[arg-type]
            files: dict[str, dict[str, str]] = {
                "trajectory.npz": {"sha256": file_sha256(trajectory_path)}
            }
            surfaces_manifest: dict[str, object] | None = None
            if demo.hand_surfaces:
                surface_arrays, surfaces_manifest = _surface_payload(demo)
                surface_path = stage_dir / "hand_surfaces.npz"
                np.savez_compressed(surface_path, **surface_arrays)  # type: ignore[arg-type]
                files["hand_surfaces.npz"] = {"sha256": file_sha256(surface_path)}

            for instance_id, record in objects_manifest.items():
                asset_id = str(record["asset_id"])
                record["asset"] = asset_records[asset_id]

            manifest_core: dict[str, object] = {
                "artifact_type": "leanretarget.human_demo",
                "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
                "human_demo_schema_version": demo.schema_version,
                "dataset_id": demo.dataset_id,
                "demo_id": demo.demo_id,
                "frame": demo.frame,
                "keypoint_schema": demo.keypoint_schema,
                "source": _source_manifest(demo.source),
                "provenance": _provenance_manifest(demo.provenance),
                "parents": sorted(parent_records, key=lambda value: value["path"]),
                "hands": hands_manifest,
                "objects": objects_manifest,
                "object_collision_resources": collision_records,
                "hand_object_assignments": dict(demo.hand_object_assignments),
                "support_geometries": (
                    None
                    if demo.support_geometries is None
                    else [item.to_mapping() for item in demo.support_geometries]
                ),
                "trajectory_arrays": {
                    name: _array_descriptor(value) for name, value in trajectory_arrays.items()
                },
                "files": files,
            }
            if surfaces_manifest is not None:
                manifest_core["hand_surfaces"] = surfaces_manifest
            manifest = {
                **manifest_core,
                "artifact_fingerprint": json_sha256(manifest_core),
            }
            _write_json(stage_dir / "manifest.json", manifest)
            sequence_dir = fingerprint_destination(
                destination_parent, "", str(manifest["artifact_fingerprint"])
            )
            if sequence_dir.exists():
                load_human_demo_artifact(sequence_dir)
                shutil.rmtree(stage_dir)
                return sequence_dir.resolve()
            _commit_directory(stage_dir, sequence_dir, overwrite=False)
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
        return sequence_dir.resolve()


def load_human_demo_artifact(path: Path) -> LoadedHumanDemoArtifact:
    """Load the new minimal artifact format; legacy layouts are intentionally rejected."""
    manifest_path = path.expanduser().resolve()
    if manifest_path.is_dir():
        manifest_path = manifest_path / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("artifact_type") != "leanretarget.human_demo":
        raise ValueError(
            f"{manifest_path.parent} is not the result of leanretarget import "
            f"(artifact_type {manifest.get('artifact_type')!r}); import the task again"
        )
    version = str(manifest.get("artifact_schema_version", ""))
    if version not in _READABLE_ARTIFACT_SCHEMA_VERSIONS:
        raise ValueError(
            f"unsupported HumanDemo artifact schema {version!r}; expected "
            f"{ARTIFACT_SCHEMA_VERSION!r}; "
            "regenerate the artifact"
        )
    expected_fingerprint = str(manifest.get("artifact_fingerprint", ""))
    fingerprint_core = dict(manifest)
    fingerprint_core.pop("artifact_fingerprint", None)
    if json_sha256(fingerprint_core) != expected_fingerprint:
        raise ValueError(f"artifact fingerprint mismatch: {manifest_path}")

    sequence_dir = manifest_path.parent
    files = mapping(manifest.get("files"), "files")
    trajectory_path = sequence_dir / "trajectory.npz"
    _verify_file(trajectory_path, files, "trajectory.npz")
    descriptors = mapping(manifest.get("trajectory_arrays"), "trajectory_arrays")
    arrays = _load_arrays(trajectory_path, descriptors)

    hands_manifest = mapping(manifest.get("hands"), "hands")
    hands: dict[str, HandTrajectory] = {}
    for side, raw_record in hands_manifest.items():
        record = mapping(raw_record, f"hand '{side}'")
        hands[side] = HandTrajectory(
            wrist_pose=arrays[as_text(record.get("wrist_pose"), "wrist_pose array")],
            keypoints=arrays[as_text(record.get("keypoints"), "keypoints array")],
            validity=_optional_array(arrays, record.get("validity")),
            orientations=_optional_array(arrays, record.get("orientations")),
            orientation_schema=_optional_string(record.get("orientation_schema")),
        )

    object_assets: dict[str, ObjectAsset] = {}
    objects_manifest = mapping(manifest.get("objects"), "objects")
    objects: dict[str, ObjectTrajectory] = {}
    for instance_id, raw_record in objects_manifest.items():
        record = mapping(raw_record, f"object '{instance_id}'")
        asset_id = as_text(record.get("asset_id"), "object asset_id")
        asset_ref = mapping(record.get("asset"), "object asset reference")
        asset_path = _resolve_asset_path(sequence_dir, asset_ref)
        asset = _load_object_asset(asset_path)
        if asset.asset_id != asset_id:
            raise ValueError(f"object '{instance_id}' asset identity mismatch")
        if _asset_fingerprint(asset_path) != str(asset_ref.get("fingerprint", "")):
            raise ValueError(f"object '{instance_id}' asset fingerprint mismatch")
        joint_names = tuple(
            str(value) for value in _require_list(record.get("joint_names"), "joint_names")
        )
        if joint_names != asset.joint_names:
            raise ValueError(f"object '{instance_id}' joint order does not match its asset")
        objects[instance_id] = ObjectTrajectory(
            physical_properties={
                part: PartPhysics(**value)
                for part, value in record.get("physical_properties", {}).items()
            },
            asset_id=asset_id,
            root_pose=arrays[as_text(record.get("root_pose"), "root_pose array")],
            joint_names=joint_names,
            q=arrays[as_text(record.get("q"), "q array")],
            validity=_optional_array(arrays, record.get("validity")),
        )
        object_assets[asset_id] = asset

    hand_surfaces: dict[str, HandSurface] = {}
    if "hand_surfaces" in manifest:
        _verify_file(sequence_dir / "hand_surfaces.npz", files, "hand_surfaces.npz")
        surface_manifest = mapping(manifest.get("hand_surfaces"), "hand_surfaces")
        surface_descriptors = mapping(
            surface_manifest.get("arrays"), "hand surface arrays"
        )
        surface_arrays = _load_arrays(sequence_dir / "hand_surfaces.npz", surface_descriptors)
        side_records = mapping(surface_manifest.get("hands"), "hand surface hands")
        for side, raw_record in side_records.items():
            record = mapping(raw_record, f"hand surface '{side}'")
            hand_surfaces[side] = HandSurface(
                vertices=surface_arrays[
                    as_text(record.get("vertices"), "surface vertices array")
                ],
                faces=surface_arrays[as_text(record.get("faces"), "surface faces array")],
                validity=_optional_array(surface_arrays, record.get("validity")),
                surface_schema=(_optional_string(record.get("surface_schema"))),
                topology_fingerprint=(_optional_string(record.get("topology_fingerprint"))),
                frame=(_optional_string(record.get("frame"))),
                unit=(_optional_string(record.get("unit"))),
                source_fingerprint=(_optional_string(record.get("source_fingerprint"))),
                provenance=(
                    mapping(
                        record.get("provenance", {}),
                        f"hand surface '{side}' provenance",
                    )
                ),
            )

    source_data = mapping(manifest.get("source"), "source")
    provenance_data = mapping(manifest.get("provenance"), "provenance")
    dataset_id = str(manifest.get("dataset_id", ""))
    _, dataset_root = _canonical_roots(sequence_dir)
    if dataset_root.name != dataset_id:
        raise ValueError("HumanDemo dataset directory does not match manifest dataset_id")
    demo = HumanDemo(
        schema_version=str(manifest.get("human_demo_schema_version", "")),
        dataset_id=dataset_id,
        demo_id=str(manifest.get("demo_id", "")),
        timestamps=arrays["timestamps"],
        source=HumanDemoSource(
            dataset=str(source_data.get("dataset", "")),
            sequence_id=str(source_data.get("sequence_id", "")),
            subject_id=_optional_string(source_data.get("subject_id")),
        ),
        provenance=PreprocessingProvenance(
            preprocessor=str(provenance_data.get("preprocessor", "")),
            preprocessor_version=str(provenance_data.get("preprocessor_version", "")),
            configuration=mapping(provenance_data.get("configuration"), "configuration"),
            operations=tuple(
                str(value)
                for value in _require_list(provenance_data.get("operations"), "operations")
            ),
        ),
        hands=hands,
        objects=objects,
        hand_object_assignments=(
            {
                str(side): str(instance_id)
                for side, instance_id in mapping(
                    manifest.get("hand_object_assignments"),
                    "hand_object_assignments",
                ).items()
            }
        ),
        hand_surfaces=hand_surfaces,
        support_geometries=(
            None
            if manifest.get("support_geometries") is None
            else tuple(
                CanonicalSupportGeometry.from_mapping(record)
                for record in _require_list(manifest["support_geometries"], "support_geometries")
            )
        ),
        frame=str(manifest.get("frame", "")),
        keypoint_schema=str(manifest.get("keypoint_schema", "")),
    )
    bindings, resources = load_collision_bindings(
        find_artifact_store(sequence_dir),
        mapping(
            manifest.get("object_collision_resources", {}), "object_collision_resources"
        ),
        manifest.get("parents", []),
        object_assets,
        objects,
    ) if manifest.get("object_collision_resources") else ({}, {})
    return LoadedHumanDemoArtifact(demo, object_assets, sequence_dir, bindings, resources)


def _trajectory_payload(
    demo: HumanDemo,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, str]], dict[str, dict[str, object]]]:
    arrays: dict[str, np.ndarray] = {
        "timestamps": np.ascontiguousarray(demo.timestamps, dtype=np.float64)
    }
    hands: dict[str, dict[str, str]] = {}
    for side, hand_trajectory in demo.hands.items():
        prefix = f"hand_{_safe_component(side, 'hand side')}"
        wrist_key = f"{prefix}_wrist_pose"
        keypoints_key = f"{prefix}_keypoints"
        arrays[wrist_key] = np.ascontiguousarray(hand_trajectory.wrist_pose)
        arrays[keypoints_key] = np.ascontiguousarray(hand_trajectory.keypoints)
        hand_record = {"wrist_pose": wrist_key, "keypoints": keypoints_key}
        if hand_trajectory.orientations is not None:
            orientations_key = f"{prefix}_orientations"
            arrays[orientations_key] = np.ascontiguousarray(hand_trajectory.orientations)
            hand_record["orientations"] = orientations_key
            hand_record["orientation_schema"] = str(hand_trajectory.orientation_schema)
        validity = _nontrivial_validity(hand_trajectory.validity)
        if validity is not None:
            validity_key = f"{prefix}_validity"
            arrays[validity_key] = validity
            hand_record["validity"] = validity_key
        hands[side] = hand_record

    objects: dict[str, dict[str, object]] = {}
    for instance_id, object_trajectory in demo.objects.items():
        prefix = f"object_{_safe_component(instance_id, 'object instance_id')}"
        pose_key = f"{prefix}_root_pose"
        q_key = f"{prefix}_q"
        arrays[pose_key] = np.ascontiguousarray(object_trajectory.root_pose)
        arrays[q_key] = np.ascontiguousarray(object_trajectory.q)
        object_record: dict[str, object] = {
            "asset_id": object_trajectory.asset_id,
            "joint_names": list(object_trajectory.joint_names),
            "root_pose": pose_key,
            "q": q_key,
        }
        validity = _nontrivial_validity(object_trajectory.validity)
        if object_trajectory.physical_properties:
            object_record["physical_properties"] = {
                part: value.to_mapping()
                for part, value in object_trajectory.physical_properties.items()
            }
        if validity is not None:
            validity_key = f"{prefix}_validity"
            arrays[validity_key] = validity
            object_record["validity"] = validity_key
        objects[instance_id] = object_record
    return arrays, hands, objects


def _surface_payload(demo: HumanDemo) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    arrays: dict[str, np.ndarray] = {}
    hands: dict[str, dict[str, object]] = {}
    for side, surface in demo.hand_surfaces.items():
        prefix = f"hand_{_safe_component(side, 'hand side')}"
        vertices_key = f"{prefix}_vertices"
        faces_key = f"{prefix}_faces"
        arrays[vertices_key] = np.ascontiguousarray(surface.vertices)
        arrays[faces_key] = np.ascontiguousarray(surface.faces, dtype=np.int64)
        record: dict[str, object] = {
            "vertices": vertices_key,
            "faces": faces_key,
        }
        if surface.verified:
            record.update(
                {
                    "surface_schema": surface.surface_schema,
                    "topology_fingerprint": surface.topology_fingerprint,
                    "frame": surface.frame,
                    "unit": surface.unit,
                    "source_fingerprint": surface.source_fingerprint,
                    "provenance": dict(surface.provenance),
                }
            )
        validity = _nontrivial_validity(surface.validity)
        if validity is not None:
            validity_key = f"{prefix}_validity"
            arrays[validity_key] = validity
            record["validity"] = validity_key
        hands[side] = record
    return arrays, {
        "file": "hand_surfaces.npz",
        "hands": hands,
        "arrays": {name: _array_descriptor(value) for name, value in arrays.items()},
    }


def _write_or_reuse_object_asset(
    store_root: Path, dataset_id: str, asset: ObjectAsset
) -> tuple[Path, str]:
    asset_parent = (
        store_root
        / "object_assets"
        / _safe_component(dataset_id, "dataset_id")
        / _safe_component(asset.asset_id, "asset_id")
    )
    asset_parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".asset-", dir=asset_parent))
    try:
        mesh_records: dict[str, dict[str, str]] = {}
        mesh_dir = stage_dir / "meshes"
        mesh_dir.mkdir()
        for part_name, mesh in asset.parts.items():
            filename = f"{_safe_component(part_name, 'object part')}.obj"
            mesh_path = mesh_dir / filename
            _write_obj(mesh_path, mesh.vertices, mesh.faces)
            mesh_records[part_name] = {
                "path": f"meshes/{filename}",
                "sha256": file_sha256(mesh_path),
            }
        variant_records: dict[str, dict[str, dict[str, object]]] = {}
        for variant_name, variant_parts in asset.mesh_variants.items():
            variant_dir = mesh_dir / _safe_component(variant_name, "object mesh variant")
            variant_dir.mkdir()
            part_records: dict[str, dict[str, object]] = {}
            for part_name, variant in variant_parts.items():
                filename = f"{_safe_component(part_name, 'object part')}.obj"
                mesh_path = variant_dir / filename
                _write_obj(mesh_path, variant.mesh.vertices, variant.mesh.faces)
                variant_component = _safe_component(variant_name, "object mesh variant")
                part_records[part_name] = {
                    "path": f"meshes/{variant_component}/{filename}",
                    "sha256": file_sha256(mesh_path),
                    "frame": variant.frame,
                    "unit": variant.unit,
                    "scale": variant.scale,
                    "provenance": _json_value(variant.provenance),
                }
            variant_records[variant_name] = part_records
        core: dict[str, object] = {
            "artifact_type": "leanretarget.object_asset",
            "asset_schema_version": OBJECT_ASSET_SCHEMA_VERSION,
            "asset_id": asset.asset_id,
            "root_part": asset.root_part,
            "parts": mesh_records,
            "mesh_variants": variant_records,
            "joints": [
                {
                    "name": joint.name,
                    "parent": joint.parent,
                    "child": joint.child,
                    "type": joint.joint_type,
                    "axis": list(joint.axis),
                    "origin_pose": list(joint.origin_pose),
                    **(
                        {"child_pose": list(joint.child_pose)}
                        if tuple(joint.child_pose) != (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
                        else {}
                    ),
                    **({"limits": list(joint.limits)} if joint.limits is not None else {}),
                    **{
                        name: getattr(joint, name)
                        for name in ("damping", "friction", "effort", "velocity")
                        if getattr(joint, name) is not None
                    },
                }
                for joint in asset.joints
            ],
        }
        manifest = {**core, "asset_fingerprint": json_sha256(core)}
        _write_json(stage_dir / "asset.json", manifest)
        asset_dir = fingerprint_destination(asset_parent, "", str(manifest["asset_fingerprint"]))
        if asset_dir.exists():
            existing = read_json(asset_dir / "asset.json")
            if existing.get("asset_fingerprint") != manifest["asset_fingerprint"]:
                raise FileExistsError(
                    f"object asset already exists with different content: {asset_dir}"
                )
            _load_object_asset(asset_dir)
            shutil.rmtree(stage_dir)
            return asset_dir.resolve(), str(manifest["asset_fingerprint"])
        _commit_directory(stage_dir, asset_dir, overwrite=False)
        return asset_dir.resolve(), str(manifest["asset_fingerprint"])
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)


def _load_object_asset(path: Path) -> ObjectAsset:
    manifest = read_json(path / "asset.json")
    if manifest.get("artifact_type") != "leanretarget.object_asset":
        raise ValueError(f"unsupported object asset at {path}")
    if str(manifest.get("asset_schema_version", "")) != OBJECT_ASSET_SCHEMA_VERSION:
        raise ValueError(f"unsupported object asset schema at {path}")
    core = dict(manifest)
    expected = str(core.pop("asset_fingerprint", ""))
    if json_sha256(core) != expected:
        raise ValueError(f"object asset fingerprint mismatch: {path}")
    raw_parts = mapping(manifest.get("parts"), "object asset parts")
    parts: dict[str, ObjectMesh] = {}
    for part_name, raw_record in raw_parts.items():
        record = mapping(raw_record, f"object part '{part_name}'")
        relative = Path(as_text(record.get("path"), "object mesh path"))
        mesh_path = (path / relative).resolve()
        if not mesh_path.is_relative_to(path.resolve()):
            raise ValueError("object mesh path must remain inside its asset directory")
        if file_sha256(mesh_path) != str(record.get("sha256", "")):
            raise ValueError(f"object mesh checksum mismatch: {mesh_path}")
        vertices, faces = _read_obj(mesh_path)
        parts[part_name] = ObjectMesh(vertices=vertices, faces=faces)
    mesh_variants: dict[str, dict[str, ObjectMeshVariant]] = {}
    raw_variants = manifest.get("mesh_variants", {})
    if not isinstance(raw_variants, Mapping):
        raise TypeError("object asset mesh_variants must be a mapping")
    for variant_name, raw_variant_parts in raw_variants.items():
        variant_parts = mapping(raw_variant_parts, f"object mesh variant '{variant_name}'")
        loaded_parts: dict[str, ObjectMeshVariant] = {}
        for part_name, raw_record in variant_parts.items():
            record = mapping(
                raw_record, f"object mesh variant '{variant_name}/{part_name}'"
            )
            relative = Path(as_text(record.get("path"), "object mesh path"))
            mesh_path = (path / relative).resolve()
            if not mesh_path.is_relative_to(path.resolve()):
                raise ValueError("object mesh path must remain inside its asset directory")
            if file_sha256(mesh_path) != str(record.get("sha256", "")):
                raise ValueError(f"object mesh checksum mismatch: {mesh_path}")
            vertices, faces = _read_obj(mesh_path)
            loaded_parts[str(part_name)] = ObjectMeshVariant(
                mesh=ObjectMesh(vertices=vertices, faces=faces),
                frame=as_text(record.get("frame"), "object mesh variant frame"),
                unit=as_text(record.get("unit"), "object mesh variant unit"),
                scale=float(record.get("scale", 0.0)),
                provenance=mapping(
                    record.get("provenance", {}),
                    f"object mesh variant '{variant_name}/{part_name}' provenance",
                ),
            )
        mesh_variants[str(variant_name)] = loaded_parts
    joints = tuple(
        ObjectJoint(
            **{name: record.get(name) for name in ("damping", "friction", "effort", "velocity")},
            limits=(
                None
                if record.get("limits") in (None, [None, None])
                else tuple(float(value) for value in record["limits"])
            ),
            name=str(record.get("name", "")),
            parent=str(record.get("parent", "")),
            child=str(record.get("child", "")),
            joint_type=str(record.get("type", "")),
            axis=tuple(float(value) for value in _require_list(record.get("axis"), "joint axis")),  # type: ignore[arg-type]
            child_pose=tuple(record.get("child_pose", (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))),
            origin_pose=tuple(
                float(value)
                for value in _require_list(record.get("origin_pose"), "joint origin_pose")
            ),  # type: ignore[arg-type]
        )
        for raw_joint in _require_list(manifest.get("joints"), "object asset joints")
        for record in [mapping(raw_joint, "object asset joint")]
    )
    return ObjectAsset(
        asset_id=str(manifest.get("asset_id", "")),
        root_part=str(manifest.get("root_part", "")),
        parts=parts,
        joints=joints,
        mesh_variants=mesh_variants,
    )


def _asset_fingerprint(path: Path) -> str:
    return str(read_json(path / "asset.json").get("asset_fingerprint", ""))


def _resolve_asset_path(sequence_dir: Path, reference: Mapping[str, object]) -> Path:
    if reference.get("artifact_type") == "leanretarget.object_asset":
        store_root = find_artifact_store(sequence_dir)
        resolved = resolve_artifact_ref(store_root, reference)
        manifest = read_json(resolved / "asset.json")
        if manifest.get("asset_fingerprint") != reference.get("fingerprint"):
            raise ValueError("object asset reference fingerprint mismatch")
        return resolved
    relative = Path(as_text(reference.get("path"), "object asset path"))
    if relative.is_absolute():
        raise ValueError("object asset path must be relative")
    resolved = (sequence_dir / relative).resolve()
    canonical_root, _ = _canonical_roots(sequence_dir)
    assets_root = (canonical_root / "object_assets").resolve()
    if not resolved.is_relative_to(assets_root):
        raise ValueError(
            "object asset path must remain inside the HumanDemo canonical object_assets directory"
        )
    return resolved


def _canonical_roots(sequence_dir: Path) -> tuple[Path, Path]:
    """Validate and resolve one canonical sequence's ownership roots.

    Args:
        sequence_dir: Candidate ``canonical/traj/<sequence>`` artifact directory.

    Returns:
        Canonical root followed by its owning dataset root.

    Raises:
        ValueError: If the sequence is outside the canonical HumanDemo layout.
    """
    sequence_root = sequence_dir.parent
    dataset_root = sequence_root.parent
    type_root = dataset_root.parent
    if type_root.name == "canonical_human_demos":
        return type_root.resolve(), dataset_root.resolve()

    trajectory_root = sequence_dir.parent
    canonical_root = trajectory_root.parent
    dataset_root = canonical_root.parent
    if trajectory_root.name == "traj" and canonical_root.name == "canonical":
        return canonical_root.resolve(), dataset_root.resolve()
    raise ValueError(
        "HumanDemo artifact must use canonical_human_demos/<dataset>/<sequence>/<hash> "
        "or the legacy human_demos/<dataset>/canonical/traj/<sequence> layout"
    )


def _load_arrays(path: Path, descriptors: Mapping[str, object]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(descriptors):
            raise ValueError(f"array members do not match manifest descriptors: {path}")
        result: dict[str, np.ndarray] = {}
        for name, raw_descriptor in descriptors.items():
            descriptor = mapping(raw_descriptor, f"array '{name}' descriptor")
            array = np.asarray(archive[name])
            expected_shape = tuple(
                int(value) for value in _require_list(descriptor.get("shape"), "array shape")
            )
            dtype_matches = str(array.dtype) == str(descriptor.get("dtype", ""))
            if array.shape != expected_shape or not dtype_matches:
                raise ValueError(f"array '{name}' does not match its manifest descriptor")
            result[name] = array
        return result


def _optional_array(arrays: Mapping[str, np.ndarray], value: object) -> np.ndarray | None:
    if value is None:
        return None
    return arrays[as_text(value, "optional array name")]


def _nontrivial_validity(value: np.ndarray | None) -> np.ndarray | None:
    if value is None:
        return None
    array = np.ascontiguousarray(value, dtype=np.bool_)
    return None if bool(array.all()) else array


def _source_manifest(source: HumanDemoSource) -> dict[str, object]:
    return {
        "dataset": source.dataset,
        "sequence_id": source.sequence_id,
        "subject_id": source.subject_id,
    }


def _provenance_manifest(provenance: PreprocessingProvenance) -> dict[str, object]:
    return {
        "preprocessor": provenance.preprocessor,
        "preprocessor_version": provenance.preprocessor_version,
        "configuration": _json_value(provenance.configuration),
        "operations": list(provenance.operations),
    }


def _array_descriptor(array: np.ndarray) -> dict[str, object]:
    return {"shape": list(array.shape), "dtype": str(array.dtype)}


def _sequence_key(source: HumanDemoSource) -> str:
    sequence = _safe_component(source.sequence_id, "sequence_id")
    if source.subject_id is None:
        return sequence
    return f"{_safe_component(source.subject_id, 'subject_id')}-{sequence}"


def _safe_component(value: str, label: str) -> str:
    if not value or value in {".", ".."} or any(character in value for character in "/\\"):
        raise ValueError(f"{label} must be a safe non-empty path component")
    return value


def _commit_directory(stage: Path, destination: Path, overwrite: bool) -> None:
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"destination already exists: {destination}")
        backup = destination.with_name(f".{destination.name}.backup")
        if backup.exists():
            shutil.rmtree(backup)
        destination.rename(backup)
        try:
            stage.rename(destination)
        except Exception:
            backup.rename(destination)
            raise
        shutil.rmtree(backup)
    else:
        stage.rename(destination)


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines = ["# leanretarget object asset; vertex unit: m\n"]
    lines.extend(f"v {x:.17g} {y:.17g} {z:.17g}\n" for x, y, z in np.asarray(vertices))
    lines.extend(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n" for a, b, c in np.asarray(faces))
    path.write_text("".join(lines), encoding="utf-8")


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            values = line.split()
            vertices.append([float(values[1]), float(values[2]), float(values[3])])
        elif line.startswith("f "):
            values = line.split()
            faces.append([int(value.split("/", maxsplit=1)[0]) - 1 for value in values[1:4]])
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _verify_file(path: Path, files: Mapping[str, object], name: str) -> None:
    record = mapping(files.get(name), f"file '{name}'")
    if file_sha256(path) != str(record.get("sha256", "")):
        raise ValueError(f"file checksum mismatch: {path}")


def _json_value(value: object) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError("JSON metadata floats must be finite")
        return value
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _require_list(value: object, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    return value


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    return as_text(value, "optional string")
