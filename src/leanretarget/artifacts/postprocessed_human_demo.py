"""Immutable human features with fixed object points and optional contact references."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from leanretarget.artifacts.store import demo_sequence_key, safe_component
from leanretarget.contracts.object_physics import (
    JointPhysics,
    physics_from_mapping,
    physics_to_mapping,
)
from leanretarget.fields import file_sha256, json_sha256, mapping, read_json

if TYPE_CHECKING:
    from leanretarget.postprocess_human_demo.processor import FixedObjectPointProfile

from leanretarget.artifacts.human_demo import HumanDemoArtifactWriter, load_human_demo_artifact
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
    POSTPROCESSED_HUMAN_DEMO_SCHEMA_VERSION,
    CanonicalSupportGeometry,
    ObjectAsset,
    ObjectConvexDecomposition,
    ObjectPointProfilePart,
    PostprocessedHumanDemo,
    PostprocessingProvenance,
)
from leanretarget.contracts.postprocessed_demo import select_demo_frames, select_demo_hands

# 17: without the interaction points and the capabilities below.
POSTPROCESSED_ARTIFACT_SCHEMA_VERSION = "17"
_READABLE_ARTIFACT_SCHEMA_VERSIONS = {"16", POSTPROCESSED_ARTIFACT_SCHEMA_VERSION}
# Capabilities of version 16 that nothing produced any more; an artifact must leave them empty.
_REMOVED_CAPABILITIES = (
    "interactions", "dense_contacts", "paired_contacts", "object_point_profiles",
    "collision_profiles", "articulated_collision_profiles", "canonical_scene",
    "initial_state_validation", "articulated_initial_state_validation",
)


@dataclass(frozen=True, slots=True)
class LoadedPostprocessedHumanDemoArtifact:
    """Loaded additive artifact together with its verified canonical source."""

    postprocessed: PostprocessedHumanDemo
    object_assets: Mapping[str, ObjectAsset]
    path: Path
    source_path: Path
    object_collision_resources: Mapping[str, ObjectConvexDecomposition] = field(
        default_factory=dict
    )


@dataclass(frozen=True, slots=True)
class PostprocessedHumanDemoArtifactWriter:
    """Persist hand selection and additive files while preserving the canonical source."""

    artifact_root: Path

    @property
    def data_root(self) -> Path:
        """Resolve the shared benchmark artifact root.

        Args:
            None.

        Returns:
            Absolute artifact data root.
        """
        return HumanDemoArtifactWriter(self.artifact_root).data_root

    def destination_path(
        self,
        postprocessed: PostprocessedHumanDemo,
        source_artifact_path: Path,
    ) -> Path:
        """Resolve the method/sequence directory for one additive artifact.

        Args:
            postprocessed: Additive result providing dataset and postprocessor identity.
            source_artifact_path: Canonical source artifact directory or manifest.

        Returns:
            Absolute postprocessed artifact directory.
        """
        source_dir = source_artifact_path.expanduser().resolve()
        if source_dir.is_file():
            source_dir = source_dir.parent
        return (
            self.data_root
            / "postprocessed_human_demos"
            / safe_component(postprocessed.demo.dataset_id, "dataset_id")
            / demo_sequence_key(postprocessed.demo)
        ).resolve()

    def write(
        self,
        postprocessed: PostprocessedHumanDemo,
        source_artifact_path: Path,
        overwrite: bool = False,
    ) -> Path:
        """Write one postprocessed overlay bound to an immutable canonical artifact.

        Args:
            postprocessed: Additive canonical-data enrichment.
            source_artifact_path: Canonical HumanDemo artifact directory or manifest.
            overwrite: Whether to replace conflicting content for the same method and sequence.

        Returns:
            Absolute postprocessed artifact directory.
        """
        del overwrite  # Immutable variants coexist and exact content is reused.
        if postprocessed.schema_version != POSTPROCESSED_HUMAN_DEMO_SCHEMA_VERSION:
            raise ValueError("postprocessed artifact requires current contract schema")
        store_root = ensure_artifact_store(self.data_root)
        source_dir, source_manifest, object_assets = _verified_source(
            store_root, source_artifact_path, postprocessed
        )
        _validate_fixed_object_point_profile_assets(postprocessed, object_assets)
        if postprocessed.contact_reference is not None:
            postprocessed.contact_reference.validate_source(postprocessed.demo, object_assets)
        elif postprocessed.provenance.configuration.get("contacts") is not None:
            raise ValueError("Contact extraction requires human contact data")
        collision_bindings, collision_parents = persist_collision_bindings(
            postprocessed.object_collision_resources,
            postprocessed.demo.dataset_id,
            postprocessed.demo.objects,
            object_assets,
            store_root,
        )
        config_fingerprint = json_sha256(postprocessed.provenance.configuration)
        output_parent = self.destination_path(postprocessed, source_dir)
        output_parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".postprocessed-", dir=output_parent))
        try:
            fixed_object_point_arrays, fixed_object_point_manifest = (
                _fixed_object_point_profile_payload(postprocessed.fixed_object_point_profiles)
            )
            files: dict[str, dict[str, str]] = {}
            from leanretarget.artifacts.contact_reference import contact_payload

            contact_record, contact_arrays = contact_payload(postprocessed.contact_reference)
            if contact_record:
                contact_record["path"] = _write_npz_capability(
                    stage,
                    files,
                    "arrays/contact_reference.npz",
                    contact_arrays,
                )
                contact_record["arrays"] = {
                    name: _array_descriptor(value) for name, value in contact_arrays.items()
                }
            point_file = _write_npz_capability(
                stage, files, "arrays/fixed_object_points.npz", fixed_object_point_arrays,
            )
            point_descriptors = {
                name: _array_descriptor(value) for name, value in fixed_object_point_arrays.items()
            }
            source_reference = artifact_ref(store_root, source_dir, source_manifest)
            manifest_core: dict[str, object] = {
                "artifact_type": "leanretarget.postprocessed_human_demo",
                "artifact_schema_version": POSTPROCESSED_ARTIFACT_SCHEMA_VERSION,
                "postprocessed_schema_version": postprocessed.schema_version,
                "postprocessed_demo_id": postprocessed.postprocessed_demo_id,
                "source": {
                    **source_reference.to_manifest(),
                    "demo_id": postprocessed.demo.demo_id,
                    "artifact_fingerprint": postprocessed.source_artifact_fingerprint,
                    "artifact_schema_version": source_manifest["artifact_schema_version"],
                },
                "parents": [source_reference.to_manifest(), *collision_parents],
                "postprocessing": {
                    "postprocessor": postprocessed.provenance.postprocessor,
                    "postprocessor_version": postprocessed.provenance.postprocessor_version,
                    "configuration": dict(postprocessed.provenance.configuration),
                    "configuration_fingerprint": config_fingerprint,
                    "operations": list(postprocessed.provenance.operations),
                },
                "fixed_object_point_profiles": fixed_object_point_manifest,
                "fixed_object_point_array_file": point_file,
                "fixed_object_point_arrays": point_descriptors,
                "object_collision_resources": collision_bindings,
                **({"table": postprocessed.table.to_mapping()} if postprocessed.table else {}),
                **(
                    {"object_physics": physics_to_mapping(postprocessed.object_physics)}
                    if postprocessed.object_physics
                    else {}
                ),
                **(
                    {"object_joint_physics": physics_to_mapping(postprocessed.object_joint_physics)}
                    if postprocessed.object_joint_physics
                    else {}
                ),
                "capabilities": {
                    "fixed_object_points": {
                        "format": "npz",
                        "path": point_file,
                        "profiles": fixed_object_point_manifest,
                        "arrays": point_descriptors,
                    } if fixed_object_point_manifest else None,
                    "object_collision_resources": (
                        {"bindings": dict(collision_bindings)} if collision_bindings else None
                    ),
                },
                "files": files,
            }
            if postprocessed.hand_sides is not None:
                manifest_core["hand_sides"] = list(postprocessed.hand_sides)
            if contact_record:
                manifest_core["contact_reference"] = contact_record
            if postprocessed.source_frame_window is not None:
                manifest_core["source_frame_window"] = list(postprocessed.source_frame_window)
            manifest = {
                **manifest_core,
                "artifact_fingerprint": json_sha256(manifest_core),
            }
            _write_json(stage / "manifest.json", manifest)
            output_dir = fingerprint_destination(
                output_parent,
                f"{safe_component(postprocessed.provenance.postprocessor, 'postprocessor')}--",
                str(manifest["artifact_fingerprint"]),
            )
            if output_dir.exists():
                load_postprocessed_human_demo_artifact(output_dir)
                shutil.rmtree(stage)
                return output_dir.resolve()
            _commit_directory(stage, output_dir, overwrite=False)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        return output_dir.resolve()


def _write_npz_capability(
    stage: Path,
    files: dict[str, dict[str, str]],
    relative_text: str,
    arrays: Mapping[str, np.ndarray],
) -> str | None:
    """Write one optional capability array archive and return its relative path."""
    if not arrays:
        return None
    relative = Path(relative_text)
    destination = stage / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)  # type: ignore[arg-type]
    files[relative.as_posix()] = {"sha256": file_sha256(destination)}
    return relative.as_posix()


def load_postprocessed_human_demo_artifact(
    path: Path,
) -> LoadedPostprocessedHumanDemoArtifact:
    """Verify the canonical source and restore the declared hand subset and overlays.

    Args:
        path: Postprocessed artifact directory or manifest path.

    Returns:
        Postprocessed contract, canonical object assets, and resolved paths.
    """
    manifest_path = path.expanduser().resolve()
    if manifest_path.is_dir():
        manifest_path = manifest_path / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("artifact_type") != "leanretarget.postprocessed_human_demo":
        raise ValueError(
            f"{manifest_path.parent} is not the result of leanretarget postprocess "
            f"(artifact_type {manifest.get('artifact_type')!r})"
        )
    artifact_schema_version = str(manifest.get("artifact_schema_version", ""))
    if artifact_schema_version not in _READABLE_ARTIFACT_SCHEMA_VERSIONS:
        raise ValueError(
            "unsupported postprocessed HumanDemo artifact schema "
            f"{artifact_schema_version!r}; regenerate it"
        )
    fingerprint = str(manifest.get("artifact_fingerprint", ""))
    core = dict(manifest)
    core.pop("artifact_fingerprint", None)
    if json_sha256(core) != fingerprint:
        raise ValueError(f"postprocessed artifact fingerprint mismatch: {manifest_path}")

    if used := [name for name in _REMOVED_CAPABILITIES if manifest.get(name)]:
        raise ValueError(f"postprocessed artifact uses removed capabilities: {', '.join(used)}")

    artifact_dir = manifest_path.parent
    data_root = _find_data_root(artifact_dir)
    source_record = mapping(manifest.get("source"), "source")
    source_path = resolve_artifact_ref(data_root, source_record)
    loaded_source = load_human_demo_artifact(source_path)
    expected_source_fingerprint = str(source_record.get("artifact_fingerprint", ""))
    actual_source_manifest = read_json(source_path / "manifest.json")
    if actual_source_manifest.get("artifact_fingerprint") != expected_source_fingerprint:
        raise ValueError(
            "canonical source artifact fingerprint changed; regenerate postprocessed data"
        )
    if loaded_source.demo.demo_id != str(source_record.get("demo_id", "")):
        raise ValueError("canonical source demo identity does not match postprocessed manifest")

    files = mapping(manifest.get("files"), "files")
    capabilities = mapping(manifest.get("capabilities"), "capabilities")
    point_capability = capabilities.get("fixed_object_points")
    mirrored_points = mapping(
        manifest.get("fixed_object_point_profiles", {}),
        "fixed_object_point_profiles",
    )
    if point_capability is None:
        if mirrored_points:
            raise ValueError("Fixed object-point profile fingerprint mismatch")
        fixed_object_point_profiles = {}
    else:
        point_record = mapping(point_capability, "fixed_object_points capability")
        if point_record.get("profiles") != mirrored_points:
            raise ValueError("Fixed object-point profile fingerprint mismatch")
        fixed_object_point_profiles = _load_fixed_object_point_profiles(
            artifact_dir,
            mapping(point_record.get("profiles"), "Fixed-point profiles"),
            point_record.get("path"),
            mapping(point_record.get("arrays"), "Fixed-point arrays"),
            files,
        )
    collision_records = mapping(
        manifest.get("object_collision_resources", {}), "object_collision_resources"
    )
    mirror = capabilities.get("object_collision_resources")
    if (mirror or {}).get("bindings", {}) != collision_records:
        raise ValueError("object collision resource capability mirror mismatch")
    collision_bindings, loaded_collision_resources = load_collision_bindings(
        data_root,
        collision_records,
        manifest.get("parents", []),
        loaded_source.object_assets,
        loaded_source.demo.objects,
    )
    postprocessing = mapping(manifest.get("postprocessing"), "postprocessing")
    configuration = mapping(
        postprocessing.get("configuration"), "postprocessing configuration"
    )
    if json_sha256(configuration) != str(postprocessing.get("configuration_fingerprint", "")):
        raise ValueError("postprocessing configuration fingerprint mismatch")
    demo = loaded_source.demo
    source_frame_window = None
    if "source_frame_window" in manifest:
        source_frame_window = cast(
            tuple[int, int],
            tuple(_require_list(manifest.get("source_frame_window"), "source_frame_window")),
        )
        demo = select_demo_frames(demo, source_frame_window)
        if configuration.get("source_frame_window") != list(source_frame_window):
            raise ValueError("artifact source_frame_window differs from postprocess configuration")
    hand_sides = None
    if "hand_sides" in manifest:
        hand_sides = cast(
            tuple[str, ...], tuple(_require_list(manifest.get("hand_sides"), "hand_sides"))
        )
        demo = select_demo_hands(demo, hand_sides)
        options = mapping(configuration.get("options"), "postprocessing options")
        configured_demo = select_demo_hands(loaded_source.demo, options.get("hand_sides"))
        if set(configured_demo.hands) != set(hand_sides):
            raise ValueError("artifact hand_sides differs from postprocessing configuration")
    from leanretarget.artifacts.contact_reference import load_contacts

    contact_record = manifest.get("contact_reference")
    contact_arrays = {}
    if contact_record is not None:
        relative = str(contact_record["path"])
        contact_path = _resolve_inside(artifact_dir, relative)
        _verify_file(contact_path, files, relative)
        contact_arrays = _load_arrays(contact_path, contact_record["arrays"])
    postprocessed = PostprocessedHumanDemo(
        schema_version=str(manifest.get("postprocessed_schema_version", "")),
        postprocessed_demo_id=str(manifest.get("postprocessed_demo_id", "")),
        demo=demo,
        hand_sides=hand_sides,
        source_frame_window=source_frame_window,
        contact_reference=load_contacts(contact_record, contact_arrays),
        table=(
            None
            if manifest.get("table") is None
            else _load_canonical_support_geometry(manifest["table"])
        ),
        object_physics=physics_from_mapping(manifest.get("object_physics", {})),
        object_joint_physics={
            obj: {name: JointPhysics(**value) for name, value in joints.items()}
            for obj, joints in manifest.get("object_joint_physics", {}).items()
        },
        source_artifact_fingerprint=expected_source_fingerprint,
        provenance=PostprocessingProvenance(
            postprocessor=str(postprocessing.get("postprocessor", "")),
            postprocessor_version=str(postprocessing.get("postprocessor_version", "")),
            configuration=configuration,
            operations=tuple(
                str(value)
                for value in _require_list(
                    postprocessing.get("operations"), "postprocessing operations"
                )
            ),
        ),
        fixed_object_point_profiles=fixed_object_point_profiles,
        object_collision_resources=collision_bindings,
    )
    _validate_fixed_object_point_profile_assets(postprocessed, loaded_source.object_assets)
    if postprocessed.contact_reference is not None:
        contacts = postprocessed.contact_reference
        contacts.validate_source(postprocessed.demo, loaded_source.object_assets)
        start = source_frame_window[0] if source_frame_window is not None else 0
        if not np.array_equal(
            contacts.source_frame_indices,
            np.arange(start, start + len(demo.timestamps)),
        ):
            raise ValueError("Contact source frame indices differ from the canonical window")
    elif postprocessed.provenance.configuration.get("contacts") is not None:
        raise ValueError("Artifact is missing configured human contact data")
    return LoadedPostprocessedHumanDemoArtifact(
        postprocessed=postprocessed,
        object_assets=loaded_source.object_assets,
        path=artifact_dir,
        source_path=source_path,
        object_collision_resources=loaded_collision_resources,
    )


def _verified_source(
    data_root: Path,
    source_artifact_path: Path,
    postprocessed: PostprocessedHumanDemo,
) -> tuple[Path, Mapping[str, object], Mapping[str, ObjectAsset]]:
    """Verify source path scope, identity, and immutable fingerprint.

    Args:
        data_root: Shared artifact root.
        source_artifact_path: Candidate canonical artifact path.
        postprocessed: Contract claiming the source identity.

    Returns:
        Canonical artifact directory and parsed manifest.
    """
    source_dir = source_artifact_path.expanduser().resolve()
    if source_dir.is_file():
        source_dir = source_dir.parent
    expected_root = (data_root / "canonical_human_demos").resolve()
    if expected_root not in source_dir.parents:
        raise ValueError(
            "postprocessed source must remain inside artifact_root/canonical_human_demos"
        )
    loaded = load_human_demo_artifact(source_dir)
    if loaded.demo.demo_id != postprocessed.demo.demo_id:
        raise ValueError("postprocessed demo does not match the supplied canonical source")
    manifest = read_json(source_dir / "manifest.json")
    if manifest.get("artifact_fingerprint") != postprocessed.source_artifact_fingerprint:
        raise ValueError("postprocessed source fingerprint does not match canonical artifact")
    expected_demo = select_demo_frames(loaded.demo, postprocessed.source_frame_window)
    if postprocessed.source_frame_window is not None:
        if postprocessed.provenance.configuration.get("source_frame_window") != list(
            postprocessed.source_frame_window
        ):
            raise ValueError("postprocessed source_frame_window differs from configuration")
    expected_demo = select_demo_hands(expected_demo, postprocessed.hand_sides)
    if postprocessed.hand_sides is not None:
        options = mapping(
            postprocessed.provenance.configuration.get("options"), "postprocessing options"
        )
        configured_demo = select_demo_hands(loaded.demo, options.get("hand_sides"))
        if set(configured_demo.hands) != set(postprocessed.hand_sides):
            raise ValueError("postprocessed hand_sides differs from postprocessing configuration")
    if not _human_demos_equal(expected_demo, postprocessed.demo):
        raise ValueError("postprocessed demo content differs from the canonical source selection")
    return source_dir, manifest, loaded.object_assets


def _validate_fixed_object_point_profile_assets(
    postprocessed: PostprocessedHumanDemo,
    object_assets: Mapping[str, ObjectAsset],
) -> None:
    """Bind fixed object-point profiles to the exact canonical object part order."""
    for profile in postprocessed.fixed_object_point_profiles.values():
        try:
            trajectory = postprocessed.demo.objects[profile.object_instance_id]
            asset = object_assets[trajectory.asset_id]
        except KeyError as error:
            raise ValueError(
                "Fixed object-point profile references an absent canonical object asset"
            ) from error
        profile.validate_object_parts(asset.parts)


def _fixed_object_point_profile_payload(
    profiles: Mapping[str, object],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Serialize fixed object-point profiles into independent numeric arrays."""
    from leanretarget.postprocess_human_demo.processor import (
        FixedObjectPointProfile,
        fixed_object_point_profile_fingerprint,
    )

    arrays: dict[str, np.ndarray] = {}
    records: dict[str, object] = {}
    for profile_index, (object_id, raw_profile) in enumerate(sorted(profiles.items())):
        if not isinstance(raw_profile, FixedObjectPointProfile):
            raise TypeError("Fixed-point profile mapping values must use its public schema")
        part_records: dict[str, object] = {}
        for part_index, part_name in enumerate(raw_profile.tracking_parts):
            tracking = raw_profile.tracking_parts[part_name]
            tracking_name = f"tracking_{profile_index:03d}_{part_index:03d}_tracking"
            arrays[tracking_name] = np.ascontiguousarray(tracking.positions)
            part_records[part_name] = {
                "tracking": {
                    "object_part": tracking.object_part,
                    "point_names": list(tracking.point_names),
                    "positions": tracking_name,
                },
            }
        records[object_id] = {
            "object_instance_id": raw_profile.object_instance_id,
            "frame": raw_profile.frame,
            "unit": raw_profile.unit,
            "generator": raw_profile.generator,
            "resource_id": raw_profile.resource_id,
            "configuration": dict(raw_profile.configuration),
            "provenance": dict(raw_profile.provenance),
            "source_fingerprints": dict(raw_profile.source_fingerprints),
            "parts": part_records,
            "profile_fingerprint": fixed_object_point_profile_fingerprint(raw_profile),
        }
    return arrays, records


def _load_fixed_object_point_profiles(
    artifact_dir: Path,
    records: Mapping[str, object],
    array_file: object,
    descriptors: Mapping[str, object],
    files: Mapping[str, object],
) -> dict[str, "FixedObjectPointProfile"]:
    """Load and verify the fixed object-point capability.

    Older artifacts also hold interaction points: they are verified, then dropped.
    """
    from leanretarget.postprocess_human_demo.processor import (
        FixedObjectPointProfile,
        fixed_object_point_profile_fingerprint,
    )

    if not records:
        if descriptors or array_file is not None:
            raise ValueError("empty Fixed-point profiles cannot reference arrays")
        return {}
    relative = str(array_file or "").strip()
    path = _resolve_inside(artifact_dir, relative)
    _verify_file(path, files, relative)
    arrays = _load_arrays(path, descriptors)
    profiles: dict[str, FixedObjectPointProfile] = {}
    referenced: set[str] = set()
    for object_key, raw in records.items():
        record = mapping(raw, f"Fixed-point profile '{object_key}'")
        if str(record.get("object_instance_id", "")) != str(object_key):
            raise ValueError("Fixed-point profile mapping identity mismatch")
        raw_parts = mapping(record.get("parts"), "Fixed-point profile parts")
        interaction: dict[str, ObjectPointProfilePart | None] = {}
        tracking: dict[str, ObjectPointProfilePart] = {}
        for part_key, raw_part in raw_parts.items():
            part_record = mapping(raw_part, "Fixed-point profile part")
            values: dict[str, ObjectPointProfilePart] = {}
            for kind in ("interaction", "tracking"):
                if kind == "interaction" and part_record.get(kind) is None:
                    if kind in part_record:
                        interaction[str(part_key)] = None
                    continue
                item = mapping(part_record.get(kind), f"Fixed-point {kind} part")
                array_name = _array_name(item, "positions")
                referenced.add(array_name)
                if array_name not in arrays:
                    raise ValueError(f"Fixed-point profile references absent array {array_name!r}")
                values[kind] = ObjectPointProfilePart(
                    object_part=str(item.get("object_part", "")),
                    point_names=tuple(
                        str(value)
                        for value in _require_list(
                            item.get("point_names"), "Fixed-point point_names"
                        )
                    ),
                    positions=arrays[array_name],
                )
            if "interaction" in values:
                interaction[str(part_key)] = values["interaction"]
            tracking[str(part_key)] = values["tracking"]
        profile = FixedObjectPointProfile(
            object_instance_id=str(record.get("object_instance_id", "")),
            tracking_parts=tracking,
            frame=str(record.get("frame", "")),
            unit=str(record.get("unit", "")),
            generator=str(record.get("generator", "")),
            resource_id=str(record.get("resource_id", "")),
            configuration=mapping(
                record.get("configuration"), "Fixed-point configuration"
            ),
            provenance=mapping(record.get("provenance"), "Fixed-point provenance"),
            source_fingerprints={
                str(key): str(value)
                for key, value in mapping(
                    record.get("source_fingerprints"), "Fixed-point source_fingerprints"
                ).items()
            },
        )
        if fixed_object_point_profile_fingerprint(
            profile, saved_interaction_parts=interaction or None,
        ) != str(record.get("profile_fingerprint", "")):
            raise ValueError("Fixed-point profile fingerprint mismatch")
        profiles[str(object_key)] = profile
    if referenced != set(arrays):
        raise ValueError("Fixed object-point array membership does not match profile records")
    return profiles


def _load_canonical_support_geometry(value: object) -> CanonicalSupportGeometry:
    """Load one simulator-independent support element from scene metadata."""
    record = mapping(value, "canonical support geometry")
    return CanonicalSupportGeometry.from_mapping(record)


def _array_name(record: Mapping[str, object], key: str) -> str:
    """Read one required array reference from a manifest record.

    Args:
        record: Manifest record containing array references.
        key: Required reference field.

    Returns:
        Referenced array name.
    """
    value = str(record.get(key, "")).strip()
    if not value:
        raise ValueError(f"{key} array reference must be non-empty")
    return value


def _human_demos_equal(left: object, right: object) -> bool:
    """Compare canonical demo values without relying on NumPy dataclass equality.

    Args:
        left: Canonical demo loaded from the source artifact.
        right: Canonical demo embedded in the postprocessed contract.

    Returns:
        Whether every canonical semantic field and array is unchanged.
    """
    from leanretarget.contracts import HumanDemo

    if not isinstance(left, HumanDemo) or not isinstance(right, HumanDemo):
        return False
    scalar_fields_equal = (
        left.schema_version == right.schema_version
        and left.dataset_id == right.dataset_id
        and left.demo_id == right.demo_id
        and left.source == right.source
        and left.provenance == right.provenance
        and left.frame == right.frame
        and left.keypoint_schema == right.keypoint_schema
        and set(left.hands) == set(right.hands)
        and set(left.objects) == set(right.objects)
        and set(left.hand_surfaces) == set(right.hand_surfaces)
        and left.hand_object_assignments == right.hand_object_assignments
        and left.support_geometries == right.support_geometries
    )
    if not scalar_fields_equal or not np.array_equal(left.timestamps, right.timestamps):
        return False
    for side in left.hands:
        left_hand = left.hands[side]
        right_hand = right.hands[side]
        if not (
            np.array_equal(left_hand.wrist_pose, right_hand.wrist_pose)
            and np.array_equal(left_hand.keypoints, right_hand.keypoints)
            and _optional_arrays_equal(left_hand.validity, right_hand.validity)
            and _optional_arrays_equal(left_hand.orientations, right_hand.orientations)
            and left_hand.orientation_schema == right_hand.orientation_schema
        ):
            return False
    for instance_id in left.objects:
        left_object = left.objects[instance_id]
        right_object = right.objects[instance_id]
        if not (
            left_object.asset_id == right_object.asset_id
            and left_object.joint_names == right_object.joint_names
            and left_object.physical_properties == right_object.physical_properties
            and np.array_equal(left_object.root_pose, right_object.root_pose)
            and np.array_equal(left_object.q, right_object.q)
            and _optional_arrays_equal(left_object.validity, right_object.validity)
        ):
            return False
    for side in left.hand_surfaces:
        left_surface = left.hand_surfaces[side]
        right_surface = right.hand_surfaces[side]
        if not (
            np.array_equal(left_surface.vertices, right_surface.vertices)
            and np.array_equal(left_surface.faces, right_surface.faces)
            and _optional_arrays_equal(left_surface.validity, right_surface.validity)
            and left_surface.surface_schema == right_surface.surface_schema
            and left_surface.topology_fingerprint == right_surface.topology_fingerprint
            and left_surface.frame == right_surface.frame
            and left_surface.unit == right_surface.unit
            and left_surface.source_fingerprint == right_surface.source_fingerprint
            and left_surface.provenance == right_surface.provenance
        ):
            return False
    return True


def _optional_arrays_equal(left: np.ndarray | None, right: np.ndarray | None) -> bool:
    """Compare optional arrays while preserving the distinction from missing data.

    Args:
        left: First optional array.
        right: Second optional array.

    Returns:
        Whether both arrays are absent or numerically identical.
    """
    if left is None or right is None:
        return left is right
    return bool(np.array_equal(left, right))


def _find_data_root(artifact_dir: Path) -> Path:
    """Find the shared data root from a schema-v2 postprocessed artifact path.

    Args:
        artifact_dir: Resolved postprocessed artifact directory.

    Returns:
        Shared data root.
    """
    try:
        return find_artifact_store(artifact_dir)
    except ValueError:
        pass
    for parent in (artifact_dir, *artifact_dir.parents):
        if parent.name != "post_processed":
            continue
        dataset_root = parent.parent
        human_demo_root = dataset_root.parent
        if human_demo_root.name == "human_demos":
            return human_demo_root.parent
        break
    raise ValueError(
        "postprocessed artifact must be inside "
        "human_demos/<dataset>/post_processed/<method>/<sequence>"
    )


def _resolve_inside(root: Path, relative: str) -> Path:
    """Resolve one non-empty relative path without allowing directory escape.

    Args:
        root: Allowed root directory.
        relative: Relative path stored in a manifest.

    Returns:
        Resolved path inside the root.
    """
    if not relative.strip() or Path(relative).is_absolute():
        raise ValueError("artifact references must be non-empty relative paths")
    resolved = (root / relative).resolve()
    if root.resolve() not in resolved.parents:
        raise ValueError("artifact reference escapes its allowed root")
    return resolved


def _load_arrays(path: Path, descriptors: Mapping[str, object]) -> dict[str, np.ndarray]:
    """Load numeric arrays and verify manifest shape and dtype descriptors.

    Args:
        path: Numeric NPZ file.
        descriptors: Expected descriptors keyed by array name.

    Returns:
        Verified arrays.
    """
    result: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(descriptors):
            raise ValueError(f"array membership mismatch: {path}")
        for name, raw_descriptor in descriptors.items():
            descriptor = mapping(raw_descriptor, f"array '{name}' descriptor")
            value = archive[name]
            if list(value.shape) != descriptor.get("shape") or str(value.dtype) != descriptor.get(
                "dtype"
            ):
                raise ValueError(f"array descriptor mismatch for {name!r}")
            result[name] = value
    return result


def _array_descriptor(value: np.ndarray) -> dict[str, object]:
    """Describe one persisted numeric array.

    Args:
        value: Numeric or boolean array.

    Returns:
        JSON-compatible shape and dtype descriptor.
    """
    return {"shape": list(value.shape), "dtype": str(value.dtype)}


def _verify_file(path: Path, files: Mapping[str, object], relative: str) -> None:
    """Verify one artifact file against its SHA-256 record.

    Args:
        path: File to verify.
        files: Manifest checksum mapping.
        relative: Manifest file key.

    Returns:
        None.
    """
    record = mapping(files.get(relative), f"file '{relative}'")
    if not path.is_file() or file_sha256(path) != str(record.get("sha256", "")):
        raise ValueError(f"checksum mismatch: {path}")


def _commit_directory(stage: Path, destination: Path, overwrite: bool) -> None:
    """Atomically commit a staged artifact directory.

    Args:
        stage: Complete staged directory.
        destination: Final artifact directory.
        overwrite: Whether an existing destination may be replaced.

    Returns:
        None.
    """
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"artifact already exists: {destination}")
        backup = destination.with_name(f".{destination.name}.old")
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


def _write_json(path: Path, value: object) -> None:
    """Write deterministic human-readable JSON.

    Args:
        path: Destination JSON path.
        value: JSON-compatible value.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _require_list(value: object, label: str) -> list[object]:
    """Require a JSON list.

    Args:
        value: Candidate JSON value.
        label: Human-readable validation label.

    Returns:
        List value.
    """
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    return value
