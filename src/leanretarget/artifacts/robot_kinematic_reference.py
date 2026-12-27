"""Immutable artifacts for backend-independent robot kinematic references."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from leanretarget.artifacts.human_demo import HumanDemoArtifactWriter
from leanretarget.artifacts.postprocessed_human_demo import (
    LoadedPostprocessedHumanDemoArtifact,
    load_postprocessed_human_demo_artifact,
)
from leanretarget.artifacts.store import (
    artifact_ref,
    demo_sequence_key,
    ensure_artifact_store,
    find_artifact_store,
    fingerprint_destination,
    resolve_artifact_ref,
    safe_component,
)
from leanretarget.contracts import (
    ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION,
    KinematicComponentDiagnostics,
    KinematicRetargetingProvenance,
    ObjectTrajectory,
    RobotComponentTrajectory,
    RobotKinematicReference,
)
from leanretarget.fields import as_text, file_sha256, mapping, read_json
from leanretarget.runtime.temporal import (
    build_temporal_resample_plan,
    linear_resample,
    quaternion_slerp_resample,
)

# 11: diagnostics cover only the components the task uses; a parked hand has none.
ROBOT_REFERENCE_ARTIFACT_SCHEMA_VERSION = "11"
# Version 10 diagnostics cover every component, which version 11 still accepts.
_READABLE_ARTIFACT_SCHEMA_VERSIONS = {"10", ROBOT_REFERENCE_ARTIFACT_SCHEMA_VERSION}
# Every IK method that wrote references, including methods since removed or renamed.
IK_METHODS = frozenset({
    "interaction_ik",
    "pos_ik",
    "graph_ik",
    "graph_ik_gpu",
    "mesh_ik",
    "lean_ik",
    "regrind_ik",
    "regrind_ik_v2",
    "toporetarget_ik",
    "toporetarget_ik_v2",
    "flashchord_ik",
    "flashchord_ik_v2",
})


@dataclass(frozen=True, slots=True)
class LoadedRobotKinematicReferenceArtifact:
    """Loaded reference together with its verified postprocessed source."""

    reference: RobotKinematicReference
    path: Path
    source_path: Path
    source: LoadedPostprocessedHumanDemoArtifact


@dataclass(frozen=True, slots=True)
class RobotKinematicReferenceArtifactWriter:
    """Persist named robot trajectories while referencing source human data."""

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
        reference: RobotKinematicReference,
        source_artifact_path: Path,
    ) -> Path:
        """Resolve the method/robot/sequence directory for one reference.

        Args:
            reference: Robot reference providing method and robot identities.
            source_artifact_path: Postprocessed source directory or manifest.

        Returns:
            Absolute robot-reference artifact directory.
        """
        source_dir = source_artifact_path.expanduser().resolve()
        if source_dir.is_file():
            source_dir = source_dir.parent
        loaded = load_postprocessed_human_demo_artifact(source_dir)
        return (
            self.data_root
            / "kinematic_references"
            / safe_component(loaded.postprocessed.demo.dataset_id, "dataset_id")
            / demo_sequence_key(loaded.postprocessed.demo)
        ).resolve()

    def write(
        self,
        reference: RobotKinematicReference,
        source_artifact_path: Path,
        overwrite: bool = False,
    ) -> Path:
        """Atomically write one reference bound to a postprocessed artifact.

        Args:
            reference: Validated canonical robot reference.
            source_artifact_path: Postprocessed source artifact.
            overwrite: Whether to replace conflicting content.

        Returns:
            Absolute output artifact directory.
        """
        del overwrite  # Immutable variants coexist and exact content is reused.
        if reference.schema_version != ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION:
            raise ValueError("current robot-reference artifact requires current reference schema")
        store_root = ensure_artifact_store(self.data_root)
        source_dir, source_manifest, loaded_source = _verified_source(
            source_artifact_path, reference
        )
        rebuilt_objects = _reference_objects(
            loaded_source,
            np.asarray(reference.timestamps),
            reference.provenance,
        )
        if not _object_tracks_equal(
            reference.objects,
            rebuilt_objects,
            compare_validity=reference.provenance.retargeter in IK_METHODS,
        ):
            raise ValueError(
                "reference object tracks do not match the source-bound temporal profile"
            )
        output_parent = self.destination_path(reference, source_dir)
        output_parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".kinematic-", dir=output_parent))
        try:
            arrays, components, diagnostics = _array_payload(reference)
            trajectory_relative = Path("traj") / "reference.npz"
            trajectory_path = stage / trajectory_relative
            trajectory_path.parent.mkdir(parents=True)
            np.savez_compressed(trajectory_path, **arrays)  # type: ignore[arg-type]
            source_reference = artifact_ref(store_root, source_dir, source_manifest)
            files = {trajectory_relative.as_posix(): {"sha256": file_sha256(trajectory_path)}}
            manifest_core: dict[str, object] = {
                "artifact_type": "leanretarget.robot_kinematic_reference",
                "artifact_schema_version": ROBOT_REFERENCE_ARTIFACT_SCHEMA_VERSION,
                "reference_schema_version": reference.schema_version,
                "reference_id": reference.reference_id,
                "robot_id": reference.robot_id,
                "robot_asset_fingerprint": reference.robot_asset_fingerprint,
                "robot_representation_id": reference.robot_representation_id,
                "robot_representation_fingerprint": (reference.robot_representation_fingerprint),
                "frame": reference.frame,
                "source": {
                    **source_reference.to_manifest(),
                    "postprocessed_demo_id": reference.source_postprocessed_demo_id,
                    "artifact_fingerprint": reference.source_artifact_fingerprint,
                    "artifact_schema_version": source_manifest["artifact_schema_version"],
                },
                "parents": [source_reference.to_manifest()],
                "trajectory": trajectory_relative.as_posix(),
                "components": components,
                "diagnostics": diagnostics,
                "provenance": {
                    "retargeter": reference.provenance.retargeter,
                    "retargeter_version": reference.provenance.retargeter_version,
                    "configuration": reference.provenance.configuration,
                    "operations": list(reference.provenance.operations),
                },
                "files": files,
            }
            manifest = dict(manifest_core)
            manifest["artifact_fingerprint"] = _json_sha256(manifest_core)
            (stage / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n",
                encoding="utf-8",
            )
            output_dir = fingerprint_destination(
                output_parent,
                (
                    f"{safe_component(reference.provenance.retargeter, 'retargeter')}--"
                    f"{safe_component(reference.robot_id, 'robot_id')}--"
                ),
                str(manifest["artifact_fingerprint"]),
            )
            if output_dir.exists():
                load_robot_kinematic_reference_artifact(output_dir)
                shutil.rmtree(stage)
                return output_dir.resolve()
            _replace_directory(stage, output_dir, overwrite=False)
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return output_dir


def load_robot_kinematic_reference_artifact(
    path: Path,
) -> LoadedRobotKinematicReferenceArtifact:
    """Load and verify one robot reference and its immutable source.

    Args:
        path: Reference artifact directory or manifest.

    Returns:
        Verified reference with source paths.
    """
    artifact_dir = path.expanduser().resolve()
    if artifact_dir.is_file():
        artifact_dir = artifact_dir.parent
    manifest = read_json(artifact_dir / "manifest.json")
    if manifest.get("artifact_type") != "leanretarget.robot_kinematic_reference":
        raise ValueError(f"unsupported robot reference artifact at {artifact_dir}")
    artifact_schema_version = str(manifest.get("artifact_schema_version", ""))
    if artifact_schema_version not in _READABLE_ARTIFACT_SCHEMA_VERSIONS:
        raise ValueError("unsupported robot reference artifact schema")
    if manifest.get("scene_validation") is not None:
        raise ValueError("robot references with scene validation are no longer supported")
    fingerprint = str(manifest.get("artifact_fingerprint", ""))
    manifest_core = dict(manifest)
    manifest_core.pop("artifact_fingerprint", None)
    if fingerprint != _json_sha256(manifest_core):
        raise ValueError("robot reference artifact fingerprint mismatch")
    files = mapping(manifest.get("files"), "files")
    trajectory_relative = _relative_path(manifest.get("trajectory"), "trajectory")
    trajectory_path = (artifact_dir / trajectory_relative).resolve()
    if artifact_dir not in trajectory_path.parents:
        raise ValueError("robot reference trajectory escapes its artifact directory")
    file_record = mapping(files.get(trajectory_relative.as_posix()), "trajectory file")
    if file_sha256(trajectory_path) != str(file_record.get("sha256", "")):
        raise ValueError("robot reference trajectory fingerprint mismatch")
    source_record = mapping(manifest.get("source"), "source")
    data_root = _find_data_root(artifact_dir)
    source_path = resolve_artifact_ref(data_root, source_record)
    loaded_source = load_postprocessed_human_demo_artifact(source_path)
    source_manifest = read_json(source_path / "manifest.json")
    if source_manifest.get("artifact_fingerprint") != source_record.get("artifact_fingerprint"):
        raise ValueError("robot reference source fingerprint mismatch")
    if loaded_source.postprocessed.postprocessed_demo_id != source_record.get(
        "postprocessed_demo_id"
    ):
        raise ValueError("robot reference source identity mismatch")
    with np.load(trajectory_path, allow_pickle=False) as payload:
        arrays = {name: payload[name] for name in payload.files}
    timestamps = _array(arrays, "timestamps")
    component_records = mapping(manifest.get("components"), "components")
    diagnostic_records = mapping(manifest.get("diagnostics"), "diagnostics")
    components: dict[str, RobotComponentTrajectory] = {}
    diagnostics: dict[str, KinematicComponentDiagnostics] = {}
    for component_name, raw_record in component_records.items():
        record = mapping(raw_record, f"component {component_name}")
        components[component_name] = RobotComponentTrajectory(
            joint_names=tuple(_string_list(record.get("joint_names"), "joint_names")),
            joint_units=tuple(_string_list(record.get("joint_units"), "joint_units")),
            q=_array(arrays, as_text(record.get("q"), "component q")),
            dq=_optional_array(arrays, record.get("dq")),
            root_pose=_optional_array(arrays, record.get("root_pose")),
            root_twist=_optional_array(arrays, record.get("root_twist")),
            validity=_optional_array(arrays, record.get("validity")),
        )
        if component_name not in diagnostic_records:
            continue
        diagnostic_record = mapping(
            diagnostic_records[component_name], f"diagnostics {component_name}"
        )
        diagnostics[component_name] = KinematicComponentDiagnostics(
            landmark_names=tuple(
                _string_list(diagnostic_record.get("landmark_names"), "landmark_names")
            ),
            wrist_position_error_m=_array(
                arrays, as_text(diagnostic_record.get("wrist_position_error_m"), "wrist error")
            ),
            wrist_orientation_error_rad=_array(
                arrays,
                as_text(
                    diagnostic_record.get("wrist_orientation_error_rad"),
                    "wrist orientation error",
                ),
            ),
            landmark_position_error_m=_array(
                arrays,
                as_text(diagnostic_record.get("landmark_position_error_m"), "landmark error"),
            ),
            joint_limit_margin=_array(
                arrays, as_text(diagnostic_record.get("joint_limit_margin"), "joint margin")
            ),
            solver_success=_array(
                arrays, as_text(diagnostic_record.get("solver_success"), "solver success")
            ),
        )
    provenance_record = mapping(manifest.get("provenance"), "provenance")
    provenance = KinematicRetargetingProvenance(
        retargeter=as_text(provenance_record.get("retargeter"), "retargeter"),
        retargeter_version=as_text(
            provenance_record.get("retargeter_version"), "retargeter_version"
        ),
        configuration=mapping(provenance_record.get("configuration"), "configuration"),
        operations=tuple(_string_list(provenance_record.get("operations"), "operations")),
    )
    reference = RobotKinematicReference(
        schema_version=as_text(manifest.get("reference_schema_version"), "reference schema"),
        reference_id=as_text(manifest.get("reference_id"), "reference_id"),
        source_postprocessed_demo_id=as_text(
            source_record.get("postprocessed_demo_id"), "postprocessed_demo_id"
        ),
        source_artifact_fingerprint=as_text(
            source_record.get("artifact_fingerprint"), "source fingerprint"
        ),
        timestamps=timestamps,
        robot_id=as_text(manifest.get("robot_id"), "robot_id"),
        robot_asset_fingerprint=as_text(
            manifest.get("robot_asset_fingerprint"), "robot asset fingerprint"
        ),
        robot_representation_id=(
            as_text(
                manifest.get("robot_representation_id"),
                "robot representation identity",
            )
        ),
        robot_representation_fingerprint=(
            as_text(
                manifest.get("robot_representation_fingerprint"),
                "robot representation fingerprint",
            )
        ),
        components=components,
        objects=_reference_objects(loaded_source, timestamps, provenance),
        diagnostics=diagnostics,
        provenance=provenance,
        frame=as_text(manifest.get("frame"), "frame"),
    )
    result = LoadedRobotKinematicReferenceArtifact(
        reference=reference,
        path=artifact_dir,
        source_path=source_path,
        source=loaded_source,
    )
    return result


def _array_payload(
    reference: RobotKinematicReference,
) -> tuple[dict[str, np.ndarray], dict[str, object], dict[str, object]]:
    """Build one NPZ payload and its semantic manifest mappings.

    Args:
        reference: Canonical robot reference.

    Returns:
        Arrays, component records, and diagnostic records.
    """
    arrays: dict[str, np.ndarray] = {"timestamps": np.asarray(reference.timestamps)}
    component_records: dict[str, object] = {}
    diagnostic_records: dict[str, object] = {}
    # Artifact array keys must not depend on the insertion order of an in-memory
    # mapping. JSON manifests are loaded in sorted-key order, so sorting here keeps
    # write -> load -> rewrite fingerprints stable as well.
    for index, (name, component) in enumerate(sorted(reference.components.items())):
        prefix = f"component_{index:03d}"
        arrays[f"{prefix}_q"] = np.asarray(component.q)
        record: dict[str, object] = {
            "joint_names": list(component.joint_names),
            "joint_units": list(component.joint_units),
            "q": f"{prefix}_q",
        }
        for field_name in ("dq", "root_pose", "root_twist", "validity"):
            value = getattr(component, field_name)
            if value is not None:
                key = f"{prefix}_{field_name}"
                arrays[key] = np.asarray(value)
                record[field_name] = key
        component_records[name] = record
        if name not in reference.diagnostics:
            continue
        diagnostic = reference.diagnostics[name]
        diagnostic_record: dict[str, object] = {"landmark_names": list(diagnostic.landmark_names)}
        for field_name in (
            "wrist_position_error_m",
            "wrist_orientation_error_rad",
            "landmark_position_error_m",
            "joint_limit_margin",
            "solver_success",
        ):
            key = f"{prefix}_diagnostic_{field_name}"
            arrays[key] = np.asarray(getattr(diagnostic, field_name))
            diagnostic_record[field_name] = key
        diagnostic_records[name] = diagnostic_record
    return arrays, component_records, diagnostic_records


def _verified_source(
    path: Path, reference: RobotKinematicReference
) -> tuple[Path, Mapping[str, object], LoadedPostprocessedHumanDemoArtifact]:
    """Verify the source path and fingerprint named by one reference.

    Args:
        path: Postprocessed source directory or manifest.
        reference: Reference carrying expected source identity.

    Returns:
        Resolved source directory and manifest.
    """
    source_dir = path.expanduser().resolve()
    if source_dir.is_file():
        source_dir = source_dir.parent
    loaded = load_postprocessed_human_demo_artifact(source_dir)
    manifest = read_json(source_dir / "manifest.json")
    if loaded.postprocessed.postprocessed_demo_id != reference.source_postprocessed_demo_id:
        raise ValueError("reference source postprocessed_demo_id mismatch")
    if manifest.get("artifact_fingerprint") != reference.source_artifact_fingerprint:
        raise ValueError("reference source artifact fingerprint mismatch")
    return source_dir, manifest, loaded


def _reference_objects(
    source: LoadedPostprocessedHumanDemoArtifact,
    target_timestamps: np.ndarray,
    provenance: KinematicRetargetingProvenance,
) -> dict[str, ObjectTrajectory]:
    """Rebuild source-bound object tracks on an explicitly declared target clock."""
    demo = source.postprocessed.demo
    full_source_timestamps = np.asarray(demo.timestamps, dtype=np.float64)
    source_window = _input_window(provenance, full_source_timestamps)
    if source_window is None:
        source_timestamps = full_source_timestamps
        source_objects = dict(demo.objects)
    else:
        start, end = source_window
        source_timestamps = np.ascontiguousarray(full_source_timestamps[start:end])
        source_objects = {
            instance_id: replace(
                trajectory,
                root_pose=np.ascontiguousarray(np.asarray(trajectory.root_pose)[start:end]),
                q=np.ascontiguousarray(np.asarray(trajectory.q)[start:end]),
                validity=(
                    None
                    if trajectory.validity is None
                    else np.ascontiguousarray(
                        np.asarray(trajectory.validity, dtype=np.bool_)[start:end]
                    )
                ),
            )
            for instance_id, trajectory in demo.objects.items()
        }
    target = np.asarray(target_timestamps, dtype=np.float64)
    if source_timestamps.shape == target.shape and np.array_equal(source_timestamps, target):
        return source_objects
    if provenance.retargeter not in IK_METHODS:
        raise ValueError(
            "reference clock differs from source outside TRACKING temporal reconstruction"
        )

    temporal = provenance.configuration.get("temporal")
    if not isinstance(temporal, Mapping):
        raise ValueError("reference clock differs from source without temporal provenance")
    target_fps = temporal.get("target_fps")
    if isinstance(target_fps, bool) or not isinstance(target_fps, int | float):
        raise TypeError("reference temporal target_fps must be numeric")
    expected_resampling = "linear_euclidean_shortest_path_quaternion_slerp"
    expected_profile = {
        "source_frame_count": int(source_timestamps.size),
        "target_frame_count": int(target.size),
        "timestamp_grid": "uniform_target_fps_with_exact_source_endpoint",
        "resampling": expected_resampling,
        "solver_input_clock": "target_fps",
    }
    if any(temporal.get(name) != value for name, value in expected_profile.items()):
        raise ValueError("reference temporal provenance does not match artifact clocks")
    plan = build_temporal_resample_plan(source_timestamps, float(target_fps))
    if plan.target_timestamps.shape != target.shape or not np.allclose(
        plan.target_timestamps, target, rtol=0.0, atol=1.0e-12
    ):
        raise ValueError("reference timestamps do not match temporal provenance")

    objects: dict[str, ObjectTrajectory] = {}
    for instance_id, trajectory in source_objects.items():
        root_pose = np.asarray(trajectory.root_pose, dtype=np.float64)
        validity = None
        if trajectory.validity is not None:
            source_validity = np.asarray(trajectory.validity, dtype=np.bool_)
            validity = np.ascontiguousarray(
                source_validity[plan.lower_indices] & source_validity[plan.upper_indices]
            )
        objects[instance_id] = replace(
            trajectory,
            root_pose=np.ascontiguousarray(
                np.concatenate(
                    [
                        linear_resample(root_pose[:, :3], plan),
                        quaternion_slerp_resample(root_pose[:, 3:], plan),
                    ],
                    axis=1,
                )
            ),
            q=linear_resample(np.asarray(trajectory.q), plan),
            validity=validity,
        )
    return objects


def _input_window(
    provenance: KinematicRetargetingProvenance,
    full_source_timestamps: np.ndarray,
) -> tuple[int, int] | None:
    """Resolve and validate optional source-frame window provenance."""
    raw = provenance.configuration.get("input_window")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("reference input_window provenance must be a mapping")

    start = raw.get("start")
    end = raw.get("end")
    source_frame_count = raw.get("source_frame_count")
    selected_frame_count = raw.get("selected_frame_count")
    for value, label in (
        (start, "input_window.start"),
        (end, "input_window.end"),
        (source_frame_count, "input_window.source_frame_count"),
        (selected_frame_count, "input_window.selected_frame_count"),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{label} must be an integer")
    full_count = int(full_source_timestamps.size)
    if source_frame_count != full_count:
        raise ValueError("input_window source frame count does not match the source artifact")
    if start < 0 or start >= full_count or end <= start or end > full_count:
        raise ValueError("input_window bounds do not match the source artifact")
    if selected_frame_count != end - start:
        raise ValueError("input_window selected frame count is inconsistent")
    expected_timestamps = np.asarray(
        [
            full_source_timestamps[0],
            full_source_timestamps[-1],
            full_source_timestamps[start],
            full_source_timestamps[end - 1],
        ],
        dtype=np.float64,
    )
    actual_timestamps = np.asarray(
        [
            raw.get("source_start_timestamp_s"),
            raw.get("source_end_timestamp_s"),
            raw.get("selected_start_timestamp_s"),
            raw.get("selected_end_timestamp_s"),
        ],
        dtype=np.float64,
    )
    if actual_timestamps.shape != (4,) or not np.all(np.isfinite(actual_timestamps)):
        raise ValueError("input_window timestamp provenance is invalid")
    if not np.allclose(actual_timestamps, expected_timestamps, rtol=0.0, atol=1.0e-12):
        raise ValueError("input_window timestamp provenance does not match the source artifact")
    if raw.get("index_semantics") != "source_frame_half_open":
        raise ValueError("input_window index semantics are unsupported")
    return int(start), int(end)


def _object_tracks_equal(
    observed: Mapping[str, ObjectTrajectory],
    expected: Mapping[str, ObjectTrajectory],
    *,
    compare_validity: bool = False,
) -> bool:
    """Return whether named object tracks match exactly enough for reconstruction."""
    if set(observed) != set(expected):
        return False
    return all(
        observed[name].asset_id == expected[name].asset_id
        and observed[name].joint_names == expected[name].joint_names
        and np.allclose(observed[name].root_pose, expected[name].root_pose, rtol=0.0, atol=1.0e-12)
        and np.allclose(observed[name].q, expected[name].q, rtol=0.0, atol=1.0e-12)
        and (
            not compare_validity
            or _validity_equal(observed[name].validity, expected[name].validity)
        )
        for name in observed
    )


def _validity_equal(first: np.ndarray | None, second: np.ndarray | None) -> bool:
    """Compare optional validity tracks without weakening ``None`` semantics."""
    if first is None or second is None:
        return first is second
    return bool(np.array_equal(first, second))


def _replace_directory(stage: Path, destination: Path, overwrite: bool) -> None:
    """Install one staged directory without partially visible contents.

    Args:
        stage: Complete temporary artifact directory.
        destination: Final artifact directory.
        overwrite: Whether an existing destination may be replaced.

    Returns:
        None.
    """
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"artifact already exists: {destination}")
        backup = destination.with_name(f".{destination.name}.backup")
        if backup.exists():
            shutil.rmtree(backup)
        destination.replace(backup)
        try:
            stage.replace(destination)
        except Exception:
            backup.replace(destination)
            raise
        shutil.rmtree(backup)
    else:
        stage.replace(destination)


def _find_data_root(path: Path) -> Path:
    """Find the ancestor that owns robot_references and human_demos.

    Args:
        path: Reference artifact path.

    Returns:
        Resolved benchmark data root.
    """
    try:
        return find_artifact_store(path)
    except ValueError:
        pass
    for parent in (path, *path.parents):
        if parent.name == "robot_references":
            return parent.parent.resolve()
    raise ValueError("robot reference artifact is outside robot_references")


def _string_list(value: object, label: str) -> list[str]:
    """Require one list of non-empty strings.

    Args:
        value: Candidate list.
        label: Validation label.

    Returns:
        Validated string list.
    """
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    return [as_text(item, label) for item in value]


def _relative_path(value: object, label: str) -> Path:
    """Require one safe relative path.

    Args:
        value: Candidate path string.
        label: Validation label.

    Returns:
        Relative path.
    """
    path = Path(as_text(value, label))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must be a scoped relative path")
    return path


def _array(arrays: Mapping[str, np.ndarray], key: str) -> np.ndarray:
    """Read one required array by manifest key.

    Args:
        arrays: Loaded NPZ arrays.
        key: Required array key.

    Returns:
        Loaded NumPy array.
    """
    try:
        return np.asarray(arrays[key])
    except KeyError as error:
        raise ValueError(f"robot reference lacks array {key!r}") from error


def _optional_array(arrays: Mapping[str, np.ndarray], key: object) -> np.ndarray | None:
    """Read one optional array reference.

    Args:
        arrays: Loaded NPZ arrays.
        key: Optional manifest array key.

    Returns:
        Loaded array or None.
    """
    return None if key is None else _array(arrays, as_text(key, "array key"))


def _json_sha256(value: object) -> str:
    """Hash one canonical JSON value.

    Args:
        value: JSON-compatible value.

    Returns:
        SHA-256 hexadecimal digest.
    """
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=_json_default
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _json_default(value: object) -> object:
    """Convert common immutable config values into JSON representations.

    Args:
        value: Unsupported JSON value.

    Returns:
        JSON-compatible representation.
    """
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")
