"""Immutable artifacts for reference-specific physics retarget products."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from leanretarget.artifacts.human_demo import HumanDemoArtifactWriter
from leanretarget.artifacts.robot_kinematic_reference import (
    LoadedRobotKinematicReferenceArtifact,
    load_robot_kinematic_reference_artifact,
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
    CONTROLLER_SCHEMA_VERSION,
    Controller,
    ControllerCompatibility,
    FeedforwardController,
    PhysicsRetargetProduct,
    PhysicsRetargetProvenance,
    PhysicsTrajectory,
    PolicyController,
    PolicySpec,
    RigidObjectTrajectory,
    RobotComponentTrajectory,
)
from leanretarget.fields import file_sha256, integer, read_json, string_mapping, text

PHYSICS_RETARGET_ARTIFACT_SCHEMA_VERSION = "5"


@dataclass(frozen=True, slots=True)
class LoadedPhysicsRetargetArtifact:
    """Loaded physics product together with its verified robot reference."""

    product: PhysicsRetargetProduct
    path: Path
    source_path: Path
    source: LoadedRobotKinematicReferenceArtifact


@dataclass(frozen=True, slots=True)
class PhysicsRetargetArtifactWriter:
    """Persist one physics-grounded trajectory with immutable source lineage."""

    artifact_root: Path

    @property
    def data_root(self) -> Path:
        """Resolve the shared benchmark artifact root.

        Args:
            None.

        Returns:
            Absolute artifact store root.
        """
        return HumanDemoArtifactWriter(self.artifact_root).data_root

    def destination_path(
        self,
        product: PhysicsRetargetProduct,
        source_artifact_path: Path,
    ) -> Path:
        """Resolve the dataset/sequence parent directory for one product.

        Args:
            product: Physics product carrying the method identity.
            source_artifact_path: Robot reference artifact directory or manifest.

        Returns:
            Absolute semantic parent directory.
        """
        loaded = load_robot_kinematic_reference_artifact(source_artifact_path)
        demo = loaded.source.postprocessed.demo
        return (
            self.data_root
            / "physics_retarget"
            / safe_component(demo.dataset_id, "dataset_id")
            / demo_sequence_key(demo)
        ).resolve()

    def write(
        self,
        product: PhysicsRetargetProduct,
        source_artifact_path: Path,
        *,
        action_artifact_path: Path | None = None,
    ) -> Path:
        """Atomically persist one product and reuse exact existing content.

        Args:
            product: Validated physics retarget product.
            source_artifact_path: Verified robot reference artifact.

        Returns:
            Absolute immutable artifact directory.
        """
        store_root = ensure_artifact_store(self.data_root)
        source_dir, source_manifest = _verified_source(source_artifact_path, product)
        output_parent = self.destination_path(product, source_dir)
        output_parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".physics-retarget-", dir=output_parent))
        try:
            trajectory_record: dict[str, object] | None = None
            trajectory_relative: Path | None = None
            trajectory_path: Path | None = None
            if product.trajectory is not None:
                arrays, trajectory_record = _trajectory_payload(product.trajectory)
                trajectory_relative = Path("traj") / "trajectory.npz"
                trajectory_path = stage / trajectory_relative
                trajectory_path.parent.mkdir(parents=True)
                np.savez_compressed(trajectory_path, **arrays)  # type: ignore[arg-type]

            diagnostic_arrays: dict[str, np.ndarray] = {}
            diagnostic_record = _encode_diagnostics(
                product.diagnostics, diagnostic_arrays, "diagnostic"
            )
            diagnostics_relative = Path("diagnostics") / "diagnostics.npz"
            diagnostics_path = stage / diagnostics_relative
            diagnostics_path.parent.mkdir(parents=True)
            np.savez_compressed(
                diagnostics_path,
                **diagnostic_arrays,  # type: ignore[arg-type]
            )

            source_reference = artifact_ref(store_root, source_dir, source_manifest)
            files: dict[str, object] = {
                diagnostics_relative.as_posix(): {"sha256": file_sha256(diagnostics_path)},
            }
            if trajectory_relative is not None and trajectory_path is not None:
                files[trajectory_relative.as_posix()] = {"sha256": file_sha256(trajectory_path)}
            provenance = product.provenance
            controller = _normalized_controller(product, source_dir)
            controller_record, controller_files = _persist_controller(controller, stage)
            files.update(controller_files)
            manifest_core: dict[str, object] = {
                "artifact_type": "leanretarget.physics_retarget",
                "artifact_schema_version": PHYSICS_RETARGET_ARTIFACT_SCHEMA_VERSION,
                "product_schema_version": product.schema_version,
                "product_id": product.product_id,
                "source": {
                    **source_reference.to_manifest(),
                    "reference_id": product.source_reference_id,
                },
                "parents": [source_reference.to_manifest()],
                "trajectory": (
                    None if trajectory_relative is None else trajectory_relative.as_posix()
                ),
                "trajectory_schema": trajectory_record,
                "diagnostics": diagnostics_relative.as_posix(),
                "diagnostic_schema": diagnostic_record,
                "controller": controller_record,
                "provenance": {
                    "method": provenance.method,
                    "method_family": provenance.method_family,
                    "method_version": provenance.method_version,
                    "upstream_commit": provenance.upstream_commit,
                    "backend": provenance.backend,
                    "backend_version": provenance.backend_version,
                    "device": provenance.device,
                    "scene_fingerprint": provenance.scene_fingerprint,
                    "seed": provenance.seed,
                    "configuration": provenance.configuration,
                    "compatibility": provenance.compatibility,
                },
                "files": files,
            }
            if action_artifact_path is not None:
                from leanretarget.artifacts.action_retarget import load_action_retarget_artifact

                action = load_action_retarget_artifact(action_artifact_path)
                if (
                    action.product.source_artifact_fingerprint
                    != product.source_artifact_fingerprint
                ):
                    raise ValueError("physics / action source fingerprint mismatch")
                action_manifest = read_json(action.path / "manifest.json")
                action_ref = artifact_ref(store_root, action.path, action_manifest).to_manifest()
                manifest_core["action_initialization"] = action_ref
                manifest_core["parents"].append(action_ref)
            manifest = dict(manifest_core)
            manifest["artifact_fingerprint"] = _json_sha256(manifest_core)
            (stage / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True, default=_json_default) + "\n",
                encoding="utf-8",
            )
            robot_id = str(product.provenance.compatibility.get("robot_id", "robot"))
            destination = fingerprint_destination(
                output_parent,
                (
                    f"{safe_component(provenance.method, 'method')}--"
                    f"{safe_component(robot_id, 'robot_id')}--"
                ),
                str(manifest["artifact_fingerprint"]),
            )
            if destination.exists():
                load_physics_retarget_artifact(destination)
                shutil.rmtree(stage)
                return destination.resolve()
            stage.replace(destination)
            return destination.resolve()
        except Exception:
            if stage.exists():
                shutil.rmtree(stage)
            raise


def load_physics_retarget_artifact(path: Path) -> LoadedPhysicsRetargetArtifact:
    """Load a physics-retarget artifact and verify all immutable lineage.

    Args:
        path: Artifact directory or manifest path.

    Returns:
        Loaded product and verified robot reference.
    """
    artifact_dir = path.expanduser().resolve()
    if artifact_dir.is_file():
        artifact_dir = artifact_dir.parent
    manifest = read_json(artifact_dir / "manifest.json")
    if manifest.get("artifact_type") != "leanretarget.physics_retarget":
        raise ValueError(f"unsupported physics retarget artifact at {artifact_dir}")
    if str(manifest.get("artifact_schema_version", "")) != PHYSICS_RETARGET_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported physics retarget artifact schema")
    fingerprint = str(manifest.get("artifact_fingerprint", ""))
    manifest_core = dict(manifest)
    manifest_core.pop("artifact_fingerprint", None)
    if fingerprint != _json_sha256(manifest_core):
        raise ValueError("physics retarget artifact fingerprint mismatch")
    files = string_mapping(manifest.get("files"), "files")
    diagnostics_relative = _relative_path(manifest.get("diagnostics"), "diagnostics")
    diagnostics_path = _scoped_file(artifact_dir, diagnostics_relative)
    _verify_file(diagnostics_path, files, diagnostics_relative.as_posix())

    data_root = find_artifact_store(artifact_dir)
    source_record = string_mapping(manifest.get("source"), "source")
    source_path = resolve_artifact_ref(data_root, source_record)
    source = load_robot_kinematic_reference_artifact(source_path)
    source_manifest = read_json(source_path / "manifest.json")
    if source_manifest.get("artifact_fingerprint") != source_record.get("fingerprint"):
        raise ValueError("physics retarget source fingerprint mismatch")
    if source.reference.reference_id != source_record.get("reference_id"):
        raise ValueError("physics retarget source reference identity mismatch")

    if manifest.get("action_initialization") is not None:
        from leanretarget.artifacts.action_retarget import load_action_retarget_artifact

        action_ref = manifest["action_initialization"]
        if action_ref not in manifest.get("parents", []):
            raise ValueError("physics action initialization is missing from parents")
        action = load_action_retarget_artifact(resolve_artifact_ref(data_root, action_ref))
        if action.product.source_artifact_fingerprint != source_record.get("fingerprint"):
            raise ValueError("physics / action source fingerprint mismatch")

    trajectory: PhysicsTrajectory | None = None
    if manifest.get("trajectory") is not None:
        trajectory_relative = _relative_path(manifest.get("trajectory"), "trajectory")
        trajectory_path = _scoped_file(artifact_dir, trajectory_relative)
        _verify_file(trajectory_path, files, trajectory_relative.as_posix())
        with np.load(trajectory_path, allow_pickle=False) as archive:
            trajectory_arrays = {name: np.asarray(archive[name]) for name in archive.files}
        trajectory = _load_trajectory(
            trajectory_arrays,
            string_mapping(manifest.get("trajectory_schema"), "trajectory_schema"),
        )
    with np.load(diagnostics_path, allow_pickle=False) as archive:
        diagnostic_arrays = {name: np.asarray(archive[name]) for name in archive.files}
    diagnostics = _decode_diagnostics(manifest.get("diagnostic_schema"), diagnostic_arrays)
    if not isinstance(diagnostics, Mapping):
        raise ValueError("physics retarget diagnostic root must be a mapping")
    provenance_record = string_mapping(manifest.get("provenance"), "provenance")
    provenance = PhysicsRetargetProvenance(
        method=text(provenance_record.get("method"), "method"),
        method_family=text(provenance_record.get("method_family"), "method_family"),
        method_version=text(provenance_record.get("method_version"), "method_version"),
        upstream_commit=text(provenance_record.get("upstream_commit"), "upstream_commit"),
        backend=text(provenance_record.get("backend"), "backend"),
        backend_version=text(provenance_record.get("backend_version"), "backend_version"),
        device=text(provenance_record.get("device"), "device"),
        scene_fingerprint=text(provenance_record.get("scene_fingerprint"), "scene_fingerprint"),
        seed=integer(provenance_record.get("seed"), "seed"),
        configuration=string_mapping(provenance_record.get("configuration"), "configuration"),
        compatibility=string_mapping(provenance_record.get("compatibility"), "compatibility"),
    )
    controller = _load_controller(manifest.get("controller"), artifact_dir, files, source)
    product = PhysicsRetargetProduct(
        schema_version=text(manifest.get("product_schema_version"), "product_schema_version"),
        product_id=text(manifest.get("product_id"), "product_id"),
        source_reference_id=text(source_record.get("reference_id"), "reference_id"),
        source_artifact_fingerprint=text(source_record.get("fingerprint"), "source fingerprint"),
        trajectory=trajectory,
        provenance=provenance,
        diagnostics=diagnostics,
        controller=controller,
    )
    return LoadedPhysicsRetargetArtifact(
        product=product,
        path=artifact_dir,
        source_path=source_path,
        source=source,
    )


def _trajectory_payload(
    trajectory: PhysicsTrajectory,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Convert a named physical trajectory into numeric NPZ arrays.

    Args:
        trajectory: Validated physical trajectory.

    Returns:
        Numeric arrays and semantic manifest descriptors.
    """
    arrays: dict[str, np.ndarray] = {
        "state_timestamps": np.asarray(trajectory.state_timestamps),
        "control_timestamps": np.asarray(trajectory.control_timestamps),
        "action_ranges": np.asarray(trajectory.action_ranges),
        "controls": np.asarray(trajectory.controls),
    }
    component_records: dict[str, object] = {}
    for index, (name, component) in enumerate(trajectory.components.items()):
        prefix = f"component_{index:03d}"
        arrays[f"{prefix}_q"] = np.asarray(component.q)
        arrays[f"{prefix}_dq"] = np.asarray(component.dq)
        record: dict[str, object] = {
            "joint_names": list(component.joint_names),
            "joint_units": list(component.joint_units),
            "q": f"{prefix}_q",
            "dq": f"{prefix}_dq",
        }
        if component.validity is not None:
            arrays[f"{prefix}_validity"] = np.asarray(component.validity)
            record["validity"] = f"{prefix}_validity"
        component_records[name] = record
    object_records: dict[str, object] = {}
    for index, (instance_id, object_trajectory) in enumerate(trajectory.objects.items()):
        prefix = f"object_{index:03d}"
        arrays[f"{prefix}_root_pose"] = np.asarray(object_trajectory.root_pose)
        arrays[f"{prefix}_free_joint_velocity"] = np.asarray(object_trajectory.free_joint_velocity)
        record = {
            "root_pose": f"{prefix}_root_pose",
            "free_joint_velocity": f"{prefix}_free_joint_velocity",
            "joint_names": list(object_trajectory.joint_names),
            "joint_units": list(object_trajectory.joint_units),
        }
        if object_trajectory.q is not None:
            arrays[f"{prefix}_q"] = np.asarray(object_trajectory.q)
            record["q"] = f"{prefix}_q"
        if object_trajectory.dq is not None:
            arrays[f"{prefix}_dq"] = np.asarray(object_trajectory.dq)
            record["dq"] = f"{prefix}_dq"
        if object_trajectory.part_pose is not None:
            arrays[f"{prefix}_part_pose"] = np.asarray(object_trajectory.part_pose)
            record["part_names"] = list(object_trajectory.part_names)
            record["part_pose"] = f"{prefix}_part_pose"
        if object_trajectory.validity is not None:
            arrays[f"{prefix}_validity"] = np.asarray(object_trajectory.validity)
            record["validity"] = f"{prefix}_validity"
        object_records[instance_id] = record
    schema: dict[str, object] = {
        "state_timestamps": "state_timestamps",
        "control_timestamps": "control_timestamps",
        "action_names": list(trajectory.action_names),
        "action_units": list(trajectory.action_units),
        "action_ranges": "action_ranges",
        "controls": "controls",
        "components": component_records,
        "objects": object_records,
        "frame": trajectory.frame,
        "control_mode": trajectory.control_mode,
        "control_interpolation": trajectory.control_interpolation,
    }
    return arrays, schema


def _load_trajectory(
    arrays: Mapping[str, np.ndarray], schema: Mapping[str, object]
) -> PhysicsTrajectory:
    """Reconstruct a named physical trajectory from verified arrays.

    Args:
        arrays: Loaded numeric NPZ members.
        schema: Semantic array-name descriptors.

    Returns:
        Validated physical trajectory.
    """
    components: dict[str, RobotComponentTrajectory] = {}
    for name, raw_record in string_mapping(schema.get("components"), "components").items():
        record = string_mapping(raw_record, f"component {name}")
        components[name] = RobotComponentTrajectory(
            joint_names=tuple(_string_list(record.get("joint_names"), "joint_names")),
            joint_units=tuple(_string_list(record.get("joint_units"), "joint_units")),
            q=_array(arrays, record.get("q"), "component q"),
            dq=_array(arrays, record.get("dq"), "component dq"),
            validity=_optional_array(arrays, record.get("validity")),
        )
    objects: dict[str, RigidObjectTrajectory] = {}
    for instance_id, raw_record in string_mapping(schema.get("objects"), "objects").items():
        record = string_mapping(raw_record, f"object {instance_id}")
        objects[instance_id] = RigidObjectTrajectory(
            root_pose=_array(arrays, record.get("root_pose"), "object root_pose"),
            free_joint_velocity=_array(
                arrays,
                record.get("free_joint_velocity"),
                "object free_joint_velocity",
            ),
            joint_names=tuple(_string_list(record.get("joint_names", []), "object joint_names")),
            joint_units=tuple(_string_list(record.get("joint_units", []), "object joint_units")),
            q=_optional_array(arrays, record.get("q")),
            dq=_optional_array(arrays, record.get("dq")),
            part_names=tuple(_string_list(record.get("part_names", []), "object part names")),
            part_pose=_optional_array(arrays, record.get("part_pose")),
            validity=_optional_array(arrays, record.get("validity")),
        )
    return PhysicsTrajectory(
        state_timestamps=_array(arrays, schema.get("state_timestamps"), "state_timestamps"),
        control_timestamps=_array(arrays, schema.get("control_timestamps"), "control_timestamps"),
        action_names=tuple(_string_list(schema.get("action_names"), "action_names")),
        action_units=tuple(_string_list(schema.get("action_units"), "action_units")),
        action_ranges=_array(arrays, schema.get("action_ranges"), "action_ranges"),
        controls=_array(arrays, schema.get("controls"), "controls"),
        components=components,
        objects=objects,
        frame=text(schema.get("frame"), "frame"),
        control_mode=text(schema.get("control_mode"), "control_mode"),
        control_interpolation=text(schema.get("control_interpolation"), "control_interpolation"),
    )


def _normalized_controller(
    product: PhysicsRetargetProduct,
    source_path: Path,
) -> Controller:
    """Return an explicit controller for in-memory products.

    Args:
        product: Physics product with an explicit controller.
        source_path: Verified robot-reference artifact path.

    Returns:
        Explicit validated controller.
    """
    source = load_robot_kinematic_reference_artifact(source_path)
    controller = product.controller
    if controller is None:
        raise ValueError("physics product requires an explicit controller")
    _validate_controller_compatibility(controller.compatibility, source)
    return controller


def _persist_controller(
    controller: Controller,
    stage: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Persist controller-owned files and return manifest records.

    Args:
        controller: Explicit feedforward or policy controller.
        stage: Mutable artifact staging directory.

    Returns:
        Controller manifest record and file checksum records.
    """
    compatibility = controller.compatibility.to_mapping()
    record: dict[str, object] = {
        "schema_version": CONTROLLER_SCHEMA_VERSION,
        "type": controller.controller_type,
        "compatibility": compatibility,
        "compatibility_fingerprint": controller.compatibility.fingerprint,
    }
    files: dict[str, object] = {}
    if isinstance(controller, PolicyController):
        source = controller.checkpoint_path.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"policy checkpoint does not exist: {source}")
        digest = file_sha256(source)
        if digest != controller.checkpoint_sha256:
            raise ValueError("policy checkpoint SHA-256 does not match controller")
        relative = Path("controller") / "checkpoint.pth"
        destination = stage / relative
        destination.parent.mkdir(parents=True)
        shutil.copyfile(source, destination)
        record["checkpoint"] = relative.as_posix()
        record["checkpoint_sha256"] = digest
        record["policy"] = controller.policy.to_mapping()
        files[relative.as_posix()] = {"sha256": digest}
        record.update(
            {
                "policy_kind": controller.policy_kind,
                "trainer_configuration": dict(controller.trainer_configuration),
                "trainer_fingerprint": controller.trainer_fingerprint,
                "provider_invariant_fingerprint": (controller.provider_invariant_fingerprint),
                "provider_deployment_compatibility_fingerprint": (
                    controller.provider_deployment_compatibility_fingerprint
                ),
                "execution_metadata": dict(controller.execution_metadata),
                "environment_lock": dict(controller.environment_lock),
                "lineage": dict(controller.lineage),
            }
        )
    return record, files


def _load_controller(
    value: object,
    artifact_dir: Path,
    files: Mapping[str, object],
    source: LoadedRobotKinematicReferenceArtifact,
) -> Controller:
    """Load a current controller record.

    Args:
        value: Persisted controller record.
        artifact_dir: Verified physics artifact directory.
        files: Manifest file checksum records.
        source: Verified robot-reference source.

    Returns:
        Explicit feedforward or policy controller.
    """
    record = string_mapping(value, "controller")
    controller_schema = text(record.get("schema_version"), "controller schema_version")
    if controller_schema != CONTROLLER_SCHEMA_VERSION:
        raise ValueError("unsupported controller schema version")
    compatibility_mapping = string_mapping(record.get("compatibility"), "controller compatibility")
    compatibility = ControllerCompatibility.from_mapping(compatibility_mapping)
    expected_compatibility_fingerprint = compatibility.fingerprint
    if record.get("compatibility_fingerprint") != expected_compatibility_fingerprint:
        raise ValueError("controller compatibility fingerprint mismatch")
    _validate_controller_compatibility(compatibility, source)
    controller_type = text(record.get("type"), "controller type")
    if controller_type == "feedforward":
        return FeedforwardController(compatibility=compatibility)
    if controller_type != "policy":
        raise ValueError(f"unsupported controller type {controller_type!r}")
    relative = _relative_path(record.get("checkpoint"), "controller checkpoint")
    checkpoint = _scoped_file(artifact_dir, relative)
    _verify_file(checkpoint, files, relative.as_posix())
    checkpoint_sha256 = text(record.get("checkpoint_sha256"), "controller checkpoint SHA-256")
    if file_sha256(checkpoint) != checkpoint_sha256:
        raise ValueError("controller checkpoint SHA-256 mismatch")
    return PolicyController(
        checkpoint_path=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        policy=PolicySpec.from_mapping(string_mapping(record.get("policy"), "policy")),
        compatibility=compatibility,
        trainer_configuration=(
            string_mapping(record.get("trainer_configuration", {}), "trainer configuration")
        ),
        trainer_fingerprint=(str(record.get("trainer_fingerprint", ""))),
        provider_invariant_fingerprint=(str(record.get("provider_invariant_fingerprint", ""))),
        provider_deployment_compatibility_fingerprint=(
            str(record.get("provider_deployment_compatibility_fingerprint", ""))
        ),
        execution_metadata=string_mapping(
            record.get("execution_metadata", {}), "execution metadata"
        ),
        environment_lock=string_mapping(record.get("environment_lock", {}), "environment lock"),
        lineage=(string_mapping(record.get("lineage", {}), "controller lineage")),
        policy_kind=(text(record.get("policy_kind", "trained"), "policy kind")),
    )


def _validate_controller_compatibility(
    compatibility: ControllerCompatibility,
    source: LoadedRobotKinematicReferenceArtifact,
) -> None:
    """Require controller robot and named state identities to match its source.

    A rebuilt deployment robot asset remains source-compatible only through a
    cross-representation controller: distinct source and deployment
    representations force ``ControllerCompatibility`` to carry a passed,
    fingerprint-bound representation bridge, and the source representation
    check below ties that bridge to this reference.

    Args:
        compatibility: Controller deployment snapshot.
        source: Verified robot-reference source.

    Returns:
        None.
    """
    reference = source.reference
    if compatibility.robot_id != reference.robot_id:
        raise ValueError("controller robot identity does not match source reference")
    if compatibility.robot_asset_fingerprint != reference.robot_asset_fingerprint and (
        compatibility.source_robot_representation_id,
        compatibility.source_robot_representation_fingerprint,
    ) == (
        compatibility.robot_representation_id,
        compatibility.robot_representation_fingerprint,
    ):
        raise ValueError("controller robot asset fingerprint does not match source")
    if (
        compatibility.source_robot_representation_id != reference.robot_representation_id
        or compatibility.source_robot_representation_fingerprint
        != reference.robot_representation_fingerprint
    ):
        raise ValueError("controller source robot representation does not match reference")
    # A controller drives the hands its task uses; a parked hand only holds the reference.
    robot = reference.provenance.configuration.get("robot_configuration")
    task_hands = source.source.postprocessed.demo.hands
    expected_components = {
        name: trajectory.joint_names
        for name, trajectory in reference.components.items()
        if robot is None or robot["components"][name]["hand_side"] in task_hands
    }
    if dict(compatibility.component_joint_names) != expected_components:
        raise ValueError("controller component joint order does not match source")
    expected_objects = {
        name: trajectory.joint_names for name, trajectory in reference.objects.items()
    }
    if dict(compatibility.object_joint_names) != expected_objects:
        raise ValueError("controller object joint order does not match source")


def _encode_diagnostics(
    value: object,
    arrays: dict[str, np.ndarray],
    prefix: str,
) -> object:
    """Replace diagnostic arrays with scoped NPZ references recursively.

    Args:
        value: Diagnostic mapping, sequence, scalar, or array.
        arrays: Mutable output array mapping.
        prefix: Stable path-derived array key.

    Returns:
        JSON-compatible diagnostic schema.
    """
    if isinstance(value, np.ndarray):
        arrays[prefix] = np.asarray(value)
        return {"array": prefix}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {
            str(key): _encode_diagnostics(item, arrays, f"{prefix}_{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _encode_diagnostics(item, arrays, f"{prefix}_{index:03d}")
            for index, item in enumerate(value)
        ]
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError("diagnostic JSON floats must be finite")
        return value
    raise TypeError(f"unsupported diagnostic value {type(value).__name__}")


def _decode_diagnostics(value: object, arrays: Mapping[str, np.ndarray]) -> object:
    """Restore diagnostic arrays from recursive schema references.

    Args:
        value: JSON diagnostic schema.
        arrays: Loaded diagnostic NPZ members.

    Returns:
        Reconstructed diagnostics.
    """
    if isinstance(value, Mapping):
        if set(value) == {"array"}:
            return _array(arrays, value.get("array"), "diagnostic array")
        return {key: _decode_diagnostics(item, arrays) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_diagnostics(item, arrays) for item in value]
    return value


def _verified_source(
    path: Path, product: PhysicsRetargetProduct
) -> tuple[Path, Mapping[str, object]]:
    """Verify the robot-reference source claimed by one product.

    Args:
        path: Candidate robot reference artifact.
        product: Product carrying expected source identities.

    Returns:
        Resolved source directory and parsed manifest.
    """
    source_dir = path.expanduser().resolve()
    if source_dir.is_file():
        source_dir = source_dir.parent
    loaded = load_robot_kinematic_reference_artifact(source_dir)
    manifest = read_json(source_dir / "manifest.json")
    if loaded.reference.reference_id != product.source_reference_id:
        raise ValueError("physics retarget source reference_id mismatch")
    if manifest.get("artifact_fingerprint") != product.source_artifact_fingerprint:
        raise ValueError("physics retarget source artifact fingerprint mismatch")
    return source_dir, manifest


def _scoped_file(root: Path, relative: Path) -> Path:
    """Resolve one artifact-owned file without directory escape.

    Args:
        root: Artifact directory.
        relative: Scoped relative path.

    Returns:
        Absolute contained file path.
    """
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("artifact file escapes its directory")
    return result


def _verify_file(path: Path, files: Mapping[str, object], name: str) -> None:
    """Verify one artifact file against its manifest checksum.

    Args:
        path: Absolute file path.
        files: Manifest file records.
        name: Artifact-relative filename.

    Returns:
        None.
    """
    record = string_mapping(files.get(name), f"file {name}")
    if file_sha256(path) != str(record.get("sha256", "")):
        raise ValueError(f"physics retarget file checksum mismatch: {path}")


def _array(arrays: Mapping[str, np.ndarray], key: object, label: str) -> np.ndarray:
    """Resolve one required array by a manifest key.

    Args:
        arrays: Loaded NPZ members.
        key: Candidate array key.
        label: Validation label.

    Returns:
        Loaded NumPy array.
    """
    name = text(key, label)
    try:
        return np.asarray(arrays[name])
    except KeyError as error:
        raise ValueError(f"physics retarget artifact lacks array {name!r}") from error


def _optional_array(arrays: Mapping[str, np.ndarray], key: object) -> np.ndarray | None:
    """Resolve one optional array reference.

    Args:
        arrays: Loaded NPZ members.
        key: Optional array key.

    Returns:
        Loaded array or None.
    """
    return None if key is None else _array(arrays, key, "optional array")


def _string_list(value: object, label: str) -> list[str]:
    """Require one list of non-empty strings.

    Args:
        value: Candidate list.
        label: Validation label.

    Returns:
        Validated strings.
    """
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    return [text(item, f"{label} item") for item in value]


def _relative_path(value: object, label: str) -> Path:
    """Require one scoped relative artifact path.

    Args:
        value: Candidate path.
        label: Validation label.

    Returns:
        Validated relative path.
    """
    path = Path(text(value, label))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"{label} must be a scoped relative path")
    return path


def _json_sha256(value: object) -> str:
    """Hash one manifest core deterministically.

    Args:
        value: JSON-compatible manifest core.

    Returns:
        SHA-256 hexadecimal digest.
    """
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _json_default(value: object) -> Any:
    """Convert NumPy/path metadata into JSON-compatible values.

    Args:
        value: Candidate metadata value.

    Returns:
        JSON-compatible value.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"unsupported JSON value {type(value).__name__}")
