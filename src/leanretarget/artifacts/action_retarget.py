"""Immutable action artifacts with a portable scene and verified reference parent."""

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leanretarget.artifacts.robot_kinematic_reference import (
    LoadedRobotKinematicReferenceArtifact,
    load_robot_kinematic_reference_artifact,
)
from leanretarget.artifacts.store import (
    artifact_ref,
    ensure_artifact_store,
    find_artifact_store,
    fingerprint_destination,
    resolve_artifact_ref,
)
from leanretarget.contracts.action_retarget import ActionRetargetProduct
from leanretarget.fields import file_sha256, json_sha256


@dataclass(frozen=True)
class LoadedActionRetargetArtifact:
    product: ActionRetargetProduct
    path: Path
    source: LoadedRobotKinematicReferenceArtifact


@dataclass(frozen=True)
class ActionRetargetArtifactWriter:
    artifact_root: Path

    def write(self, product, source_artifact_path, *, scene_directory, loaded_source=None):
        """``loaded_source`` reuses the caller's verified load of the parent."""
        root = ensure_artifact_store(self.artifact_root)
        source = loaded_source or load_robot_kinematic_reference_artifact(source_artifact_path)
        source_manifest = json.loads((source.path / "manifest.json").read_text())
        product.validate_source(source.reference, source_manifest["artifact_fingerprint"])
        parent = artifact_ref(root, source.path, source_manifest).to_manifest()
        output_parent = root / "action_retarget"
        output_parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".action-", dir=output_parent))
        try:
            np.savez_compressed(stage / "action_retarget.npz", **product.arrays)
            shutil.copytree(scene_directory, stage / "scene")
            if not (stage / "scene/action_scene.xml").is_file():
                raise ValueError("action artifact requires its materialized scene")
            manifest = {
                "artifact_type": "leanretarget.action_retarget",
                "artifact_schema_version": product.schema_version,
                "source": parent,
                "parents": [parent],
                "source_reference_id": product.source_reference_id,
                "robot_id": product.robot_id,
                "robot_asset_fingerprint": product.robot_asset_fingerprint,
                "configuration": product.configuration,
                "diagnostics": product.diagnostics,
                "files": {
                    file.relative_to(stage).as_posix(): {"sha256": file_sha256(file)}
                    for file in sorted(stage.rglob("*"))
                    if file.is_file()
                },
            }
            manifest["artifact_fingerprint"] = json_sha256(manifest)
            (stage / "manifest.json").write_text(
                json.dumps(manifest, indent=2, allow_nan=False) + "\n"
            )
            destination = fingerprint_destination(
                output_parent, "action--", manifest["artifact_fingerprint"]
            )
            if destination.exists():
                load_action_retarget_artifact(destination)
            else:
                stage.replace(destination)
            return destination.resolve()
        finally:
            if stage.exists():
                shutil.rmtree(stage)


def load_action_retarget_artifact(path):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        path = path.parent
    manifest = json.loads((path / "manifest.json").read_text())
    if (
        manifest.get("artifact_type") != "leanretarget.action_retarget"
        or manifest.get("artifact_schema_version") != "2"
    ):
        raise ValueError("unsupported action retarget artifact")
    core = dict(manifest)
    fingerprint = core.pop("artifact_fingerprint")
    if json_sha256(core) != fingerprint:
        raise ValueError("action artifact fingerprint mismatch")
    files = manifest["files"]
    if not {"action_retarget.npz", "scene/action_scene.xml"}.issubset(files):
        raise ValueError("action artifact lacks trajectory or scene")
    for name, record in files.items():
        file = (path / name).resolve()
        if not file.is_relative_to(path) or not file.is_file():
            raise ValueError("action artifact file escapes artifact or is missing")
        if file_sha256(file) != record["sha256"]:
            raise ValueError("action artifact data checksum mismatch")
    parent = manifest["source"]
    if (
        manifest["parents"] != [parent]
        or parent["artifact_type"] != "leanretarget.robot_kinematic_reference"
    ):
        raise ValueError("action artifact parent mismatch")
    source_path = resolve_artifact_ref(find_artifact_store(path), parent)
    source = load_robot_kinematic_reference_artifact(source_path)
    with np.load(path / "action_retarget.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    product = ActionRetargetProduct(
        source_reference_id=manifest["source_reference_id"],
        source_artifact_fingerprint=parent["fingerprint"],
        robot_id=manifest["robot_id"],
        robot_asset_fingerprint=manifest["robot_asset_fingerprint"],
        arrays=arrays,
        configuration=manifest["configuration"],
        diagnostics=manifest["diagnostics"],
        schema_version=manifest["artifact_schema_version"],
    )
    source_manifest = json.loads((source.path / "manifest.json").read_text())
    product.validate_source(source.reference, source_manifest["artifact_fingerprint"])
    return LoadedActionRetargetArtifact(product, path, source)
