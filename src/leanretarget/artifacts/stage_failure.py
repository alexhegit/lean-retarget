"""Immutable diagnostics for a pipeline stage that did not complete successfully."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from leanretarget.artifacts.store import (
    ArtifactRef,
    artifact_ref,
    ensure_artifact_store,
    find_artifact_store,
    fingerprint_destination,
)
from leanretarget.fields import json_sha256, mapping

STAGE_FAILURE_ARTIFACT_SCHEMA_VERSION = "1"


@dataclass(frozen=True, slots=True)
class LoadedStageFailureArtifact:
    """Loaded, fingerprint-verified failure diagnostic artifact."""

    path: Path
    task_name: str
    failure_type: str
    failure_message: str
    config_fingerprint: str
    parents: tuple[ArtifactRef, ...]
    candidates: tuple[ArtifactRef, ...]
    unresolved_input_path: str | None


@dataclass(frozen=True, slots=True)
class StageFailureArtifactWriter:
    """Persist a durable error record and any inspectable candidate artifacts."""

    artifact_root: Path

    def write(
        self,
        task_name: str,
        config_fingerprint: str,
        failure: object,
        *,
        candidates: Sequence[Path] = (),
        input_path: Path | None = None,
    ) -> Path:
        """Atomically write one stage-failure artifact.

        Args:
            task_name: Stable failed task identity.
            config_fingerprint: Fingerprint of the fully composed task config.
            failure: Structured task failure summary.
            candidates: Optional complete artifacts produced before the failure.
            input_path: Optional direct input which may be retained for inspection.

        Returns:
            Absolute immutable failure-artifact directory.
        """
        if not task_name.strip():
            raise ValueError("failed task name must be non-empty")
        _fingerprint(config_fingerprint, "config_fingerprint")
        root = ensure_artifact_store(self.artifact_root)
        candidate_refs = tuple(_reference(candidate, root) for candidate in candidates)
        input_ref, unresolved_input_path = _input_reference(input_path, root)
        parents = _unique_refs((*candidate_refs, *((input_ref,) if input_ref else ())))
        parent = root / "failures" / _safe_component(task_name)
        parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".failure-", dir=parent))
        try:
            core: dict[str, object] = {
                "artifact_type": "leanretarget.stage_failure",
                "artifact_schema_version": STAGE_FAILURE_ARTIFACT_SCHEMA_VERSION,
                "failed_task": task_name,
                "status": "failed",
                "failure": _failure_mapping(failure),
                "config_fingerprint": config_fingerprint,
                "parents": [reference.to_manifest() for reference in parents],
                "candidates": [reference.to_manifest() for reference in candidate_refs],
            }
            if unresolved_input_path is not None:
                core["unresolved_input_path"] = unresolved_input_path
            manifest = dict(core)
            manifest["artifact_fingerprint"] = json_sha256(core)
            (stage / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            output = fingerprint_destination(
                parent, "failure--", str(manifest["artifact_fingerprint"])
            )
            if output.exists():
                load_stage_failure_artifact(output)
                shutil.rmtree(stage)
                return output.resolve()
            stage.replace(output)
            return output.resolve()
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise


def load_stage_failure_artifact(path: Path) -> LoadedStageFailureArtifact:
    """Load and validate one immutable stage-failure artifact.

    Args:
        path: Failure artifact directory or its manifest path.

    Returns:
        Verified stage-failure artifact metadata.
    """
    directory = path.expanduser().resolve()
    if directory.is_file():
        directory = directory.parent
    manifest_path = directory / "manifest.json"
    manifest = mapping(json.loads(manifest_path.read_text(encoding="utf-8")), "manifest")
    if manifest.get("artifact_type") != "leanretarget.stage_failure":
        raise ValueError(f"unsupported stage failure artifact at {directory}")
    if manifest.get("artifact_schema_version") != STAGE_FAILURE_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported stage failure artifact schema")
    fingerprint = _text(manifest.get("artifact_fingerprint"), "artifact_fingerprint")
    core = dict(manifest)
    core.pop("artifact_fingerprint", None)
    if json_sha256(core) != fingerprint:
        raise ValueError("stage failure artifact fingerprint mismatch")
    if manifest.get("status") != "failed":
        raise ValueError("stage failure artifact status must be 'failed'")
    task_name = _text(manifest.get("failed_task"), "failed_task")
    failure_record = mapping(manifest.get("failure"), "failure")
    failure_type = _text(failure_record.get("type"), "failure.type")
    failure_message = _text(failure_record.get("message"), "failure.message")
    config_fingerprint = _text(manifest.get("config_fingerprint"), "config_fingerprint")
    _fingerprint(config_fingerprint, "config_fingerprint")
    parents = tuple(_artifact_refs(manifest.get("parents"), "parents"))
    candidates = tuple(_artifact_refs(manifest.get("candidates"), "candidates"))
    if any(candidate not in parents for candidate in candidates):
        raise ValueError("failure candidates must also be retained as parents")
    unresolved = manifest.get("unresolved_input_path")
    if unresolved is not None and (not isinstance(unresolved, str) or not unresolved.strip()):
        raise ValueError("unresolved_input_path must be a non-empty string when present")
    return LoadedStageFailureArtifact(
        path=directory,
        task_name=task_name,
        failure_type=failure_type,
        failure_message=failure_message,
        config_fingerprint=config_fingerprint,
        parents=parents,
        candidates=candidates,
        unresolved_input_path=unresolved,
    )


def _reference(path: Path, expected_root: Path) -> ArtifactRef:
    """Read one candidate artifact into a same-store typed reference.

    Args:
        path: Candidate artifact directory.
        expected_root: Artifact store that owns the failure record.

    Returns:
        Verified typed artifact reference.
    """
    directory = path.expanduser().resolve()
    if find_artifact_store(directory) != expected_root:
        raise ValueError("failure candidates must use the configured artifact store")
    manifest = mapping(
        json.loads((directory / "manifest.json").read_text(encoding="utf-8")),
        "candidate manifest",
    )
    return artifact_ref(expected_root, directory, manifest)


def _failure_mapping(failure: object) -> dict[str, str]:
    """Extract a structured error summary without importing the task package.

    Args:
        failure: Object exposing ``error_type`` and ``message`` attributes.

    Returns:
        JSON-compatible failure mapping.
    """
    error_type = _text(getattr(failure, "error_type", None), "failure.error_type")
    message = _text(getattr(failure, "message", None), "failure.message")
    return {"type": error_type, "message": message}


def _input_reference(input_path: Path | None, root: Path) -> tuple[ArtifactRef | None, str | None]:
    """Resolve a direct input into a parent reference when it is valid and local.

    Args:
        input_path: Optional configured input artifact path.
        root: Artifact store that owns the failure record.

    Returns:
        Valid input reference plus an unresolved path fallback.
    """
    if input_path is None:
        return None, None
    candidate = input_path.expanduser().resolve()
    try:
        return _reference(candidate, root), None
    except (FileNotFoundError, ValueError, TypeError, json.JSONDecodeError, OSError):
        return None, str(candidate)


def _artifact_refs(value: object, label: str) -> list[ArtifactRef]:
    """Deserialize a list of typed artifact references.

    Args:
        value: Candidate JSON list.
        label: Human-readable field name.

    Returns:
        Validated artifact references.
    """
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    result: list[ArtifactRef] = []
    for item in value:
        record = mapping(item, label)
        result.append(
            ArtifactRef(
                artifact_type=_text(record.get("artifact_type"), f"{label}.artifact_type"),
                schema_version=_text(record.get("schema_version"), f"{label}.schema_version"),
                fingerprint=_text(record.get("fingerprint"), f"{label}.fingerprint"),
                path=_text(record.get("path"), f"{label}.path"),
            )
        )
    return result


def _unique_refs(references: Sequence[ArtifactRef]) -> tuple[ArtifactRef, ...]:
    """Deduplicate references while preserving deterministic first occurrence order.

    Args:
        references: Candidate artifact references.

    Returns:
        Unique ordered references.
    """
    result: list[ArtifactRef] = []
    seen: set[str] = set()
    for reference in references:
        if reference.fingerprint not in seen:
            seen.add(reference.fingerprint)
            result.append(reference)
    return tuple(result)


def _safe_component(value: str) -> str:
    """Convert one stable task name into a scoped artifact-directory component.

    Args:
        value: Stable task identity.

    Returns:
        Filesystem-safe component.
    """
    result = "".join(
        character if character.isalnum() or character in "_.-" else "_"
        for character in value
    )
    if not result:
        raise ValueError("artifact component must be non-empty")
    return result


def _text(value: object, label: str) -> str:
    """Require one non-empty string value.

    Args:
        value: Candidate scalar value.
        label: Human-readable validation label.

    Returns:
        Stripped text value.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _fingerprint(value: str, label: str) -> None:
    """Validate one lowercase SHA-256 fingerprint.

    Args:
        value: Candidate fingerprint text.
        label: Human-readable validation label.

    Returns:
        None.
    """
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} must be a lowercase SHA-256 fingerprint")
