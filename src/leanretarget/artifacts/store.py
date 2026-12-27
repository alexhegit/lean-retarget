"""Shared identities and filesystem rules for immutable benchmark artifacts."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from leanretarget.fields import as_text, as_utc

ARTIFACT_STORE_MARKER = ".leanretarget-artifacts.json"
ARTIFACT_STORE_SCHEMA_VERSION = "1"
DEFAULT_FINGERPRINT_PREFIX_LENGTH = 8


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """Identify one immutable artifact independently from a task execution.

    Args:
        artifact_type: Stable benchmark-owned artifact type.
        schema_version: Persistence schema used by the artifact manifest.
        fingerprint: Complete SHA-256 artifact fingerprint.
        path: Artifact-store-relative directory.

    Returns:
        Immutable validated artifact reference.
    """

    artifact_type: str
    schema_version: str
    fingerprint: str
    path: str

    def __post_init__(self) -> None:
        """Validate stable identity and scoped relative location.

        Args:
            None.

        Returns:
            None.
        """
        for label, value in (
            ("artifact_type", self.artifact_type),
            ("schema_version", self.schema_version),
            ("fingerprint", self.fingerprint),
            ("path", self.path),
        ):
            if not value.strip():
                raise ValueError(f"artifact reference {label} must be non-empty")
        if len(self.fingerprint) != 64 or any(
            character not in "0123456789abcdef" for character in self.fingerprint
        ):
            raise ValueError("artifact reference fingerprint must be lowercase SHA-256")
        relative = Path(self.path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("artifact reference path must be scoped and relative")

    def to_manifest(self) -> dict[str, str]:
        """Convert the reference to a JSON-compatible manifest record.

        Args:
            None.

        Returns:
            Manifest mapping containing the complete identity.
        """
        return {
            "artifact_type": self.artifact_type,
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "path": self.path,
        }


def ensure_artifact_store(root: Path) -> Path:
    """Create or validate the marker for one artifact store.

    Args:
        root: Candidate artifact store root.

    Returns:
        Resolved artifact store root.
    """
    resolved = root.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    marker = resolved / ARTIFACT_STORE_MARKER
    expected = {
        "artifact_store": "leanretarget",
        "schema_version": ARTIFACT_STORE_SCHEMA_VERSION,
    }
    if marker.exists():
        value = json.loads(marker.read_text(encoding="utf-8"))
        if value != expected:
            raise ValueError(f"unsupported artifact store marker: {marker}")
    else:
        marker.write_text(
            json.dumps(expected, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return resolved


def find_artifact_store(path: Path) -> Path:
    """Find the marked artifact store owning one artifact path.

    Args:
        path: Artifact directory or file inside the store.

    Returns:
        Resolved artifact store root.
    """
    resolved = path.expanduser().resolve()
    start = resolved.parent if resolved.is_file() else resolved
    for candidate in (start, *start.parents):
        if (candidate / ARTIFACT_STORE_MARKER).is_file():
            return candidate
    raise ValueError(f"artifact is outside a marked leanretarget store: {resolved}")


def artifact_ref(
    root: Path,
    artifact_dir: Path,
    manifest: Mapping[str, object],
) -> ArtifactRef:
    """Build a typed reference from a verified artifact manifest.

    Args:
        root: Owning artifact store root.
        artifact_dir: Artifact directory inside the store.
        manifest: Parsed artifact manifest.

    Returns:
        Validated artifact reference.
    """
    resolved_root = root.resolve()
    resolved_dir = artifact_dir.resolve()
    if not resolved_dir.is_relative_to(resolved_root):
        raise ValueError("artifact directory must remain inside its store")
    schema = manifest.get("artifact_schema_version", manifest.get("asset_schema_version"))
    fingerprint = manifest.get(
        "artifact_fingerprint", manifest.get("asset_fingerprint")
    )
    return ArtifactRef(
        artifact_type=str(manifest.get("artifact_type", "")),
        schema_version=str(schema or ""),
        fingerprint=str(fingerprint or ""),
        path=resolved_dir.relative_to(resolved_root).as_posix(),
    )


def resolve_artifact_ref(root: Path, reference: Mapping[str, object]) -> Path:
    """Resolve a manifest reference without allowing store escape.

    Args:
        root: Owning artifact store root.
        reference: Serialized ``ArtifactRef`` mapping.

    Returns:
        Absolute referenced artifact directory.
    """
    relative = Path(str(reference.get("path", "")))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("artifact reference path must be scoped and relative")
    resolved = (root.resolve() / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("artifact reference escapes its store")
    return resolved


def materialize_artifact_lineage(
    source_artifact: Path,
    destination_root: Path,
) -> Path:
    """Copy one artifact and its declared parent lineage into another store.

    The destination keeps every artifact at the same store-relative path, so all
    path-based references remain valid after staging.  Copies are ordinary
    filesystem copies; the destination is therefore self-contained and safe to
    modify or remove independently from the source store.

    Args:
        source_artifact: Artifact directory (or manifest) in a marked source store.
        destination_root: Destination store root, created when needed.

    Returns:
        The staged artifact directory in ``destination_root``.  If both paths
        already resolve to the same store, the original artifact directory is
        returned without copying.
    """
    source = _artifact_directory(source_artifact)
    source_store = find_artifact_store(source)
    destination_store = ensure_artifact_store(destination_root)
    if source_store == destination_store:
        return source
    if source in destination_store.parents:
        raise ValueError(
            "artifact source cannot contain the destination store; choose a separate output store"
        )
    _reject_symlinks(source)

    nodes: list[_MaterializationNode] = []
    _collect_materialization_nodes(source, source_store, nodes, set(), set())
    for node in nodes:
        target = destination_store / node.relative
        if target.exists() or target.is_symlink():
            _validate_materialized_node(target, node)
            continue
        stage_root = Path(
            tempfile.mkdtemp(prefix=".leanretarget-materialize-", dir=destination_store)
        )
        stage = stage_root / node.relative
        try:
            stage.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(node.source, stage, symlinks=True)
            _reject_symlinks(stage)
            _validate_materialized_node(stage, node)
            target.parent.mkdir(parents=True, exist_ok=True)
            stage.replace(target)
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)
    return (destination_store / source.relative_to(source_store)).resolve()


@dataclass(frozen=True, slots=True)
class _MaterializationNode:
    """One artifact node collected in dependency-first order."""

    source: Path
    relative: Path
    manifest_name: str
    manifest: Mapping[str, object]


def _artifact_directory(path: Path) -> Path:
    """Resolve one regular artifact directory without following an input symlink."""
    candidate = path.expanduser()
    if candidate.is_symlink():
        raise ValueError(f"artifact path must not be a symbolic link: {candidate}")
    resolved = candidate.resolve()
    if resolved.is_file():
        resolved = resolved.parent
    if not resolved.is_dir():
        raise FileNotFoundError(f"artifact directory is missing: {resolved}")
    return resolved


def _collect_materialization_nodes(
    source: Path,
    source_store: Path,
    nodes: list[_MaterializationNode],
    visiting: set[Path],
    seen: set[Path],
) -> None:
    """Collect declared parents before one artifact, rejecting broken lineage."""
    source = source.resolve()
    if source in visiting:
        raise ValueError(f"artifact parent cycle detected at {source}")
    if source in seen:
        return
    if not source.is_relative_to(source_store):
        raise ValueError(f"artifact escapes its source store: {source}")
    manifest_name, manifest = _read_store_manifest(source)
    visiting.add(source)
    raw_parents = manifest.get("parents", [])
    if not isinstance(raw_parents, list):
        raise TypeError(f"artifact parents must be a list: {source}")
    for raw_parent in raw_parents:
        if not isinstance(raw_parent, Mapping):
            raise TypeError(f"artifact parent must be a mapping: {source}")
        reference = ArtifactRef(
            artifact_type=as_text(raw_parent.get("artifact_type"), "parent artifact_type"),
            schema_version=as_text(
                raw_parent.get("schema_version"), "parent schema_version"
            ),
            fingerprint=as_text(raw_parent.get("fingerprint"), "parent fingerprint"),
            path=as_text(raw_parent.get("path"), "parent path"),
        )
        parent_candidate = source_store / reference.path
        if parent_candidate.is_symlink():
            raise ValueError(
                f"artifact lineage must not contain symbolic links: {parent_candidate}"
            )
        parent = resolve_artifact_ref(source_store, reference.to_manifest())
        if not parent.is_dir() or parent.is_symlink():
            raise FileNotFoundError(f"artifact parent is missing: {parent}")
        _, parent_manifest = _read_store_manifest(parent)
        if (
            as_text(parent_manifest.get("artifact_type"), "parent artifact_type")
            != reference.artifact_type
            or _store_schema(parent_manifest) != reference.schema_version
            or _store_fingerprint(parent_manifest) != reference.fingerprint
        ):
            raise ValueError(f"artifact parent reference does not match manifest: {source}")
        _collect_materialization_nodes(parent, source_store, nodes, visiting, seen)
    visiting.remove(source)
    seen.add(source)
    nodes.append(
        _MaterializationNode(
            source=source,
            relative=source.relative_to(source_store),
            manifest_name=manifest_name,
            manifest=manifest,
        )
    )


def _validate_materialized_node(path: Path, node: _MaterializationNode) -> None:
    """Ensure an existing/staged destination has the exact source identity."""
    if not path.is_dir() or path.is_symlink():
        raise ValueError(f"materialized artifact must be a regular directory: {path}")
    _reject_symlinks(path)
    manifest_name, manifest = _read_store_manifest(path)
    if (
        manifest_name != node.manifest_name
        or as_text(manifest.get("artifact_type"), "artifact_type")
        != as_text(node.manifest.get("artifact_type"), "artifact_type")
        or _store_schema(manifest) != _store_schema(node.manifest)
        or _store_fingerprint(manifest) != _store_fingerprint(node.manifest)
    ):
        raise ValueError(f"materialized artifact conflicts with source: {path}")


def _read_store_manifest(path: Path) -> tuple[str, Mapping[str, object]]:
    """Read the owning manifest used for lineage traversal."""
    for name in ("manifest.json", "asset.json", "resource.json"):
        candidate = path / name
        if candidate.is_file():
            value = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(value, Mapping):
                raise TypeError(f"artifact manifest must be a mapping: {candidate}")
            return name, value
    raise FileNotFoundError(f"artifact manifest is missing: {path}")


def _store_schema(manifest: Mapping[str, object]) -> str:
    """Read one schema identity from any supported artifact manifest spelling."""
    return as_text(
        manifest.get(
            "artifact_schema_version",
            manifest.get("asset_schema_version", manifest.get("schema_version")),
        ),
        "schema_version",
    )


def _store_fingerprint(manifest: Mapping[str, object]) -> str:
    """Read one artifact fingerprint from any supported manifest spelling."""
    return as_text(
        manifest.get("artifact_fingerprint", manifest.get("asset_fingerprint")),
        "artifact_fingerprint",
    )


def _reject_symlinks(root: Path) -> None:
    """Reject symlinks in an artifact tree so staging remains self-contained."""
    for directory, directories, files in os.walk(root, followlinks=False):
        for name in (*directories, *files):
            candidate = Path(directory) / name
            if candidate.is_symlink():
                raise ValueError(
                    f"artifact lineage must not contain symbolic links: {candidate}"
                )


def fingerprint_destination(
    parent: Path,
    stem: str,
    fingerprint: str,
    *,
    created_at: datetime | None = None,
) -> Path:
    """Choose a compact deterministic destination for a full fingerprint.

    Args:
        parent: Semantic parent directory for the artifact type.
        stem: Optional human-readable filename prefix, including separators.
        fingerprint: Complete SHA-256 artifact fingerprint.

    Returns:
        Non-conflicting path using a UTC ``YYMMDDHHMM`` prefix and at least
        eight fingerprint characters. Existing artifacts with the complete
        fingerprint are reused regardless of their legacy or new leaf name.
    """
    if len(fingerprint) != 64:
        raise ValueError("artifact fingerprint must be a complete SHA-256 digest")
    existing = _find_fingerprint_destination(parent, fingerprint)
    if existing is not None:
        return existing
    timestamp = as_utc(created_at or datetime.now(timezone.utc))
    time_prefix = timestamp.strftime("%y%m%d%H%M")
    prefix_length = DEFAULT_FINGERPRINT_PREFIX_LENGTH
    while prefix_length <= len(fingerprint):
        candidate = parent / f"{time_prefix}-{stem}{fingerprint[:prefix_length]}"
        if not candidate.exists():
            return candidate
        existing = _existing_fingerprint(candidate)
        if existing == fingerprint:
            return candidate
        prefix_length += 4
    raise FileExistsError(f"unable to allocate unique artifact path under {parent}")


def _find_fingerprint_destination(parent: Path, fingerprint: str) -> Path | None:
    """Find an existing direct child carrying one complete fingerprint.

    Temporary writer directories are ignored so a staged manifest cannot be
    mistaken for an already committed artifact during the same write.
    """
    if not parent.is_dir():
        return None
    for candidate in sorted(parent.iterdir(), key=lambda path: path.name):
        if candidate.name.startswith(".") or not candidate.is_dir():
            continue
        if _existing_fingerprint(candidate) == fingerprint:
            return candidate
    return None


def _existing_fingerprint(path: Path) -> str:
    """Read the complete fingerprint stored by an existing artifact.

    Args:
        path: Existing artifact directory.

    Returns:
        Stored fingerprint, or an empty string for malformed content.
    """
    for filename in ("manifest.json", "asset.json", "resource.json"):
        manifest_path = path / filename
        if manifest_path.is_file():
            value = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(value, Mapping):
                return str(
                    value.get("artifact_fingerprint", value.get("asset_fingerprint", ""))
                )
    return ""


def safe_component(value: object, label: str) -> str:
    """A non-empty string that is one path component."""
    result = as_text(value, label)
    if result in {".", ".."} or "/" in result or "\\" in result:
        raise ValueError(f"{label} must be one safe path component")
    return result


def demo_sequence_key(demo: object) -> str:
    """Directory name of a demonstration: its sequence, after its subject if it has one."""
    source = getattr(demo, "source")
    sequence = safe_component(getattr(source, "sequence_id"), "sequence_id")
    subject = getattr(source, "subject_id")
    if subject is None:
        return sequence
    return f"{safe_component(subject, 'subject_id')}-{sequence}"
