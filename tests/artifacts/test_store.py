"""Tests for compact artifact paths and copying between stores."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from leanretarget.artifacts.store import (
    ensure_artifact_store,
    fingerprint_destination,
    materialize_artifact_lineage,
)


def test_fingerprint_destination_extends_only_on_real_prefix_collision(
    tmp_path: Path,
) -> None:
    """Verify the normal path is eight characters and collisions extend safely."""
    parent = tmp_path / "variants"
    parent.mkdir()
    fingerprint = "a" * 64
    created_at = datetime(2026, 9, 6, 14, 30, tzinfo=timezone.utc)
    assert fingerprint_destination(
        parent, "method--", fingerprint, created_at=created_at
    ).name == "2609061430-method--aaaaaaaa"
    collision = parent / "2609061430-method--aaaaaaaa"
    collision.mkdir()
    (collision / "manifest.json").write_text(
        json.dumps({"artifact_fingerprint": "a" * 8 + "b" * 56}),
        encoding="utf-8",
    )
    assert fingerprint_destination(
        parent, "method--", fingerprint, created_at=created_at
    ).name == "2609061430-method--aaaaaaaaaaaa"


def test_fingerprint_destination_reuses_legacy_directory_by_complete_identity(
    tmp_path: Path,
) -> None:
    """A legacy leaf is reused instead of duplicating identical content."""
    parent = tmp_path / "variants"
    parent.mkdir()
    fingerprint = "b" * 64
    legacy = parent / "method--bbbbbbbb"
    legacy.mkdir()
    (legacy / "manifest.json").write_text(
        json.dumps({"artifact_fingerprint": fingerprint}),
        encoding="utf-8",
    )

    destination = fingerprint_destination(
        parent,
        "method--",
        fingerprint,
        created_at=datetime(2026, 9, 6, 14, 30, tzinfo=timezone.utc),
    )

    assert destination == legacy


def _artifact(root: Path, relative: str, fingerprint: str, *parents: dict, **changes) -> Path:
    path = root / relative
    path.mkdir(parents=True)
    (path / "payload.bin").write_bytes(relative.encode())
    (path / "manifest.json").write_text(json.dumps({
        "artifact_type": "test", "artifact_schema_version": "1",
        "artifact_fingerprint": fingerprint, "parents": list(parents), **changes,
    }))
    return path


def test_materialize_artifact_lineage_copies_declared_parents_to_new_store(
    tmp_path: Path,
) -> None:
    """Stage an artifact graph at identical relative paths using regular copies."""
    source = ensure_artifact_store(tmp_path / "source")
    _artifact(source, "canonical/parent", "1" * 64)
    child = _artifact(source, "postprocessed/child", "2" * 64, {
        "artifact_type": "test", "schema_version": "1", "fingerprint": "1" * 64,
        "path": "canonical/parent",
    })
    destination = tmp_path / "destination"

    assert materialize_artifact_lineage(child, destination) == destination / "postprocessed/child"

    for relative in ("canonical/parent", "postprocessed/child"):
        payload = destination / relative / "payload.bin"
        assert payload.read_bytes() == relative.encode() and not payload.is_symlink()
    assert (destination / ".leanretarget-artifacts.json").is_file()


def test_materialize_artifact_lineage_rejects_conflicting_existing_node(
    tmp_path: Path,
) -> None:
    """Never overwrite a destination artifact with a different identity."""
    source = ensure_artifact_store(tmp_path / "source")
    destination = ensure_artifact_store(tmp_path / "destination")
    artifact = _artifact(source, "test/a", "3" * 64)
    _artifact(destination, "test/a", "3" * 64, artifact_type="different")
    with pytest.raises(ValueError, match="materialized artifact conflicts"):
        materialize_artifact_lineage(artifact, destination)
