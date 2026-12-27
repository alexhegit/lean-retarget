"""Tests for durable failure diagnostics and inspectable candidate lineage."""

import json
from pathlib import Path

from leanretarget.artifacts import StageFailureArtifactWriter, load_stage_failure_artifact
from leanretarget.artifacts.store import ensure_artifact_store
from leanretarget.commands.base import CommandFailure


def test_failure_artifact_retains_candidate_and_input_references(tmp_path: Path) -> None:
    """Verify failures retain both a visual candidate and its direct source."""
    root = ensure_artifact_store(tmp_path / "artifacts")
    source = _artifact(root, "postprocessed/source", "1" * 64)
    candidate = _artifact(root, "kinematic/candidate", "2" * 64)

    path = StageFailureArtifactWriter(root).write(
        "kinematic",
        "a" * 64,
        CommandFailure("KinematicSceneValidationFailed", "frame zero intersects object"),
        candidates=(candidate,),
        input_path=source,
    )
    loaded = load_stage_failure_artifact(path)

    assert loaded.task_name == "kinematic"
    assert loaded.failure_type == "KinematicSceneValidationFailed"
    assert loaded.failure_message == "frame zero intersects object"
    assert [reference.fingerprint for reference in loaded.candidates] == ["2" * 64]
    assert {reference.fingerprint for reference in loaded.parents} == {"1" * 64, "2" * 64}
    assert loaded.unresolved_input_path is None


def _artifact(root: Path, relative: str, fingerprint: str) -> Path:
    """Create one minimal valid artifact reference target."""
    path = root / relative
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "artifact_type": "test",
                "artifact_schema_version": "1",
                "artifact_fingerprint": fingerprint,
            }
        ),
        encoding="utf-8",
    )
    return path
