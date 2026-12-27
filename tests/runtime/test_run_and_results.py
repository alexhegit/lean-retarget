"""Tests for the record that every command leaves in its run directory."""

import json
from pathlib import Path

from omegaconf import OmegaConf

from leanretarget.artifacts.store import ensure_artifact_store
from leanretarget.commands.base import CommandResult
from leanretarget.runtime import write_run_manifest


def test_run_manifest_records_the_seed_and_the_artifacts(tmp_path: Path) -> None:
    store = ensure_artifact_store(tmp_path / "artifacts")
    references = []
    for name, fingerprint in (("source", "a" * 64), ("result", "b" * 64)):
        artifact = store / "test" / name
        artifact.mkdir(parents=True)
        (artifact / "manifest.json").write_text(json.dumps({
            "artifact_type": name, "artifact_schema_version": "1",
            "artifact_fingerprint": fingerprint,
        }))
        references.append({
            "artifact_type": name, "schema_version": "1", "fingerprint": fingerprint,
            "path": f"test/{name}",
        })
    config = OmegaConf.create({
        "command": "test", "artifact_input": {"path": str(store / "test/source")}, "seed": 7,
    })
    path = write_run_manifest(
        tmp_path / "run", config, CommandResult("test", artifacts=(store / "test/result",))
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["status"] == "completed" and manifest["seed"] == 7
    assert [manifest["inputs"], manifest["outputs"]] == [[references[0]], [references[1]]]
