"""Tests for bringing the inputs of a stage into its artifact store."""

import json
from pathlib import Path

import pytest

from leanretarget.artifacts.store import ensure_artifact_store
from leanretarget.commands.artifact_inputs import prepare_artifact_inputs


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """An artifact in another store."""
    path = ensure_artifact_store(tmp_path / "source") / "input/demo"
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps({
        "artifact_type": "test", "artifact_schema_version": "1",
        "artifact_fingerprint": "1" * 64, "parents": [],
    }))
    return path


def test_inputs_are_copied_and_a_manifest_file_stands_for_its_directory(
    source: Path, tmp_path: Path
) -> None:
    root = tmp_path / "run/artifacts"
    inputs = {"directory": source, "file": source / "manifest.json", "none": None}
    copied = root / "input/demo"
    prepared = prepare_artifact_inputs(root, inputs)
    assert prepared == {"directory": copied, "file": copied, "none": None}
    assert (copied / "manifest.json").is_file()


@pytest.mark.parametrize(("policy", "terminal", "answer", "message"), [
    ("error", True, "yes", "input/output stores differ"),
    ("prompt", False, "yes", "cannot prompt"),
    ("prompt", True, "", "declined"),
])
def test_nothing_is_copied_without_consent(
    source: Path, tmp_path: Path, monkeypatch, policy, terminal, answer, message
) -> None:
    root = tmp_path / "run/artifacts"
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    with pytest.raises(ValueError, match=message):
        prepare_artifact_inputs(
            root, {"source": source}, policy, interactive_terminal=lambda: terminal
        )
    assert not root.exists()


def test_a_confirmed_prompt_copies_all_inputs_at_once(
    source: Path, tmp_path: Path, monkeypatch
) -> None:
    prompts: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "yes")
    prepared = prepare_artifact_inputs(
        tmp_path / "run", {"a": source, "b": source / "manifest.json"}, "prompt",
        interactive_terminal=lambda: True,
    )
    assert len(prompts) == 1 and (prepared["a"] / "manifest.json").is_file()


def test_an_input_outside_a_store_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "external").mkdir()
    with pytest.raises(ValueError, match="outside a marked artifact store"):
        prepare_artifact_inputs(tmp_path / "run", {"source": tmp_path / "external"})
