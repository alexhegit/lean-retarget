"""Tests for what is kept of a failed command."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from leanretarget.artifacts import load_stage_failure_artifact
from leanretarget.commands import CommandFailure, CommandResult, run_command


class _Failing:
    name = "failing"

    def __init__(self, result=None):
        self.result = result

    def run(self, config: object):
        if self.result is not None:
            return self.result
        raise RuntimeError("intentional failure")


@pytest.mark.parametrize("result", [
    None,
    CommandResult(
        "failing", status="failed", metadata={"kept": 1},
        failure=CommandFailure("RuntimeError", "intentional failure"),
    ),
])
def test_a_failed_stage_leaves_a_failure_artifact(tmp_path: Path, result) -> None:
    config = OmegaConf.create({"command": "failing", "artifact": {"root": str(tmp_path / "a")}})

    failed = run_command(config, lambda name: _Failing(result))

    assert failed.status == "failed" and failed.failure is not None
    assert failed.failure.error_type == "RuntimeError"
    assert failed.metadata["candidate_artifact_count"] == 0
    assert ("kept" in failed.metadata) == (result is not None)
    saved = load_stage_failure_artifact(failed.artifacts[0])
    assert saved.failure_message == "intentional failure"


def test_a_viewer_raises_its_own_error() -> None:
    config = OmegaConf.create({"command": "failing", "artifact_input": {"path": "input"}})
    with pytest.raises(RuntimeError, match="intentional failure"):
        run_command(config, lambda name: _Failing())
