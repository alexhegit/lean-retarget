"""Run the command that a composed Hydra configuration selects."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from leanretarget.artifacts import StageFailureArtifactWriter
from leanretarget.commands.base import Command, CommandFailure, CommandResult
from leanretarget.commands.registry import create_command


def run_command(
    config: DictConfig, create: Callable[[str], Command] = create_command
) -> CommandResult:
    """Execute ``config.command``; ``create`` replaces the built-in commands in tests.

    A stage that fails leaves a failure artifact and returns a failed result. A viewer has no
    artifact store, so its error is raised.
    """
    name = str(config.get("command", "")).strip()
    if not name:
        raise ValueError("config.command must name a command")
    command = create(name)
    artifact = config.get("artifact")
    try:
        result = command.run(config)
    except Exception as error:
        if not isinstance(artifact, DictConfig):
            raise
        return _failure_result(config, name, CommandFailure(type(error).__name__, str(error)))
    if result.status != "failed" or not isinstance(artifact, DictConfig):
        return result
    assert result.failure is not None
    return _failure_result(config, name, result.failure, result.artifacts, result.metadata)


def _failure_result(
    config: DictConfig,
    name: str,
    failure: CommandFailure,
    candidates: tuple[Path, ...] = (),
    metadata: Mapping[str, object] | None = None,
) -> CommandResult:
    """Keep the failure, its input and any artifact written before it for inspection."""
    root = str(config.artifact.get("root", "")).strip()
    if not root:
        raise ValueError("artifact.root must be configured to keep a failure")
    path = StageFailureArtifactWriter(Path(root)).write(
        name, _config_fingerprint(config), failure,
        candidates=candidates, input_path=_input_path(config),
    )
    return CommandResult(
        name,
        artifacts=(path,),
        metadata={
            **(metadata or {}),
            "failure_artifact": str(path), "candidate_artifact_count": len(candidates),
        },
        status="failed",
        failure=failure,
    )


def _input_path(config: DictConfig) -> Path | None:
    """The input artifact of the command, if it has one."""
    artifact_input = config.get("artifact_input")
    if not isinstance(artifact_input, DictConfig):
        return None
    value = str(artifact_input.get("path", "")).strip()
    return Path(value).expanduser() if value else None


def _config_fingerprint(config: DictConfig) -> str:
    """Hash the resolved configuration in the same way as the run manifest."""
    payload = json.dumps(
        OmegaConf.to_container(config, resolve=True),
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
