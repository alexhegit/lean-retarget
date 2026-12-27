"""Contracts shared by the package commands that run from a Hydra configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast

from omegaconf import DictConfig, OmegaConf

CommandStatus = Literal["completed", "failed", "cancelled"]


@dataclass(frozen=True, slots=True)
class CommandFailure:
    """A recoverable failure that is kept for inspection."""

    error_type: str
    message: str

    def __post_init__(self) -> None:
        """Require a type and a message."""
        if not self.error_type.strip() or not self.message.strip():
            raise ValueError("command failure type and message must be non-empty")

    def to_mapping(self) -> dict[str, str]:
        """Return the failure as stored in a run manifest."""
        return {"type": self.error_type, "message": self.message}


@dataclass(frozen=True, slots=True)
class CommandResult:
    """The durable outputs of one command."""

    name: str
    artifacts: tuple[Path, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)
    status: CommandStatus = "completed"
    failure: CommandFailure | None = None

    def __post_init__(self) -> None:
        """Require a consistent name, status and failure."""
        if not self.name.strip():
            raise ValueError("command name must be non-empty")
        if self.status not in {"completed", "failed", "cancelled"}:
            raise ValueError("command status must be 'completed', 'failed', or 'cancelled'")
        if self.status == "cancelled" and self.artifacts:
            raise ValueError("cancelled commands must not report generated artifacts")
        if self.status == "failed" and self.failure is None:
            raise ValueError("failed commands must report a structured failure")
        if self.status != "failed" and self.failure is not None:
            raise ValueError("only failed commands may report a structured failure")


class Command(Protocol):
    """One stage of the pipeline or one viewer."""

    name: str

    def run(self, config: DictConfig) -> CommandResult:
        """Execute the command with its composed Hydra configuration."""
        ...


def section(config: DictConfig, key: str) -> DictConfig:
    """Require one top-level Hydra mapping."""
    value = config.get(key)
    if not isinstance(value, DictConfig):
        raise TypeError(f"config.{key} must be a Hydra mapping")
    return value


def plain_mapping(value: object, label: str) -> Mapping[str, object]:
    """Convert one Hydra mapping into plain, resolved values."""
    if not isinstance(value, DictConfig):
        raise TypeError(f"{label} must be a Hydra mapping")
    plain = OmegaConf.to_container(value, resolve=True)
    if not isinstance(plain, Mapping):
        raise TypeError(f"{label} must resolve to a mapping")
    return cast(Mapping[str, object], plain)
