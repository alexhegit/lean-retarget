"""Tests for the commands behind the Hydra entry."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from leanretarget.commands import (
    COMMANDS,
    CommandResult,
    create_command,
    run_command,
    selection,
)

CONF = Path(__file__).resolve().parents[2] / "conf"


def test_every_command_has_a_configuration_and_its_own_name() -> None:
    files = {*(CONF / "stage").glob("*.yaml"), *(CONF / "view").glob("*.yaml")}
    assert len(files - {CONF / "view/common.yaml"}) == len(COMMANDS)
    for name in COMMANDS:
        assert create_command(name).name == name
        group, _, choice = selection(name).removeprefix("+").partition("=")
        assert OmegaConf.load(CONF / group / f"{choice}.yaml").command == name


def test_unknown_commands_are_rejected_with_the_available_ones() -> None:
    with pytest.raises(ValueError, match="unknown command 'missing'; available: import, "):
        create_command("missing")
    with pytest.raises(ValueError, match="must name a command"):
        run_command(OmegaConf.create({"command": ""}))


def test_run_command_passes_the_configuration_on() -> None:
    class Fake:
        name = "fake"

        def run(self, config):
            return CommandResult(self.name, metadata={"marker": config.marker})

    result = run_command(
        OmegaConf.create({"command": "fake", "marker": "configured"}), lambda name: Fake()
    )
    assert result.name == "fake" and result.metadata["marker"] == "configured"
