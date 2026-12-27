"""Tests for the robot viewer, without a browser or the licensed MANO models."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from leanretarget.commands import view_robot
from leanretarget.commands.view_robot import ViewRobotCommand
from leanretarget.visualization.robot_asset import scene_from_robot_asset
from leanretarget.visualization.robot_asset_mano import build_open_mano_overlays

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "conf"


def test_open_mano_loader_reports_missing_licensed_models(tmp_path: Path) -> None:
    pose = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    with pytest.raises(FileNotFoundError, match="LEANRETARGET_MANO_ASSETS_ROOT"):
        build_open_mano_overlays(tmp_path, {"right_hand": ("right", pose)}, (0.0,) * 10)


def test_unsupported_robots_are_rejected() -> None:
    with pytest.raises(ValueError, match="supports only .*; received 'unknown'"):
        scene_from_robot_asset(
            SimpleNamespace(robot_id="unknown"), mano_assets_root=None,
            mano_shape_betas=(0.0,) * 10, mano_fingers_together=True,
        )


def test_robot_viewer_can_run_without_mano_assets(monkeypatch) -> None:
    """The robot-only viewer must not invent a local MANO data path."""
    monkeypatch.delenv("LEANRETARGET_MANO_ASSETS_ROOT", raising=False)
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        config = compose(config_name="base", overrides=["+view=robot", "visualization.port=9000"])
    scene = SimpleNamespace(robot_id=config.robot.name, mano_overlays=())
    options: dict = {}
    for name, value in {
        "bootstrap_robot_registry": lambda: SimpleNamespace(create=lambda *_: object()),
        "scene_from_robot_asset": lambda _robot, **received: options.update(received) or scene,
        "ViserRobotAssetServer": lambda *_, **__: SimpleNamespace(
            serve=lambda host, port: options.update(address=(host, port))
        ),
    }.items():
        monkeypatch.setattr(view_robot, name, value)
    result = ViewRobotCommand().run(config)
    assert options["mano_assets_root"] is None and options["address"] == ("127.0.0.1", 9000)
    assert result.metadata["open_mano_hands"] == 0
