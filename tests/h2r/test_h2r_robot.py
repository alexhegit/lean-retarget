"""One robot config per hand model serves two-hand, right-hand and left-hand robot packages."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from leanretarget.h2r.robot import _restrict_to_hands, resolve_robot

ROBOT_CONFIG = Path(__file__).resolve().parents[2] / "conf/robot/vw_free_sharpa_wave.yaml"


def _keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


@pytest.mark.parametrize("side", ["right", "left"])
def test_config_is_restricted_to_the_hands_of_the_robot_package(side):
    other = "left" if side == "right" else "right"
    config = OmegaConf.to_container(OmegaConf.load(ROBOT_CONFIG), resolve=True)
    assert {c["hand_side"] for c in config["components"].values()} == {"left", "right"}
    mjcf = config["representations"]["mjcf"]["semantics"]
    # The package semantics of a single-hand robot name only that hand's joints and bodies.
    semantics = {
        "joint_names": [f"{side}_wrist_joint"] + [
            name for group in config["components"][f"{side}_hand"]["finger_joint_groups"].values()
            for name in group
        ],
        "body_names": list(config["components"][f"{side}_hand"]["landmark_sites"].values()),
    }
    restricted = _restrict_to_hands(config, {side}, semantics)
    assert set(restricted["components"]) == {f"{side}_hand"}
    assert not {other, f"{other}_hand"} & set(_keys(restricted))
    for representation in restricted["representations"].values():
        tips = representation["semantics"].get("fingertip_contact_bodies", {})
        assert set(tips) <= set(semantics["body_names"])
    scales = restricted["joint_scales"]
    for use in ("action_retarget_acceleration", "rl_target_acceleration", "rl_action_residual"):
        assert set(scales[use]["joint_overrides"]) <= set(semantics["joint_names"])
        for group in ("arm", "fingers"):
            assert scales[use][group] == config["joint_scales"][use][group]
    # Both hands present: nothing is dropped, so unknown joint names still reach validation.
    both = {"joint_names": [], "body_names": list(mjcf.get("fingertip_contact_bodies", {}))}
    assert _restrict_to_hands(config, {"left", "right"}, both) == config


def test_single_hand_keeps_unknown_scale_names_for_asset_validation():
    config = OmegaConf.to_container(OmegaConf.load(ROBOT_CONFIG), resolve=True)
    overrides = config["joint_scales"]["rl_target_acceleration"]["joint_overrides"]
    overrides.update(left_wrist_jont=0.3, right_wrist_jont=0.3, right_wrist_joint=0.3)
    semantics = {"joint_names": ["left_wrist_joint"], "body_names": []}
    restricted = _restrict_to_hands(config, {"left"}, semantics)
    remaining = restricted["joint_scales"]["rl_target_acceleration"]["joint_overrides"]
    assert {"left_wrist_jont", "right_wrist_jont"} <= remaining.keys()
    assert "right_wrist_joint" not in remaining


def test_robot_is_selected_by_the_name_of_the_task_robot(tmp_path):
    from tests.fixtures.h2r import write_task

    config = OmegaConf.to_container(OmegaConf.load(ROBOT_CONFIG), resolve=True)
    with pytest.raises(ValueError, match="Set robot.source.task"):
        resolve_robot({**config, "source": {"task": None}})
    # The fixture's robot package is a hand model named "toy_hand".
    task = write_task(tmp_path / "task")
    with pytest.raises(ValueError, match="does not describe the task robot 'toy_hand'"):
        resolve_robot({**config, "source": {"task": str(task)}})
    with pytest.raises(ValueError, match="changed since the reference was built"):
        resolve_robot({**config, "source": {"task": str(task), "robot_id": "another"}})
