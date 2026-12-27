"""Tests for the settings in conf/ as Hydra composes them."""

import math
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError
from tests.fixtures.rl_tracking_config import resolved_options

from leanretarget.runtime import register_hydra_resolvers

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPOSITORY_ROOT / "conf"
# Robots that can be trained; the others stop after the kinematic stage.
ROBOTS = sorted(
    path.stem for path in (CONFIG_ROOT / "robot").glob("*.yaml")
    if "rl_action_residual" in OmegaConf.load(path).joint_scales
)


def _compose(*overrides: str):
    register_hydra_resolvers()
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_ROOT)):
        return compose(config_name="base", overrides=list(overrides))


def test_every_stage_has_a_file_and_every_file_fills_its_own_settings() -> None:
    """The layout is the documentation: conf/README.md lists every stage and choice."""
    assert {path.name for path in CONFIG_ROOT.iterdir()} == {
        "README.md", "base.yaml", "robot", "stage", "view",
    }
    readme = (CONFIG_ROOT / "README.md").read_text(encoding="utf-8")
    stages = CONFIG_ROOT / "stage"
    for path in stages.glob("*.yaml"):
        assert f"(stage/{path.name})" in readme
    for path in stages.rglob("*.yaml"):
        folder = path.parent.relative_to(stages)
        key = "_global_" if folder == Path() else ".".join(folder.parts)
        key = f"{key}.method" if key in ("kinematic", "action") else key
        assert path.read_text(encoding="utf-8").startswith(f"# @package {key}\n"), path
        if len(folder.parts) == 2:
            assert f"`{folder.parts[1]}`" in readme


def test_every_stage_writes_to_the_store_of_its_own_run() -> None:
    for path in (CONFIG_ROOT / "stage").glob("*.yaml"):
        config = OmegaConf.to_container(_compose(f"+stage={path.stem}"), resolve=False)
        assert config["artifact"] == {"root": "${hydra:runtime.output_dir}/artifacts"}, path


def test_the_task_comes_from_the_environment_unless_it_is_set(monkeypatch) -> None:
    monkeypatch.delenv("LEANRETARGET_H2R_TASK", raising=False)
    assert _compose("+stage=import")["import"].task is None
    monkeypatch.setenv("LEANRETARGET_H2R_TASK", "/environment/task")
    assert _compose("+stage=import")["import"].task == "/environment/task"
    assert _compose("+stage=import", "import.task=/other")["import"].task == "/other"


def test_a_command_can_print_its_configuration() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "leanretarget", "import", "--cfg", "job"],
        cwd=REPOSITORY_ROOT, check=False, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "command: import" in completed.stdout


def test_tracking_reward_defaults_match_runtime() -> None:
    """A saved contract without a field falls back to the values in conf/."""
    from dataclasses import asdict

    from leanretarget.physics_retarget.tracking.method_options import reward_contract_from_options
    from leanretarget.physics_retarget.tracking.terms.reward import (
        RewardParameters,
        reward_extensions_from_mapping,
    )

    reward = resolved_options()["task"]["reward"]
    contract = reward_contract_from_options(reward)
    assert contract["parameters"] == asdict(RewardParameters())
    defaults = reward_extensions_from_mapping({})
    for name in ("object_joint", "object_orientation"):
        assert getattr(defaults, f"{name}_scale_rad") == reward["terms"][name]["scale_rad"]


def test_grouped_settings_are_stored_as_the_terms_that_controllers_carry() -> None:
    """The groups in conf/ may change; the names in a stored controller may not."""
    group, failure = "rl_train.task.reward", "rl_train.task.termination"
    options = resolved_options(
        f"{group}.object_tracking.position.joint.scale_deg=90",
        f"{group}.object_tracking.velocity.angular.weight=0.7",
        f"{group}.contact.event.weight=0.6",
        f"{group}.regularization.joint_target_acceleration.relative=0.5",
        f"{failure}.object_tracking.position.threshold_m=0.07",
        f"{failure}.hand_tracking.wrist_position.enabled=false",
        "rl_train.domain_randomization.object_push.duration_steps=3",
        "rl_train.domain_randomization.object_continuous_disturbance.linear_acceleration.std_g=0.1",
    )
    task, randomization = options["task"], options["domain_randomization"]
    reward, termination = task["reward"], task["termination"]
    assert set(reward) == {"failure_penalty", "constant_baseline", "terms"}
    terms = reward["terms"]
    assert set(terms) == {
        "object_keypoint", "object_orientation", "object_joint", "object_linear_velocity",
        "object_angular_velocity", "hand_tracking", "contact_event", "contact_distance",
        "contact_flashchord", "joint_target_acceleration", "action_l2", "action_out_of_bounds",
    }
    assert terms["object_joint"]["scale_rad"] == math.pi / 2
    assert terms["object_angular_velocity"]["weight"] == 0.7
    assert terms["contact_event"]["weight"] == 0.6
    assert terms["joint_target_acceleration"]["relative"] == 0.5
    assert set(termination) == {
        "object_position", "object_orientation", "object_joint", "fingertip_position",
        "wrist_position", "wrist_orientation", "table_contact",
    }
    assert termination["object_position"]["threshold_m"] == 0.07
    assert termination["wrist_position"]["enabled"] is False
    assert randomization["object_force"]["duration_steps"] == 3
    assert randomization["object_disturbance"]["linear_acceleration_std_m_s2"] == pytest.approx(
        0.981
    )


@pytest.mark.parametrize("robot", ROBOTS)
def test_one_robot_selection_supplies_every_stage(robot: str) -> None:
    """Action planning, RL and playback share the clock and the joint scales of the robot."""
    action = _compose("+stage=action", f"robot={robot}")
    rl = _compose("+stage=rl_train", f"robot={robot}")
    view = _compose("+view=policy", f"robot={robot}")
    assert action.robot.name == rl.robot.contact_mapping.robot == robot

    task = rl.rl_train.task
    assert action.action.control_dt_s == 1 / task.reference.task_fps
    assert action.action.sim_dt_s == task.environment.sim_dt_s == 1 / rl.robot.sim_hz
    assert task.environment.control_decimation == rl.robot.sim_hz / task.reference.task_fps

    scales = action.robot.joint_scales.rl_action_residual
    assert rl.rl_train.robot == view.rl_train.robot == {"robot_id": robot, "joint_scales": scales}


def test_the_simulation_clock_must_fit_the_control_steps() -> None:
    config = _compose("+stage=rl_train")
    environment = config.rl_train.task.environment
    config.robot.sim_hz = 300
    assert environment.sim_dt_s == 1 / 300 and environment.control_decimation == 10
    config.robot.sim_hz = 250
    with pytest.raises(InterpolationResolutionError, match="integer multiple"):
        _ = environment.control_decimation


def test_target_filters_switch_independently_and_the_robot_may_set_their_cutoffs() -> None:
    from leanretarget.physics_retarget.tracking.terms.control import ActionScaleOptions

    config = _compose(
        "+stage=rl_train", "+robot.rl_target_lpf.fingers_hz=3.0",
        "rl_train.task.control.target_lpf.fingers.enabled=true",
    )
    control = OmegaConf.to_container(config.rl_train.task.control, resolve=True)
    assert ActionScaleOptions.from_mapping(control).target_lpf_hz == {"fingers": 3.0}
