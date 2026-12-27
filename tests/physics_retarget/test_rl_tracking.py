"""The RL tracking method: its options, its contract with the reference, and checkpoint playback."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from leanretarget.physics_retarget.rl_tracking import RLTracking
from tests.fixtures.rl_tracking_config import resolved_options

_SETTINGS = resolved_options("stage/rl_train/simulator=mujoco")


def _options() -> dict:
    """The composed options, free to change."""
    return copy.deepcopy(_SETTINGS)


def _bind_arm_hand_fixture(options, monkeypatch, *, left_hand=False):
    """Bind a robot with two joints per hand for method tests without external robot assets."""
    from leanretarget.kinematic_retarget import robot_assets

    components = {
        f"{side}_hand": dict(
            hand_side=side, joint_names=[f"{prefix}arm", f"{prefix}finger"],
            joint_units=["rad", "rad"], landmark_sites={"thumb_tip": f"{prefix}tip"},
        )
        for side, prefix in (("right", ""), *((("left", "left_"),) if left_hand else ()))
    }
    joints = [name for component in components.values() for name in component["joint_names"]]
    options["robot"]["robot_contract"] = {
        "name": options["robot"]["robot_id"],
        "components": components,
        "representations": {"mjcf": {"semantics": {
            "joint_names": joints,
            "joint_groups": {
                component["hand_side"]: {
                    "arm": component["joint_names"][:1], "hand": component["joint_names"][1:],
                }
                for component in components.values()
            },
            "rl_wrist_pose": {
                name: {
                    "tracking_body": f"{name}_wrist",
                    "tracking_pose": {"xyz": [0, 0, 0], "wxyz": [1, 0, 0, 0]},
                }
                for name in components
            },
        }}},
        "normalization": {"joint_scale": {"default_by_unit": {"rad": 0.5}}},
    }
    options["robot"]["joint_scales"] = {"arm": 0.1, "finger": 0.2}
    monkeypatch.setattr(
        robot_assets, "build_configured_robot_asset",
        lambda robot: SimpleNamespace(
            components={name: SimpleNamespace(**item) for name, item in components.items()}
        ),
    )


def test_observation_lengths_and_privileged_terms_are_method_owned(monkeypatch) -> None:
    options = _options()
    options["task"]["observation"].update(
        object_history_length=3, robot_history_length=1, reference_future_length=2,
        action_history_length=2,
        critic_privileged_terms=["fingertips_pos", "hand_joint_vel", "joint_target_history"],
    )
    _bind_arm_hand_fixture(options, monkeypatch)
    contract = RLTracking.from_mapping(options).observation_contract
    # 30 object + 2 robot + 24 reference + 2 base + 4 action + 1 phase.
    assert contract["layout"]["obs"]["width"] == 63
    assert contract["layout"]["critic"]["width"] == 63 + 3 + 1 + 5
    assert contract["layout"]["obs"]["terms"][-1]["name"] == "phase"


def test_action_base_source_is_explicit_and_gates_the_action_input(monkeypatch) -> None:
    from leanretarget.physics_retarget.tracking.scene import materialize_scene_job

    options = _options()
    _bind_arm_hand_fixture(options, monkeypatch)
    method = RLTracking.from_mapping(options)
    assert method.observation_contract["action_base"] == "action_reference_controls"
    scene = dict(
        reference_path=Path("unused"), scene_physics={}, simulator="mujoco",
        action_scale_options=method.action_scale_options,
        observation_contract=method.observation_contract,
    )
    with pytest.raises(ValueError, match="requires an action_retarget input"):
        materialize_scene_job(**scene, action_reference=None)

    options["task"]["observation"]["action_base"] = "kinematic_reference"
    assert RLTracking.from_mapping(options).observation_contract["action_base"] == (
        "reference_robot_q"
    )
    options["task"]["observation"]["action_base"] = "reference_robot_q"
    with pytest.raises(ValueError, match="action_reference or kinematic_reference"):
        RLTracking.from_mapping(options)


@pytest.mark.parametrize(
    "privileged,expected_history",
    [([], False), (["joint_target_history"], True)],
)
def test_disabling_acceleration_preserves_observation_history(
    monkeypatch, privileged, expected_history,
):
    options = _options()
    _bind_arm_hand_fixture(options, monkeypatch)
    options["task"]["reward"]["terms"]["joint_target_acceleration"]["absolute"] = 0.0
    options["task"]["observation"]["critic_privileged_terms"] = privileged
    contract = RLTracking.from_mapping(options).observation_contract
    assert ("joint_target_scales" in contract) is expected_history
    if expected_history:
        assert contract["joint_target_scales"] == [0.5, 0.5]


def test_unknown_options_are_rejected() -> None:
    with pytest.raises(ValueError, match="rl_train fields mismatch"):
        RLTracking.from_mapping({**_options(), "unexpected": True})


def test_the_reference_must_name_the_configured_robot() -> None:
    method = RLTracking.from_mapping(_options())
    request = SimpleNamespace(
        source=SimpleNamespace(reference=SimpleNamespace(robot_id="another_robot"))
    )
    with pytest.raises(ValueError, match="does not match the input reference robot_id"):
        method.retarget_managed(request)


def test_saved_options_without_a_contact_sensor_block_keep_the_refresh_off() -> None:
    options = _options()
    environment = options["task"]["environment"]
    environment["contact_sensor"] = {"extra_forward": True}
    assert RLTracking.from_mapping(options).contact_sensor_extra_forward is True
    del environment["contact_sensor"]
    assert RLTracking.from_mapping(options).contact_sensor_extra_forward is False


def test_checkpoint_play_options_come_from_the_recording_settings(tmp_path: Path) -> None:
    from leanretarget.physics_retarget.rl_tracking import _checkpoint_play_options

    recording = _options()["recording"]["checkpoint_play"]
    play = _checkpoint_play_options(recording, tmp_path)
    assert play.video_path == str(tmp_path / "tracking_checkpoint_play.mp4")
    play = _checkpoint_play_options({
        **recording, "steps": 12, "video": False,
        "viser": {"enabled": True, "host": "0.0.0.0", "port": 9001},
    }, tmp_path)
    assert (play.steps, play.video, play.viser, play.viser_host, play.viser_port) == (
        12, False, True, "0.0.0.0", 9001,
    )


def test_checkpoint_play_selects_a_checkpoint_of_the_training_run(tmp_path: Path) -> None:
    """null keeps the artifact checkpoint; N names model_N.pt in the run's log_dir."""
    from leanretarget.physics_retarget.rl_tracking import _selected_checkpoint

    logs = tmp_path / "training_logs"
    logs.mkdir()
    (logs / "model_3000.pt").write_bytes(b"")
    controller = SimpleNamespace(
        checkpoint_path=tmp_path / "checkpoint.pth", trainer_configuration={"log_dir": str(logs)}
    )
    assert _selected_checkpoint(None, controller) == tmp_path / "checkpoint.pth"
    assert _selected_checkpoint(3000, controller) == (logs / "model_3000.pt").resolve()
    assert _selected_checkpoint(str(logs / "model_3000.pt"), controller) == (
        logs / "model_3000.pt"
    ).resolve()
    with pytest.raises(FileNotFoundError):
        _selected_checkpoint(4000, controller)


def test_checkpoint_play_uses_saved_recipe_and_backend_capacity(monkeypatch, tmp_path) -> None:
    """A changed launch recipe must not alter the checkpoint's physical task."""
    import leanretarget.physics_retarget.tracking.training.playback as playback
    from leanretarget import artifacts
    from leanretarget.contracts import PolicyController
    from leanretarget.fields import json_fingerprint
    from leanretarget.physics_retarget import rl_tracking as module

    saved_options = _options()
    _bind_arm_hand_fixture(saved_options, monkeypatch, left_hand=True)
    saved_options["task"]["environment"]["contact_sensor"]["extra_forward"] = True
    launch_options = copy.deepcopy(saved_options)
    launch_options["task"]["environment"]["contact_sensor"]["extra_forward"] = False
    launch_options["task"]["source_window"]["start_s"] = 1.0
    launch_options["robot"]["joint_scales"]["finger"] = 0.3
    launch_options["robot"]["robot_contract"]["normalization"] = {
        "joint_scale": {"default_by_unit": {"rad": 0.1}}
    }
    launch_options["recording"]["checkpoint_play"]["steps"] = 12
    launch_options["visuals"]["camera"]["distance"] = 0.8
    method = RLTracking.from_mapping(launch_options)
    saved_method = RLTracking.from_mapping(saved_options)
    trainer = {"device": "cuda:0"}
    saved_robot = {"name": "saved_robot", "contact_mapping": {"components": {}}}
    controller = PolicyController(
        checkpoint_path=tmp_path / "checkpoint.pth",
        checkpoint_sha256="a" * 64,
        policy=SimpleNamespace(action_semantics={}),
        compatibility=SimpleNamespace(robot_id=saved_method.observation_contract["robot_profile"]),
        trainer_configuration=trainer,
        trainer_fingerprint=json_fingerprint(trainer),
        execution_metadata={"sim_backend": "mjwarp"},
    )
    demo = SimpleNamespace(hands={"right": None})  # The task leaves the left hand unused.
    loaded = SimpleNamespace(
        source_path=tmp_path / "reference",
        source=SimpleNamespace(source=SimpleNamespace(postprocessed=SimpleNamespace(demo=demo))),
        product=SimpleNamespace(
            controller=controller,
            provenance=SimpleNamespace(configuration={
                "composed": {"scene_physics": {"simulator": "mjwarp"}, "robot": saved_robot},
                "physics_retarget": saved_options,
                "retarget_backend": {
                    "sim_backend": "mjwarp", "device": "cuda:0",
                    "mjwarp_nconmax": 256, "mjwarp_njmax": 1024,
                },
            }),
        ),
    )
    monkeypatch.setattr(artifacts, "load_physics_retarget_artifact", lambda _: loaded)
    captured = {}
    cleaned = []

    def materialize(**kwargs):
        captured["scene"] = kwargs
        return SimpleNamespace(
            task_spec_path=tmp_path / "task_spec.json", cleanup=lambda: cleaned.append(True)
        )

    def play(**kwargs):
        captured["play"] = kwargs
        return {"status": "passed"}

    monkeypatch.setattr(module, "materialize_scene_job", materialize)
    monkeypatch.setattr(playback, "play_checkpoint", play)
    missing_options = copy.deepcopy(launch_options)
    missing_options["recording"]["checkpoint_play"]["checkpoint"] = str(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        RLTracking.from_mapping(missing_options).play_checkpoint(
            product_path=tmp_path / "product", run_dir=tmp_path, device="cuda:1"
        )
    assert "scene" not in captured

    assert method.play_checkpoint(
        product_path=tmp_path / "product", run_dir=tmp_path, device="cuda:1"
    ) == {"status": "passed"}
    assert captured["scene"]["source_window"] == saved_method.source_window
    assert captured["scene"]["contact_sensor_extra_forward"] is True
    assert captured["scene"]["contact_robot_configuration"] == saved_robot
    assert captured["scene"]["scene_physics"] == {"simulator": "mjwarp"}
    assert captured["scene"]["simulator"] == "mjwarp"
    assert captured["scene"]["action_reference"] is None
    assert captured["scene"]["action_scale_options"] == saved_method.action_scale_options
    # The saved run's target scales, not the current launch's.
    assert method.observation_contract["joint_target_scales"] == [0.1] * 4
    assert captured["scene"]["observation_contract"]["joint_target_scales"] == [0.5, 0.5]
    # As in training, only the joints of the hands that the task uses.
    assert captured["scene"]["observation_contract"]["robot_joint_order"] == ["arm", "finger"]
    assert captured["scene"]["reference_path"] == loaded.source_path
    assert captured["play"]["mjwarp_nconmax"] == 256
    assert captured["play"]["mjwarp_njmax"] == 1024
    assert captured["play"]["sim_backend"] == "mjwarp"
    assert captured["play"]["device"] == "cuda:1"
    assert captured["play"]["options"].steps == 12
    assert captured["play"]["camera"]["distance"] == 0.8
    assert cleaned == [True]


def _field_paths(value: object, prefix: str = "") -> set[str]:
    """Dotted paths of every leaf field in a nested mapping."""
    if not isinstance(value, dict):
        return {prefix}
    return {path for key, item in value.items() for path in _field_paths(item, f"{prefix}{key}.")}


def test_domain_randomization_tiers_share_fields_and_validate():
    from leanretarget.physics_retarget.tracking.terms.randomization import (
        phase_six_contract_from_profile,
    )

    tiers = [
        resolved_options(f"stage/rl_train/domain_randomization={tier}")
        for tier in ("narrow", "wide")
    ]
    fields = [_field_paths(options["domain_randomization"]) for options in tiers]
    assert fields[0] == fields[1]
    for options in tiers:
        RLTracking.from_mapping(options)
        phase_six_contract_from_profile(options)
