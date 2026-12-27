"""Task-spec loading and request provenance checks for TRACKING training jobs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

import leanretarget.physics_retarget.tracking.terms.observation as observation
from leanretarget.physics_retarget.tracking.algos.flashsac.deployment import policy_spec
from leanretarget.physics_retarget.tracking.task_spec import TASK_SPEC_SCHEMA, load_task_program
from leanretarget.physics_retarget.tracking.terms.control import (
    ActionScaleOptions,
    build_action_scale_contract,
)
from leanretarget.physics_retarget.tracking.terms.reset import LifecycleOptions
from leanretarget.physics_retarget.tracking.terms.reward import REWARD_WEIGHT_NAMES
from leanretarget.physics_retarget.tracking.training.results import request_provenance
from tests.fixtures.rl_tracking_config import rl_tracking_options

# The wide tier exercises every randomization mechanism (bias, lags, lift-gated pushes).
_DEFAULT_OPTIONS = rl_tracking_options("wide")


@pytest.mark.parametrize("limited", [False, True])
def test_policy_action_semantics_excludes_observation_contract(tmp_path, limited) -> None:
    """Action semantics include physical target limits, without observation metadata."""
    scene = tmp_path / "scene.xml"
    scene.write_text(f"""<mujoco>
      <worldbody>
        <body><joint name="left_joint"/><geom size="0.01"/></body>
        <body><joint name="right_joint"/><geom size="0.01"/></body>
      </worldbody>
      <actuator>
        <position joint="left_joint" ctrllimited="{str(limited).lower()}" ctrlrange="-1 1"/>
        <position joint="right_joint" ctrllimited="{str(limited).lower()}" ctrlrange="-1 1"/>
      </actuator>
    </mujoco>""")
    program = SimpleNamespace(
        scene_xml=scene, has_action_reference=False, action_names=("left_joint", "right_joint"),
        action_contract={"control_mode": "joint_position_residual"},
        observation_contract={"layout": {"obs": {"width": 273}, "critic": {"width": 343}}},
    )
    policy = policy_spec(program, {"obs_normalization": False})

    assert policy.action_semantics == {
        "control_mode": "joint_position_residual",
        "task_clock": "reference_index",
        "actuator_ctrl_limited": limited,
    }


def _sha256(path: Path) -> str:
    """Return one regular-file digest for a synthetic protocol closure."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict[str, object]) -> None:
    """Write one deterministic synthetic JSON object."""
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _source(job: Path) -> dict[str, object]:
    """Return the source identities a training run records for this job."""
    manifest = json.loads((job / "scene/scene_manifest.json").read_text())
    spec_path = job / "task_spec.json"
    provenance = request_provenance(
        manifest, json.loads(spec_path.read_text()), load_task_program(spec_path)
    )
    return provenance["source"]


def _job(tmp_path: Path) -> Path:
    """Create a small arm-hand job whose source and scene representations agree."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    scene = tmp_path / "scene"
    scene.mkdir()
    scene_xml = scene / "scene.xml"
    scene_xml.write_text("<mujoco model='synthetic'/>", encoding="utf-8")
    digest = "a" * 64
    manifest = {
        "schema_version": "leanretarget.rl_tracking_scene.v1",
        "mode": "Explore",
        "inputs": {
            "robot_asset": {
                "robot_id": "vw_free_sharpa_wave",
                "aggregate_fingerprint": digest,
                "reference_representation_id": "mjcf",
                "reference_representation_fingerprint": digest,
                "scene_representation_id": "mjcf",
                "scene_representation_fingerprint": digest,
                "scene_dependency_closure_fingerprint": digest,
            }
        },
        "reference_bundle": {
            "robot_components": {
                "left": {"joint_names": ["left_joint"], "joint_units": ["rad"]},
                "right": {"joint_names": ["right_joint"], "joint_units": ["rad"]},
            }
        },
        "source_window": {"start_s": 0.0, "end_s": 1.0, "frame_count": 2},
        "object_bindings": {"instance_id": "box", "joints": {}},
        "representation_transition": {"status": "not_needed_same_representation"},
        "files": {"scene.xml": {"sha256": _sha256(scene_xml)}},
    }
    _write_json(scene / "scene_manifest.json", manifest)
    np.savez_compressed(
        tmp_path / "task_arrays.npz",
        timestamps=np.asarray([0.0, 1.0 / 30.0]),
        robot_q=np.asarray([[0.0, 0.2], [0.1, 0.3]]),
        robot_dq=np.asarray([[0.0, 0.0], [3.0, 3.0]]),
        object_root_pose=np.asarray([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]] * 2, dtype=np.float64),
        object_root_twist=np.zeros((2, 6)),
        object_q=np.zeros((2, 0)),
        object_dq=np.zeros((2, 0)),
        wrist_target_pose=np.tile([0, 0, 0, 1, 0, 0, 0], (2, 1)),
        tracking_base_local_positions=np.zeros((0, 3)),
        tracking_base_world_positions=np.zeros((2, 0, 3)),
        tracking_base_world_quaternions=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
    )
    scales, action_contract = build_action_scale_contract(
        ("left_joint", "right_joint"), ("rad", "rad"), (),
        ActionScaleOptions(joint_scales={"left_joint": 0.05, "right_joint": 0.05}),
    )
    task_spec = {
        "schema_version": TASK_SPEC_SCHEMA,
        "lifecycle": LifecycleOptions().to_mapping(),
        "domain_randomization": OmegaConf.to_container(
            _DEFAULT_OPTIONS.domain_randomization, resolve=True
        ),
        "scene": {
            "scene_xml": "scene/scene.xml",
            "scene_manifest": "scene/scene_manifest.json",
            "initial_keyframe": "reference_initial",
        },
        "clock": {
            "sim_dt": 1.0 / 120.0,
            "task_fps": 30.0,
            "frame_count": 2,
            "max_episode_steps": 2,
            "timestamps_key": "timestamps",
        },
        "control": {**action_contract, "joint_scale_vector": scales.tolist()},
        "environment": {"control_decimation": 4, "episode_seconds": 9.0},
        "observation": {
            "robot_profile": "synthetic_arm_hand",
            "arm_hand": True,
            "layout": observation.observation_layout(
                arm_count=1,
                hand_joint_count=1,
                fingertip_count=1, object_joint_count=0,
            ),
            "robot_joint_order": ["left_joint", "right_joint"],
            "robot_joint_units": ["rad", "rad"],
            "joint_groups": {"wrist": ["left_joint"], "hand": ["right_joint"]},
            "fingertip_bodies": ["tip"],
            "components": [
                {
                    "component_name": "right",
                    "hand_side": "right",
                    "wrist_frame": {
                        "tracking_body": "wrist",
                        "tracking_pose": {"xyz": [0, 0, 0], "wxyz": [1, 0, 0, 0]},
                    },
                    "fingertip_bodies": ["tip"],
                }
            ],
            "wrist_target": "robot_wrist_reference",
            "object_history_length": 2,
            "robot_history_length": 2,
            "reference_future_length": 1,
            "action_history_length": 1,
            "object_joint_count": 0,
            "shared_terms": list(observation.DEFAULT_SHARED_TERMS),
            "actor_terms": [],
            "actor_action_history": "target_history",
            "critic_action_history": "target_history",
            "critic_privileged_terms": [],
            "noise": {
                "enabled": False,
                "object_pos_scale_m": 0.0,
                "object_joint_scale_rad": 0.0,
                "object_orientation_scale_rad": 0.0,
                "robot_joint_pos_noise_scale": [0.0, 0.0],
            },
            "bias": {
                "enabled": False, "schedule": "reset",
                **dict.fromkeys(observation.BIAS_SCALAR_FIELDS, 0.0),
                "robot_joint_half_range_rad": [0.0, 0.0],
            },
            "lag": {
                "enabled": False,
                "range_steps": [0.0, 2.0],
                "groups": ["object", "wrist", "hand"],
            },
            "phase": "timesteps_in_current_demo_over_current_demo_length",
            "action_semantics": "executed_joint_position_target",
            "action_base": "reference_robot_q",
            "normalization": {"actor": "empirical", "critic": "empirical"},
        },
        "termination": {"root_drop_limit_m": 0.2},
        "reward": dict.fromkeys(REWARD_WEIGHT_NAMES, 0.0),
        "robot": {
            "joint_names": ["left_joint", "right_joint"],
            "q_key": "robot_q",
            "dq_key": "robot_dq",
            "wrist_body_names": ["wrist"],
            "wrist_local_pose": {"right": {"xyz": [0, 0, 0], "wxyz": [1, 0, 0, 0]}},
            "fixed_root_pose": [0, 0, 0, 1, 0, 0, 0],
        },
        "target_object": {
            "instance_id": "box",
            "wrist_target_pose_key": "wrist_target_pose",
            "root_body": "box_base",
            "root_joint": "box_root",
            "joint_names": [],
            "root_pose_key": "object_root_pose",
            "root_twist_key": "object_root_twist",
            "q_key": "object_q",
            "dq_key": "object_dq",
            # The default recipe gates pushes on lift; this scene has no static support.
            "support_sensor_names": [[]],
            "tracking_parts": {
                "base": {
                    "body_name": "box_base",
                    "point_names": [],
                    "local_positions_key": "tracking_base_local_positions",
                    "world_positions_key": "tracking_base_world_positions",
                    "world_quaternions_key": "tracking_base_world_quaternions",
                }
            },
        },
        "arrays_file": "task_arrays.npz",
    }
    _write_json(tmp_path / "task_spec.json", task_spec)
    return tmp_path


def test_task_load_rejects_a_rescaled_clock(tmp_path):
    spec_path = _job(tmp_path) / "task_spec.json"
    spec = json.loads(spec_path.read_text())
    spec["clock"]["time_scaling_mode"] = "none"  # As saved before the option was removed.
    spec_path.write_text(json.dumps(spec))
    load_task_program(spec_path)
    spec["clock"]["time_scaling_mode"] = "upstream_episode"
    spec_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="rescaled clock"):
        load_task_program(spec_path)


def test_task_load_preserves_configured_reward_defaults(tmp_path, native_reward_weights):
    from dataclasses import asdict

    from leanretarget.physics_retarget.tracking.method_options import (
        reward_contract_from_options,
    )

    job = _job(tmp_path)
    spec_path = job / "task_spec.json"
    spec = json.loads(spec_path.read_text())
    reward = OmegaConf.to_container(_DEFAULT_OPTIONS.task.reward, resolve=True)
    spec["reward"] = reward_contract_from_options(reward)
    spec["observation"]["joint_target_scales"] = [0.5, 0.5]
    _write_json(spec_path, spec)
    program = load_task_program(spec_path)
    assert program.reward_scales == native_reward_weights
    assert asdict(program.reward_parameters) == spec["reward"]["parameters"]
    terms = reward["terms"]
    assert program.reward_extensions.object_joint_weight == terms["object_joint"]["weight"]
    assert (
        program.reward_extensions.object_orientation_weight
        == terms["object_orientation"]["weight"]
    )
    # Every robot keeps the wrist terms, whatever its arm joints are.
    position = terms["hand_tracking"]["position"]["exp"]
    velocity = terms["hand_tracking"]["velocity"]
    assert {term.name: term.weight for term in program.reward_extensions.hand_tracking} == {
        **{f"hand_position_exp_{name}": term["weight"] for name, term in position.items()},
        **{f"hand_velocity_{name}": term["weight"] for name, term in velocity.items()},
    }
    # Only an enabled acceleration reward requires normalization at task load.
    del spec["observation"]["joint_target_scales"]
    _write_json(spec_path, spec)
    with pytest.raises(ValueError, match="joint target acceleration requires"):
        load_task_program(spec_path)
    spec["reward"]["joint_target_acceleration"] = {"relative": 0.0, "absolute": 0.0}
    _write_json(spec_path, spec)
    assert (
        load_task_program(spec_path).reward_scales["constant_baseline"]
        == reward["constant_baseline"]
    )
    spec["observation"]["critic_privileged_terms"] = ["joint_target_history"]
    spec["observation"]["layout"] = observation.layout_from_contract(spec["observation"])
    _write_json(spec_path, spec)
    with pytest.raises(ValueError, match="observation target history requires"):
        load_task_program(spec_path)


def test_provenance_preserves_task_action_order_separate_from_component_groups(tmp_path):
    """Verify task actuator order need not match the reference component-map order."""
    job = _job(tmp_path)
    spec_path = job / "task_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    order = ["right_joint", "left_joint"]
    spec["robot"]["joint_names"] = order
    spec["observation"]["robot_joint_order"] = order
    spec["control"]["joint_order"] = order
    spec["control"]["action_names"] = order
    _write_json(spec_path, spec)

    source = _source(job)
    assert source["component_joint_names"] == {
        "left": ["left_joint"],
        "right": ["right_joint"],
    }
    assert source["action_names"] == ["right_joint", "left_joint"]


def test_provenance_restores_source_object_names_in_task_order(tmp_path: Path) -> None:
    """Keep simulator names in the task and semantic joint order in the controller."""
    job = _job(tmp_path)
    manifest_path = job / "scene" / "scene_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["object_bindings"]["joints"] = {
        "hinge_a": "object_joint_hinge_a",
        "hinge_b": "object_joint_hinge_b",
    }
    _write_json(manifest_path, manifest)
    spec_path = job / "task_spec.json"
    spec = json.loads(spec_path.read_text())
    scene_names = ["object_joint_hinge_b", "object_joint_hinge_a"]
    spec["target_object"]["joint_names"] = scene_names
    spec["observation"]["object_joint_count"] = len(scene_names)
    spec["observation"]["layout"] = observation.layout_from_contract(spec["observation"])
    _write_json(spec_path, spec)
    arrays_path = job / "task_arrays.npz"
    with np.load(arrays_path) as archive:
        arrays = dict(archive)
    arrays["object_q"] = np.asarray([[0.2, 0.1], [0.4, 0.3]])
    arrays["object_dq"] = np.zeros((2, 2))
    np.savez_compressed(arrays_path, **arrays)

    assert _source(job)["object_joint_names"] == {"box": ["hinge_b", "hinge_a"]}
    program = load_task_program(spec_path)
    assert program.object_joint_names == tuple(scene_names)
    np.testing.assert_array_equal(program.object_q, arrays["object_q"])


def test_saved_configurations_may_carry_the_removed_gravity_curriculum():
    from leanretarget.physics_retarget.tracking.method_options import (
        tracking_options_from_mapping,
    )

    options = OmegaConf.to_container(_DEFAULT_OPTIONS, resolve=True)
    saved = {**options, "curriculum": {**options["curriculum"], "gravity": {"enabled": True}}}
    assert (
        tracking_options_from_mapping(saved).profile
        == tracking_options_from_mapping(options).profile
    )


def test_task_specs_of_another_version_are_rejected(tmp_path):
    spec_path = _job(tmp_path) / "task_spec.json"
    spec = json.loads(spec_path.read_text())
    spec["schema_version"] = "leanretarget.rl_tracking_task_spec.v4"
    spec_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="unsupported TRACKING UniLab task-spec schema"):
        load_task_program(spec_path)


def test_lift_gate_requires_support_sensors_only_when_enabled(tmp_path):
    job = _job(tmp_path)
    spec_path = job / "task_spec.json"
    spec = json.loads(spec_path.read_text())
    del spec["target_object"]["support_sensor_names"]
    spec_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="requires target_object support sensors"):
        load_task_program(spec_path)
    spec["domain_randomization"]["object_force"]["only_when_lifted"] = False
    spec_path.write_text(json.dumps(spec))
    assert load_task_program(spec_path).object_support_sensor_names == ()
    spec["target_object"]["support_sensor_names"] = [["object_0_support_table"]]
    spec_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="only for lift-gated"):
        load_task_program(spec_path)
