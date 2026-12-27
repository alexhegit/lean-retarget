"""Action-stage configuration, persistence and physics input boundaries."""

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from tests.action_retarget import scenes
from tests.artifacts.test_physics_retarget_artifact import _product, _reference_artifact

import leanretarget.action_retarget as action_retarget
from leanretarget.action_retarget.layout import Layout, dof_coefficients
from leanretarget.action_retarget.methods.ilqr.options import ILQROptions
from leanretarget.action_retarget.methods.ilqr.planner import ILQRPlanner
from leanretarget.artifacts.action_retarget import (
    ActionRetargetArtifactWriter,
    load_action_retarget_artifact,
)
from leanretarget.artifacts.physics_retarget import (
    PhysicsRetargetArtifactWriter,
    load_physics_retarget_artifact,
)
from leanretarget.artifacts.robot_kinematic_reference import load_robot_kinematic_reference_artifact
from leanretarget.artifacts.store import materialize_artifact_lineage
from leanretarget.contracts.action_retarget import ActionRetargetProduct

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "conf"
needs_native = pytest.mark.skipif(shutil.which("g++") is None, reason="native library needs g++")


def test_factory_rejects_impossible_configurations_up_front(tmp_path):
    problem = scenes.make_problem(tmp_path, 4)
    with pytest.raises(ValueError, match="must be ilqr"):
        action_retarget.build_method({**scenes.METHOD, "name": "unknown"}, problem)
    with pytest.raises(ValueError, match="hand or finger"):
        ILQROptions(backward_blocks="joint")


@needs_native
def test_factory_builds_from_hydra_config(tmp_path):
    with initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base="1.3"):
        config = compose(config_name="base", overrides=["+stage=action"])
    planner = action_retarget.build_method(config.action.method, scenes.make_problem(tmp_path, 4))
    assert isinstance(planner, ILQRPlanner)
    assert planner.acceleration.weight == config.action.method.control_acceleration_weight


def test_derivatives_need_one_unit_gear_position_actuator_per_joint():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><option integrator="implicitfast"/><worldbody><body><joint name="j"/>'
        '<geom size=".1"/></body></worldbody>'
        '<actuator><position joint="j" gear="2"/></actuator></mujoco>'
    )
    with pytest.raises(ValueError, match="unit-gear scalar position actuators"):
        dof_coefficients(model, Layout(model))


def action_fixture(root):
    source = _reference_artifact(root)
    loaded = load_robot_kinematic_reference_artifact(source)
    fingerprint = json.loads((source / "manifest.json").read_text())["artifact_fingerprint"]
    arrays = dict(
        state_timestamps=np.array([0.0, 0.1, 0.2]),
        control_timestamps=np.array([0.0, 0.1]),
        controls=np.array([[0.2], [0.3]]),
        action_names=np.array(["joint"]),
        action_units=np.array(["rad"]),
        action_ranges=np.array([[-1.0, 1.0]]),
        qpos=np.zeros((3, 1)),
        qvel=np.zeros((3, 1)),
        robot_joint_names=np.array(["joint"]),
        control_mode=np.array("position"),
        control_interpolation=np.array("zero_order_hold"),
        control_dt_s=np.array(0.1),
        sim_dt_s=np.array(0.05),
        object_timestamps=np.arange(5) * 0.05,
        object_part_names=np.array(["object"]),
        object_part_pose=np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (5, 1, 1)),
    )
    component = loaded.reference.components["right_hand"]
    instance, obj = next(iter(loaded.reference.objects.items()))
    arrays.update(
        reference_source_timestamps=loaded.reference.timestamps.copy(),
        reference_time_scaling_mode=np.array("none"),
        reference_robot_joint_names=np.array(component.joint_names),
        reference_robot_joint_units=np.array(component.joint_units),
        reference_robot_q=component.q.copy(),
        reference_robot_dq=component.dq.copy(),
        reference_object_instance_id=np.array(instance),
        reference_object_asset_id=np.array(obj.asset_id),
        reference_object_joint_names=np.array(obj.joint_names, dtype=str),
        reference_object_joint_units=np.array([], dtype=str),
        reference_object_root_pose=obj.root_pose.copy(),
        reference_object_root_twist=np.zeros((3, 6)),
        reference_object_q=obj.q.copy(),
        reference_object_dq=np.zeros_like(obj.q),
    )
    # Older artifacts carry the former name of the method; they must still load.
    product = ActionRetargetProduct(
        loaded.reference.reference_id,
        fingerprint,
        loaded.reference.robot_id,
        loaded.reference.robot_asset_fingerprint,
        arrays,
        {},
        {
            "object_motion": "prescribed_mocap",
            "method": "ilqr_mpc",
            "options": {"iterations": 2},
            "scene_robot_asset_fingerprint": "scene-robot",
        },
    )
    return source, product


def test_action_roundtrip_parent_copy_and_physics_lineage(tmp_path):
    root = tmp_path / "store"
    source, product = action_fixture(root)
    writer = ActionRetargetArtifactWriter(root)
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "action_scene.xml").write_text("<mujoco/>")
    path = writer.write(product, source, scene_directory=scene)
    assert writer.write(product, source, scene_directory=scene) == path
    loaded = load_action_retarget_artifact(path)
    np.testing.assert_array_equal(loaded.product.arrays["controls"], product.arrays["controls"])
    assert loaded.product.diagnostics == product.diagnostics
    physics = PhysicsRetargetArtifactWriter(root).write(
        _product(source),
        source,
        action_artifact_path=path,
    )
    copied = materialize_artifact_lineage(physics, tmp_path / "other")
    result = load_physics_retarget_artifact(copied)
    assert result.source.path.is_relative_to(tmp_path / "other")
    manifest = json.loads((copied / "manifest.json").read_text())
    assert len(manifest["parents"]) == 2
    action_path = tmp_path / "other" / manifest["action_initialization"]["path"]
    assert load_action_retarget_artifact(action_path).source.path == result.source.path
    with pytest.raises(ValueError, match="source reference or robot asset mismatch"):
        writer.write(replace(product, robot_id="different"), source, scene_directory=scene)
    with (path / "action_retarget.npz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_action_retarget_artifact(path)


def test_action_rejects_obsolete_schema(tmp_path):
    source, product = action_fixture(tmp_path / "store")
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "action_scene.xml").write_text("<mujoco/>")
    path = ActionRetargetArtifactWriter(tmp_path / "store").write(
        product, source, scene_directory=scene
    )
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifact_schema_version"] = "1"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported action retarget artifact"):
        load_action_retarget_artifact(path)


def _hand_components(robot, sides):
    """Reference components named like the profile: six wrist joints, then the fingers."""
    wrist = ("x_joint", "y_joint", "z_joint", "roll_joint", "pitch_joint", "yaw_joint")
    components = {}
    for side in sides:
        groups = robot.components[f"{side}_hand"].finger_joint_groups
        fingers = [name for group in groups.values() for name in group]
        components[f"{side}_hand"] = SimpleNamespace(
            joint_names=[f"{side}_{name}" for name in wrist] + fingers,
            joint_units=["m"] * 3 + ["rad"] * (3 + len(fingers)),
        )
    return components


def test_action_normalization_reads_current_robot():
    from leanretarget.commands.action import action_normalization

    saved = {"joint_scale": {"default_by_unit": {"rad": 0.9}}}
    reference = SimpleNamespace(
        robot_id="vw_free_sharpa_wave",
        provenance=SimpleNamespace(configuration={"robot_configuration": {"normalization": saved}}),
    )
    with pytest.raises(ValueError, match="set robot=<robot ID>"):
        action_normalization(OmegaConf.create({}), reference)
    with initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base="1.3"):
        config = compose(
            config_name="base",
            overrides=[
                "+stage=action",
                "robot=vw_free_sharpa_wave",
                "+robot.joint_scales.action_retarget_acceleration.joint_overrides.left_yaw_joint=0.25",
                "robot.joint_scales.rl_target_acceleration.fingers=0.4",
            ],
        )
    reference.components = _hand_components(config.robot, ("left", "right"))
    selected = action_normalization(config, reference)
    spec = config.robot.joint_scales.action_retarget_acceleration
    assert selected["joint_scale"]["arm"] == spec.arm
    # Neither the saved scale nor the RL override reaches the action scale.
    assert selected["joint_scale"]["fingers"] == spec.fingers
    assert selected["joint_scale"]["joint_overrides"]["left_yaw_joint"] == 0.25
    reference.provenance.configuration = {}
    assert action_normalization(config, reference) == selected
    # A two-hand profile binds to a one-hand reference with the active side only.
    reference.components = _hand_components(config.robot, ("right",))
    with open_dict(config):
        overrides = config.robot.joint_scales.action_retarget_acceleration.joint_overrides
        overrides.right_yaw_joint = 0.35
    single = action_normalization(config, reference)["joint_scale"]["joint_overrides"]
    assert single == {"right_yaw_joint": 0.35}
    # An unknown name reaches validation even when the reference has only one hand.
    with open_dict(config):
        overrides.right_yaw_typo = overrides.pop("right_yaw_joint")
    for sides in (("right",), ("left",), ("left", "right")):
        reference.components = _hand_components(config.robot, sides)
        with pytest.raises(ValueError, match="unknown joint_scale joints.*right_yaw_typo"):
            action_normalization(config, reference)
    config.robot.name = "wrong_robot"
    with pytest.raises(ValueError, match="input reference robot"):
        action_normalization(config, reference)
