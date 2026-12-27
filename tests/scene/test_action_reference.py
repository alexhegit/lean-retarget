"""Action reuse checks the dynamics that participated in the saved solve."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from leanretarget.scene.action_reference import action_controls_for_scene

ROBOT_XML = """<body name="base"><body name="hand" gravcomp="1">
  <joint name="finger" range="-1 1" damping="0.1" frictionloss="0.02"/>
  <geom name="hand_geom" size="0.1" mass="1"/>
  <body name="tip" pos="0 0 0.1"><geom size="0.02" mass="0.01"/></body>
</body></body>"""
OBJECT_XML = """<body name="object_bottom"><freejoint/><geom size="0.1" mass="0.2"/>
  <body name="object_top" pos="0 0 0.1"><joint name="object_joint_hinge"/>
    <geom size="0.05" mass="0.1"/></body>
</body>"""
MOCAP_XML = """<body name="object_bottom" mocap="true"><geom size="0.1"/></body>
<body name="object_top" mocap="true"><geom size="0.05"/></body>"""


def scene_xml(objects, *, contact):
    return f"""<mujoco><compiler angle="radian"/>
      <option timestep="0.01"><flag contact="{contact}"/></option>
      <worldbody>{objects}{ROBOT_XML}</worldbody>
      <actuator><position name="servo" joint="finger" kp="10" kv="1"
        ctrllimited="true" ctrlrange="-1 1" forcelimited="true" forcerange="-2 2"/>
      </actuator></mujoco>"""


@pytest.fixture
def action_scene(tmp_path):
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "scene.xml").write_text(scene_xml(OBJECT_XML, contact="enable"))
    (scene / "action_scene.xml").write_text(scene_xml(MOCAP_XML, contact="disable"))
    (tmp_path / "manifest.json").write_text(json.dumps({"artifact_fingerprint": "source"}))
    times = np.array([0.0, 0.02, 0.04])
    product = SimpleNamespace(
        robot_id="robot",
        validate_source=Mock(), diagnostics={
            "scene_robot_asset_fingerprint": "robot-old",
            "object_motion": "prescribed_mocap", "collision_enabled": False,
        },
        arrays={
            "control_dt_s": 0.02, "sim_dt_s": 0.01, "state_timestamps": times,
            "reference_source_timestamps": times.copy(),
            "action_names": np.array(["servo"]), "action_units": np.array(["rad"]),
            "action_ranges": np.array([[-1.0, 1.0]]),
            "robot_joint_names": np.array(["finger"]),
            "object_part_names": np.array(["bottom", "top"]),
            "controls": np.array([[0.1], [0.2]]),
        },
    )
    bundle = SimpleNamespace(
        loaded_artifact=SimpleNamespace(path=tmp_path, reference=object()),
        robot_asset=SimpleNamespace(robot_id=product.robot_id, asset_fingerprint="robot-new"),
        object_asset=SimpleNamespace(
            root_part="bottom", parts={"bottom": None, "top": None}, joint_names=("hinge",),
        ),
        task_fps=50, task_timestamps=times,
        source_window=SimpleNamespace(requested_start_s=None, requested_end_s=None),
        mjcf_joint_order=("finger",),
    )
    bundle.objects = {"object": SimpleNamespace(asset=bundle.object_asset)}
    target = mujoco.MjModel.from_xml_path(str(scene / "scene.xml"))
    return SimpleNamespace(path=tmp_path, product=product), bundle, target


def test_contact_free_action_accepts_contact_object_and_asset_changes(action_scene):
    action, bundle, target = action_scene
    target.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    target.opt.impratio = 3
    target.geom_solref[:] = [0.06, 0.9]
    target.geom_solimp[:] = [0.8, 0.9, 0.01, 0.5, 2]
    target.geom_friction[:] = [3, 0.01, 0.001]
    target.geom_condim[:] = 4
    target.body("object_bottom").mass[:] *= 2
    target.body("object_top").inertia[:] *= 3
    dof = target.joint("object_joint_hinge").dofadr[0]
    target.dof_frictionloss[dof] = 0.03
    target.dof_damping[dof] = 0.005
    target.dof_armature[dof] = 0.01
    target.dof_solimp[dof] = [0.9999, 0.9999, 0.001, 0.5, 2]
    controls = action_controls_for_scene(action, bundle, target, 0.01)
    np.testing.assert_array_equal(controls, action.product.arrays["controls"])
    assert not np.shares_memory(controls, action.product.arrays["controls"])
    action.product.validate_source.assert_called_once_with(
        bundle.loaded_artifact.reference, "source",
    )
    assert target.dof_frictionloss[dof] == 0.03
    assert target.geom_solref[0, 0] == 0.06


def test_saved_action_window_uses_source_bounds_and_task_clock_controls(action_scene):
    action, bundle, target = action_scene
    source_times = 6.0 + np.arange(3) * 0.04
    action.product.arrays["reference_source_timestamps"] = source_times
    bundle.task_timestamps = bundle.task_timestamps[1:]
    bundle.source_window = SimpleNamespace(
        requested_start_s=source_times[1], requested_end_s=source_times[2],
    )
    controls = action_controls_for_scene(action, bundle, target, 0.01)
    np.testing.assert_array_equal(controls, action.product.arrays["controls"][1:])


@pytest.mark.parametrize("element,field", [
    ("dof", "frictionloss"), ("joint", "range"), ("actuator", "gainprm"), ("body", "gravcomp"),
    ("option", "gravity"),
])
def test_contact_free_action_rejects_robot_dynamics_changes(action_scene, element, field):
    action, bundle, target = action_scene
    if element == "dof":
        getattr(target, f"dof_{field}")[target.joint("finger").dofadr[0]] += 0.1
    elif element == "body":
        getattr(target, f"body_{field}")[target.body("hand").id] += 0.1
    elif element == "option":
        setattr(target.opt, field, getattr(target.opt, field) + 1)
    else:
        view = target.joint("finger") if element == "joint" else target.actuator("servo")
        getattr(view, field)[:] += 0.1
    with pytest.raises(ValueError, match="robot dynamics mismatch"):
        action_controls_for_scene(action, bundle, target, 0.01)


@pytest.mark.parametrize("key,value,message", [
    ("action_names", np.array(["other"]), "actuator names"),
    ("action_ranges", np.array([[-2.0, 2.0]]), "actuator names"),
    ("control_dt_s", 0.04, "timestep mismatch"),
    ("state_timestamps", np.array([0.0, 0.04, 0.08]), "time grid"),
    ("state_timestamps", np.array([0.0, 0.02]), "time grid"),
])
def test_action_must_match_the_actuators_and_the_task_clock(action_scene, key, value, message):
    action, bundle, target = action_scene
    action.product.arrays[key] = value
    with pytest.raises(ValueError, match=message):
        action_controls_for_scene(action, bundle, target, 0.01)


def test_contact_free_action_checks_fixed_links_and_parentage(action_scene):
    action, bundle, target = action_scene
    target.body("tip").mass[:] *= 2
    with pytest.raises(ValueError, match="tip.body_mass"):
        action_controls_for_scene(action, bundle, target, 0.01)
    target.body("tip").mass[:] /= 2
    target.body_parentid[target.body("tip").id] = target.body("base").id
    with pytest.raises(ValueError, match="robot parent mismatch: tip"):
        action_controls_for_scene(action, bundle, target, 0.01)


def test_action_solved_with_contacts_is_rejected(action_scene):
    action, bundle, target = action_scene
    # The saved XML decides, even if diagnostic metadata says collision=false.
    (action.path / "scene/action_scene.xml").write_text(scene_xml(MOCAP_XML, contact="enable"))
    with pytest.raises(ValueError, match="solved with contacts"):
        action_controls_for_scene(action, bundle, target, 0.01)


def test_contact_free_action_requires_actual_mocap_parts(action_scene):
    action, bundle, target = action_scene
    (action.path / "scene/action_scene.xml").write_text(scene_xml(OBJECT_XML, contact="disable"))
    with pytest.raises(ValueError, match="object part was not replaced by mocap"):
        action_controls_for_scene(action, bundle, target, 0.01)


def test_contact_free_action_preserves_unbounded_target_option(action_scene):
    action, bundle, target = action_scene
    with pytest.raises(ValueError, match="target-limit policy"):
        action_controls_for_scene(action, bundle, target, 0.01, actuator_ctrl_limited=False)
    target.actuator_ctrllimited[:] = False
    controls = action_controls_for_scene(
        action, bundle, target, 0.01, actuator_ctrl_limited=False,
    )
    np.testing.assert_array_equal(controls, action.product.arrays["controls"])
    inherited = action_controls_for_scene(action, bundle, target, 0.01)
    np.testing.assert_array_equal(inherited, controls)
