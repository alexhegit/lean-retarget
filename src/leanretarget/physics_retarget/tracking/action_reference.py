"""TRACKING's interval controls, separate from kinematic tracking states."""

import json

import numpy as np

from leanretarget.scene.mujoco_scene import model_wrist_poses


def action_base_arrays(
    action,
    bundle,
    scene_xml,
    environment,
    wrist_frames,
    components,
    *,
    actuator_ctrl_limited=None,
    whole_robot=None,
):
    """Validate the saved nominal setup and select controls without resampling.

    The action covers the whole robot (``whole_robot``, when a hand is parked); the
    returned controls keep the joints of ``bundle``.
    """
    import mujoco

    from leanretarget.contracts.reference import joint_columns
    from leanretarget.scene.action_reference import action_controls_for_scene

    whole_robot = whole_robot or bundle
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    # UniLab applies this runtime step after loading the source MJCF as well.
    model.opt.timestep = environment.sim_dt_s
    controls = action_controls_for_scene(
        action,
        whole_robot,
        model,
        environment.sim_dt_s,
        actuator_ctrl_limited=actuator_ctrl_limited,
    )
    joints = bundle.mjcf_joint_order
    if joints != whole_robot.mjcf_joint_order:
        units = {
            joint: unit for component in whole_robot.robot_components.values()
            for joint, unit in zip(component.joint_names, component.joint_units, strict=True)
        }
        layout = joint_columns([units[name] for name in whole_robot.mjcf_joint_order])[0]
        column = dict(zip(whole_robot.mjcf_joint_order, layout, strict=True))
        controls = np.concatenate([controls[:, column[name]] for name in joints], axis=1)
    poses = [
        model_wrist_poses(
            bundle.scene_representation.model_path,
            joints,
            controls,
            wrist_frames[name],
        )[0]
        for name in components
    ]
    return {"action_base_q": controls, "action_base_wrist_pose": np.concatenate(poses, axis=1)}


def saved_action_reference(source):
    """Resolve the action parent of a published TRACKING controller, if required."""
    from leanretarget.artifacts.action_retarget import load_action_retarget_artifact
    from leanretarget.artifacts.store import find_artifact_store, resolve_artifact_ref

    semantics = source.product.controller.policy.action_semantics
    expected = semantics.get("action_base_source", "kinematic")
    if expected == "kinematic":
        return None
    manifest = json.loads((source.path / "manifest.json").read_text())
    parent = manifest.get("action_initialization")
    if expected != "action_reference" or parent is None:
        raise ValueError("checkpoint lacks its required action reference")
    return load_action_retarget_artifact(
        resolve_artifact_ref(find_artifact_store(source.path), parent)
    )
