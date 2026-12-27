"""The whole Lean IK solve on the first frames of real tasks, checked with MuJoCo."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from leanretarget.artifacts import load_robot_kinematic_reference_artifact
from leanretarget.commands import run_command
from leanretarget.contracts import HAND_KEYPOINT_NAMES
from leanretarget.h2r.input import load_task
from leanretarget.runtime import register_hydra_resolvers
from leanretarget.visualization.reference import load_scene
from tests.fixtures.h2r import suite_task

CONF = Path(__file__).resolve().parents[3] / "conf"
ROBOT = "vw_free_sharpa_wave"
FRAMES = 8


def _stage(root, stage, *overrides):
    register_hydra_resolvers()
    with initialize_config_dir(config_dir=str(CONF), version_base="1.3"):
        config = compose(config_name="base", overrides=[
            f"+stage={stage}", f"artifact.root={root}", *overrides,
        ])
    return run_command(config).artifacts[0]


@pytest.mark.parametrize("hands", [("left", "right"), ("right",)])
def test_a_solved_task_tracks_the_fingertips_without_penetration(tmp_path, hands):
    path = suite_task(ROBOT, hands)
    demo = _stage(tmp_path, "import", f"import.task={path}")
    features = _stage(tmp_path, "postprocess", f"artifact_input.path={demo}")
    solved = _stage(
        tmp_path, "kinematic", f"artifact_input.path={features}", f"robot={ROBOT}",
        f"kinematic.end={FRAMES}", "kinematic.method.interpolate_input=false",
    )
    loaded = load_robot_kinematic_reference_artifact(solved)
    reference, human = loaded.reference, loaded.source.postprocessed.demo
    # The robot always has both hands; only those of the task are solved and diagnosed.
    assert set(reference.components) == {"left_hand", "right_hand"}
    assert set(reference.diagnostics) == {f"{side}_hand" for side in hands}

    task = load_task(path)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    data = mujoco.MjData(model)

    def write(joint, values):
        address = model.joint(joint).qposadr[0]
        data.qpos[address : address + len(values)] = values

    robot_joints = [n for c in reference.components.values() for n in c.joint_names]
    robot_roots = {model.body_rootid[model.joint(name).bodyid[0]] for name in robot_joints}
    limits = {n: model.joint(n).range for n in robot_joints if model.joint(n).limited[0]}
    semantics = reference.provenance.configuration["robot_representation"]["semantics"]
    points = semantics["mano21_tracking_frames"]  # On the robot, in the order of the keypoints.
    errors, penetration = {side: [] for side in hands}, 0.0
    for frame in range(FRAMES):
        for name, trajectory in reference.objects.items():
            root = task.object_binding["roots"].get(name)
            if root:
                write(root["joint"], trajectory.root_pose[frame])
            for column, joint in enumerate(trajectory.joint_names):
                write(task.object_binding["joints"][joint], trajectory.q[frame, column, None])
        for component in reference.components.values():
            values = component.q[frame]
            for joint, unit in zip(component.joint_names, component.joint_units, strict=True):
                width = 7 if unit == "pose_wxyz" else 1
                write(joint, values[:width])
                values = values[width:]
        mujoco.mj_forward(model, data)
        for joint, (lower, upper) in limits.items():
            assert lower - 1e-6 <= data.joint(joint).qpos[0] <= upper + 1e-6, joint
        for side in hands:
            tracked = [
                data.body(point["body"]).xpos
                + data.body(point["body"]).xmat.reshape(3, 3) @ point["xyz"]
                for point in (points[f"{side}_hand"][name] for name in HAND_KEYPOINT_NAMES)
            ]
            errors[side].append(
                np.linalg.norm(tracked - human.hands[side].keypoints[frame], axis=1)
            )
        for contact in data.contact:
            if robot_roots & set(model.body_rootid[model.geom_bodyid[contact.geom]]):
                penetration = max(penetration, -contact.dist)
    for side in hands:
        saved = reference.diagnostics[f"{side}_hand"].landmark_position_error_m
        np.testing.assert_allclose(errors[side], saved, atol=1e-5)
        assert np.mean(saved[:, [4, 8, 12, 16, 20]]) < 0.01  # The fingertips.
    # The viewer shows the same robot.
    tracks = {track.name: track for track in load_scene(solved).tracks}
    for side in hands:
        shown = tracks[f"/robot_keypoints/{side}_hand"].positions[-1]
        distance = np.linalg.norm(shown - human.hands[side].keypoints[FRAMES - 1], axis=1)
        np.testing.assert_allclose(distance, errors[side][-1], atol=1e-5)
        assert any(name.startswith(f"/robot/{side}_hand/") for name in tracks)
    # The solver allows 2 mm; its collision geometry may differ slightly from MuJoCo's.
    assert penetration < 0.0025
