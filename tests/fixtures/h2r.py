"""A small sealed h2r task (demo + toy robot) for adapter and task boundary tests.

The packages are written with the upstream loader's sealing functions, so they pass the same
verification as a real task. The object is a box whose lid turns on a passive hinge.
"""

import json

import numpy as np
import pytest
from h2r_io import demo as demo_format
from h2r_io import robot as robot_format
from h2r_io import task as task_format
from scipy.spatial.transform import Rotation

MESH = "v 0 0 0\nv .04 0 0\nv 0 .04 0\nv 0 0 .04\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
CONTACT = dict(
    friction=[1.3, 0.007, 0.0002], condim=4, solref=[0.03, 1.0],
    solimp=[0.9, 0.95, 0.001, 0.5, 2.0], margin_m=0.001, gap_m=0.0002,
)
HINGE = np.array([0.1, 0.2, 0.3])
POSITIONS = np.array([[0.2, 0.1, 1.0], [0.21, 0.1, 1.0], [0.22, 0.1, 1.0]])


def write_demo(
    path, *, sides=("left", "right"), scoring_parts=("bottom", "top"), root_motion="free",
    profile="s01-box_use_01",
):
    """Write and seal the demo package; a fixed root keeps its first pose."""
    (path / "meshes").mkdir(parents=True)
    for part in ("bottom", "top"):
        (path / f"meshes/{part}.obj").write_text(MESH)
    positions = POSITIONS if root_motion == "free" else np.tile(POSITIONS[0], (3, 1))
    root = Rotation.from_rotvec([0.1, 0.2, 0.3])
    lid = root * Rotation.from_rotvec(np.c_[np.zeros((3, 2)), -HINGE])
    arrays = dict(
        time_s=np.arange(3) / 30,
        source_time_s=np.arange(3, 6) / 30,
        part_pos_m=np.repeat(positions[:, None], 2, axis=1),
        part_quat_wxyz=np.stack(
            (np.tile(root.as_quat(scalar_first=True), (3, 1)), lid.as_quat(scalar_first=True)),
            axis=1,
        ),
        joint_top_hinge_rad=HINGE,
    )
    wrist = Rotation.from_rotvec([0.3, -0.2, 0.1]).as_quat(scalar_first=True)
    for side in sides:
        joints = np.zeros((3, 21, 3))
        joints[:, :, 0] = np.arange(21) * 0.001
        joints += positions[:, None]
        vertices = (
            np.broadcast_to(np.random.default_rng(7).normal(0, 0.01, (778, 3)), (3, 778, 3)).copy()
            + positions[:, None]
        )
        vertices[:, 1, 0] += 0.04
        vertices[:, 2, 1] += 0.04
        quat = np.tile([1.0, 0.0, 0.0, 0.0], (3, 16, 1))
        quat[:, 0] = wrist
        arrays.update(
            {
                f"{side}_joints_m": joints,
                f"{side}_vertices_m": vertices,
                f"{side}_faces": np.tile([0, 1, 2], (1538, 1)),
                f"{side}_mano_quat": quat,
                f"{side}_mano_trans": joints[:, 0],
                f"{side}_mano_shape": np.zeros(10),
            }
        )
    np.savez(path / "reference.npz", **arrays)
    (path / "reference.json").write_text(json.dumps(dict(
        dataset="arctic", profile=profile, task={"hand_sides": list(sides)},
        reference_hz=30.0, duration_s=2 / 30, quaternion_convention="wxyz-unit-continuous-v1",
        mano=dict(
            convention="h2r-mano-v1", left_shapedirs_x_mirrored=False,
            assets=[dict(name=f"MANO_{side}.pkl", sha256="a" * 64) for side in ("LEFT", "RIGHT")],
        ),
        object_geometry=dict(part_order=["bottom", "top"]),
    )))
    joint = dict(
        type="hinge", parent="bottom", child="top", axis=[0, 0, -1], origin_m=[0, 0, 0],
        rest_pos_m=[0, 0, 0], rest_quat_wxyz=[1, 0, 0, 0], limits_rad=[0, 2.0], damping=0.123,
        friction=0.456, armature=0.002, actuated=False, mjcf_name="object_top_hinge",
        reference_key="joint_top_hinge_rad",
    )
    parts = {
        part: dict(mass_kg=0.2, com_m=[0.01, 0.0, 0.01], inertia_kg_m2=(np.eye(3) * 0.001).tolist())
        for part in ("bottom", "top")
    }
    (path / "scene.json").write_text(json.dumps(dict(
        interaction_objects={"box": dict(
            root=dict(part="bottom", body="object_bottom", motion=root_motion,
                      joint="object_bottom_free" if root_motion == "free" else None),
            parts={"bottom": "object_bottom", "top": "object_top"},
            joints={"top_hinge": joint},
        )},
        scoring_parts=list(scoring_parts),
        parts=parts,
        resources={part: dict(visual=f"meshes/{part}.obj", collision=[f"meshes/{part}.obj"])
                   for part in parts},
        environment={"table": dict(
            body="world", shape="box", size_m=[0.4, 0.6, 0.04], pos_m=[0.2, 0.1, 0.96],
            quat_wxyz=[1.0, 0.0, 0.0, 0.0], contact=CONTACT, contact_role="table",
        )},
        settings=dict(
            gravity_m_s2=[0, 0, -9.81], timestep_s=1 / 300, integrator="implicitfast",
            solver="Newton", iterations=23, ls_iterations=50, tolerance=1e-9, cone="elliptic",
            impratio=7.0, collision={"recipe": "coacd_detailed_v1"}, contact=CONTACT,
        ),
        compiled=dict(parts=parts, joints={"top_hinge": dict(
            joint, solimpfriction=[0.9, 0.95, 0.001, 0.5, 2.0], solreffriction=[0.02, 1.0],
            solimplimit=[0.9, 0.95, 0.001, 0.5, 2.0], solreflimit=[0.02, 1.0],
        )}),
    )))
    (path / "scene.xml").write_text("<mujoco/>")
    demo_format.seal_demo(path, input_key="test")
    return path


def write_robot(path, sides=("left", "right"), name="toy_hand", semantics=None, compiled=None):
    """A robot package with the right hand set; its model files are placeholders.

    ``semantics`` and ``compiled`` replace the empty package metadata.
    """
    (path / "assets").mkdir(parents=True)
    for file in ("robot.xml", "assets/robot.urdf", *(f"assets/{side}.urdf" for side in sides)):
        (path / file).write_text("<robot/>")
    group = {"joints": [], "control": "position"}
    (path / "semantics.json").write_text(json.dumps(semantics or {
        "hands": {side: {"arm": group, "fingers": group} for side in sides},
        "joint_groups": {}, "joint_names": [], "joint_units": [], "body_names": [],
    }))
    (path / "compiled.json").write_text(json.dumps(compiled or {}))
    robot_format.seal_robot(
        path, name, sides, input_key="test", mjcf="robot.xml", urdf="assets/robot.urdf",
        hand_urdfs={side: f"assets/{side}.urdf" for side in sides},
    )
    return path


def write_task(path, robot=None, **demo_options):
    """Write a standalone sealed task; ``robot`` options go to `write_robot`, the rest to
    `write_demo`."""
    path.mkdir(parents=True)
    write_demo(path / "demo", **demo_options)
    write_robot(path / "robot", demo_options.get("sides", ("left", "right")), **(robot or {}))
    (path / "scene.xml").write_text("<mujoco/>")
    (path / "compiled.json").write_text("{}")
    task_format.seal_task(path, "demo", "robot", "test")
    return path


@pytest.fixture
def h2r_task(tmp_path):
    return write_task(tmp_path / "h2r_task")


def suite_task(robot, hands=("left", "right")):
    """A real task of `robot` with exactly `hands`.

    Real robot packages are not part of this repository: set LEANRETARGET_H2R_SUITE to an h2r
    suite. The check is skipped when it is unset or holds no such task.
    """
    import os

    import h2r_io

    suite = os.environ.get("LEANRETARGET_H2R_SUITE")
    if not suite:
        pytest.skip("Set LEANRETARGET_H2R_SUITE to an h2r suite for real-robot checks")
    case = next((case for case in h2r_io.load_suite(suite).cases
                 if case.robot == robot and set(case.hand_sides) == set(hands)), None)
    if case is None:
        pytest.skip(f"The suite has no {robot} task with hands {sorted(hands)}")
    return case.task


def suite_robot_config(robot, hands=("left", "right")):
    """The method config of `robot`, bound to a real task with exactly `hands`."""
    from pathlib import Path

    from omegaconf import OmegaConf

    task = suite_task(robot, hands)
    path = Path(__file__).resolve().parents[2] / f"conf/robot/{robot}.yaml"
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    config["source"] = {"task": str(task)}
    return OmegaConf.to_container(OmegaConf.create(config), resolve=True)
