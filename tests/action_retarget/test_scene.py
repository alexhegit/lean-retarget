"""The action scene (prescribed objects, no contacts) and the scenes derived from it."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from tests.action_retarget.scenes import make_problem

from leanretarget.action_retarget.problem import ActionProblem
from leanretarget.action_retarget.scene import (
    dynamics_scene,
    materialize_action_problem,
    split_scenes,
)


def test_action_scene_has_mocap_objects_and_no_contacts(tmp_path):
    path = tmp_path / "scene.xml"
    path.write_text("""<mujoco><option timestep=".005" gravity="0 0 0"/>
      <worldbody>
        <body name="robot"><joint name="robot_joint" type="slide" axis="1 0 0"
          limited="true" range="-1 1"/>
          <geom type="sphere" size=".1" mass="1"/></body>
        <body name="object" pos=".15 0 0"><freejoint/>
          <geom type="sphere" size=".1" mass="1"/>
          <body name="part" pos="0 0 .4"><joint type="hinge"/>
            <geom type="sphere" size=".1" mass="1"/></body>
        </body>
      </worldbody>
      <actuator><position joint="robot_joint" kp="20" ctrlrange="-1 1"/></actuator>
    </mujoco>""")
    original_xml = path.read_bytes()
    model = mujoco.MjModel.from_xml_path(str(path))
    source = SimpleNamespace(
        model=model,
        scene_xml=path,
        bundle=SimpleNamespace(
            task_timestamps=np.array([0.0, 0.01]),
            parked_components=(),
            scene_representation=SimpleNamespace(semantics={
                "joint_groups": {"left": {"arm": ["robot_joint"], "hand": []}},
                "rl_wrist_pose": {"robot": {
                    "tracking_body": "robot",
                    "tracking_pose": {"xyz": [0, 0, 0], "wxyz": [1, 0, 0, 0]},
                }},
            }),
        ),
        qpos_ref=np.tile(model.qpos0, (2, 1)),
        qvel_ref=np.zeros((2, model.nv)),
        ctrl_ref=np.zeros((2, 1)),
        control_steps=np.array([2]),
        objects={
            "object": SimpleNamespace(
                body_name="object",
                part_names=("object", "part"),
                part_body_ids=np.array([model.body("object").id, model.body("part").id]),
            )
        },
        component_indices={"robot": SimpleNamespace(joint_names=("robot_joint",))},
        action_joint_names=("robot_joint",),
        action_names=("position",),
        action_units=("m",),
        action_ranges=np.array([[-1.0, 1.0]]),
    )
    problem = materialize_action_problem(source, joint_position_scales=[0.2])
    assert isinstance(problem, ActionProblem)
    assert path.read_bytes() == original_xml
    assert not model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT
    assert problem.model.nmocap == 2 and problem.part_pose.shape == (3, 2, 7)
    assert problem.nominal_controls.shape == (1, 1)
    assert problem.control_substeps.tolist() == [2]
    assert problem.joint_position_scales.tolist() == [0.2]
    # The robot overlaps the object, in the compiled and in the saved scene.
    for actual in (problem.model, mujoco.MjModel.from_xml_path(str(problem.scene_xml))):
        assert actual.joint("robot_joint").limited
        data = mujoco.MjData(actual)
        mujoco.mj_forward(actual, data)
        assert data.ncon == 0


def test_scenes_with_contacts_have_no_derived_scenes(tmp_path):
    problem = make_problem(tmp_path, 4, collision_enabled=True)
    for derive in (dynamics_scene, split_scenes):
        with pytest.raises(ValueError, match="uncoupled robots"):
            derive(problem)


def test_derived_scenes_drop_the_prescribed_objects(tmp_path):
    problem = make_problem(tmp_path, 4)
    derived = dynamics_scene(problem)
    assert derived.scene_xml is None and derived.model.nq == problem.model.nq
    assert [derived.model.joint(i).name for i in range(derived.model.njnt)] == list(
        problem.action_joint_names
    )
    assert derived.model.nmocap == 0 and derived.model.ngeom == 0
    assert derived.part_names == ()
    assert derived.part_pose.shape == (len(problem.part_pose), 0, 7)
    # References and action semantics travel unchanged.
    for name in (
        "timestamps",
        "reference_q",
        "reference_dq",
        "nominal_controls",
        "control_substeps",
    ):
        assert getattr(derived, name) is getattr(problem, name)
    trees = split_scenes(problem)
    assert [tree.dofs.tolist() for tree in trees] == [list(range(8)), list(range(8, 16))]
    for tree in trees:
        assert tree.model.nv == tree.model.nu == 8
        assert tree.model.nmocap == 0
        assert [tree.model.joint(i).name for i in range(8)] == [
            problem.action_joint_names[j] for j in tree.dofs
        ]
    # Derived models compile in memory; nothing is written next to the scene.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["action_scene.xml"]
