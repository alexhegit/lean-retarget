"""Checks of the method rollout export that need no simulator: recording, names and the start."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from leanretarget.h2r.method_rollout import (
    FAILURES,
    check_initial_state,
    rollout,
    state_columns,
    task_states,
)

SUBSTEPS = 4


class Environment:
    """Two worlds whose robot_q counts physics steps; world 1 fails from control step 1 on."""

    num_envs = 2

    def __init__(self):
        self.physics_step_observer = None
        self.autoreset, self.physics_steps, self.actions = True, 0, []
        self._reader = SimpleNamespace(invalidate=lambda: None, read=self._read)

    def _read(self):
        """A packet at rest: only robot_q carries the physics-step counter."""
        state = {
            name: torch.zeros(2, *shape)
            for name, shape in (
                ("robot_dq", (2,)), ("object_q", (0,)), ("object_dq", (0,)),
                ("object_root_twist", (6,)),
            )
        }
        state["robot_q"] = torch.full((2, 3), float(self.physics_steps))
        state["object_root_pose"] = torch.tensor([0., 0., 0., 1., 0., 0., 0.]).repeat(2, 1)
        return state

    def set_autoreset(self, enabled):
        self.autoreset = enabled

    def _state(self, failed):
        masks = {name: torch.zeros(2, dtype=torch.bool) for name in (*FAILURES, "demo_end")}
        for name in failed:
            masks[name][1] = True
        return SimpleNamespace(
            obs={"obs": torch.full((2, 1), float(len(self.actions)))},
            info={"tracking_reward": {"termination": masks}},
        )

    def reset(self):
        assert self._validation_reference_start == 0 and not self.autoreset
        self.physics_steps = 0
        self.actions.clear()
        return self._state(()).obs, {}

    def step(self, action):
        self.actions.append(action)
        for _ in range(SUBSTEPS):
            self.physics_steps += 1
            self.physics_step_observer(self)
        step = len(self.actions) - 1
        return self._state({1: ("object_deviation", "object_joint"), 2: ("table_contact",)}.get(
            step, ()
        ))


def test_rollout_records_every_physics_step_and_runs_to_the_end_after_a_failure():
    environment = Environment()
    states, moving, failures = rollout(
        environment, lambda observation: observation + 10, steps=3
    )
    # The initial state, then one state per physics step of every control period.
    assert states["robot_q"].shape == (2, 1 + 3 * SUBSTEPS, 3)
    np.testing.assert_array_equal(states["robot_q"][0, :, 0], np.arange(1 + 3 * SUBSTEPS))
    assert not moving
    # The actor acts on each observation; a failed world is neither reset nor stopped.
    assert [float(action[0, 0]) for action in environment.actions] == [10.0, 11.0, 12.0]
    assert failures == {1: (1, ["object_deviation", "object_joint"])}


def test_state_columns_follow_task_names_and_skip_roots_the_task_keeps_fixed(tmp_path):
    manifest = tmp_path / "scene_manifest.json"
    manifest.write_text(json.dumps({"objects": {
        "target": {"root_body": "m_target", "root_part": "base", "joints": {"lid": "m_lid"}},
        "tool": {"root_body": "m_tool", "root_part": "tool", "joints": {}},
        "shelf": {"root_body": "m_shelf", "root_part": "shelf", "joints": {"door": "m_door"}},
    }}))
    program = SimpleNamespace(
        scene_manifest=manifest,
        robot_joint_names=("wrist", "finger"),
        robot_joint_units=("rad", "rad"),
        parked_joint_names=(),
        parked_joint_units=(),
        object_root_bodies=("m_target", "m_tool", "m_shelf"),  # the shelf is welded in training
        object_joint_names=("m_lid", "m_door"),
    )
    task = SimpleNamespace(
        robot=SimpleNamespace(semantics={"joint_names": ["finger", "wrist"]}),
        object_binding={
            "roots": {"tool": {"body": "t_tool"}, "target": {"body": "t_base"}},
            "parts": {"base": "t_base", "tool": "t_tool", "shelf": "t_shelf"},
            "joints": {"door": "t_door", "lid": "t_lid"},
        },
    )
    assert state_columns(program, task) == {"robot": [1, 0], "roots": [1, 0], "joints": [1, 0]}
    task.robot.semantics["joint_names"] = ["finger", "thumb"]
    with pytest.raises(ValueError, match="robot joints differ"):
        state_columns(program, task)


def test_task_states_reorder_columns_and_stop_before_the_first_non_finite_state():
    time = np.arange(4) / 120
    robot_q = np.float32([[0, 1], [2, 3], [4, np.nan], [6, 7]])
    roots = np.arange(4 * 14, dtype=np.float32).reshape(4, 14)  # two roots, flattened
    columns = {"robot": [1, 0], "roots": [1, 0], "joints": [0]}
    states, count = task_states(time, robot_q, roots, np.zeros((4, 1), np.float32), columns)
    assert count == 2 and states["robot_q"].dtype == float
    np.testing.assert_array_equal(states["robot_q"][:2], [[1, 0], [3, 2]])
    np.testing.assert_array_equal(states["object_root_poses"][0], [roots[0, 7:], roots[0, :7]])
    robot_q[2, 1] = 5
    assert task_states(time, robot_q, roots, np.zeros((4, 1), np.float32), columns)[1] == 4


def test_first_state_must_be_the_evaluation_initial_state_at_rest():
    quat = np.array([0.5, 0.5, -0.5, 0.5])
    program = SimpleNamespace(
        robot_q=np.array([[0.3, -0.2], [9.0, 9.0]]), demo_initial_velocity=False
    )
    task = SimpleNamespace(initial_object_state={
        "object_roots": {"cup": [0.1, 0.2, 1.0, *quat]}, "object_joints": {"lid": 0.4},
    })
    columns = {"robot": [1, 0]}

    def states():
        return {
            "robot_q": np.float32([[-0.2, 0.3]]).astype(float),  # task order, single precision
            "object_root_poses": np.array([[[0.1, 0.2, 1.0, *-quat]]]),  # the same rotation
            "object_q": np.array([[0.4]]),
        }

    check_initial_state(states(), False, program, task, columns)
    with pytest.raises(RuntimeError, match="at rest"):
        check_initial_state(states(), True, program, task, columns)
    program.demo_initial_velocity = True
    check_initial_state(states(), True, program, task, columns)
    for key in ("robot_q", "object_root_poses", "object_q"):
        moved = states()
        moved[key][..., 0] += 1e-3
        with pytest.raises(RuntimeError, match=f"initial {key}"):
            check_initial_state(moved, False, program, task, columns)
