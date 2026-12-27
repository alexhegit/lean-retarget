"""Parity of the solver with a frozen legacy output, and of the replay with stepping.

``data/compact_legacy_golden.npz`` holds ``controls/qpos/qvel`` of the legacy
``CpuFastILQR`` (d4a66d7) on ``scenes.make_problem`` with 12 ticks and
``scenes.ILQR_OPTIONS``.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest
from tests.action_retarget import scenes

import leanretarget.action_retarget as action_retarget
from leanretarget.action_retarget.evaluate import replay
from leanretarget.action_retarget.objective import TrackingObjective
from leanretarget.action_retarget.scene import dynamics_scene
from leanretarget.action_retarget.world import MujocoWorld

GOLDEN = Path(__file__).parent / "data" / "compact_legacy_golden.npz"


@pytest.mark.skipif(shutil.which("g++") is None, reason="native library needs g++")
def test_solver_matches_legacy_golden(tmp_path):
    problem = scenes.make_problem(tmp_path, 12)
    planner = action_retarget.build_method(scenes.METHOD, problem)
    result = planner.plan(problem, MujocoWorld(dynamics_scene(problem)))
    with np.load(GOLDEN) as golden:
        for key in ("controls", "qpos", "qvel"):
            np.testing.assert_allclose(getattr(result, key), golden[key], rtol=0, atol=1e-9)
    assert result.diagnostics["tracking_cost"] < 1e-7


def test_replay_agrees_with_stepping_the_world(tmp_path):
    problem = scenes.make_problem(tmp_path, 12)
    controls = np.clip(problem.nominal_controls, -1, 1)
    result = replay(problem, controls, TrackingObjective())
    world = MujocoWorld(problem)
    start, states = world.snapshot(), []
    for _ in range(2):  # Restoring the snapshot repeats the rollout exactly.
        world.restore(start)
        rolled = [world.state()]
        for action, steps in zip(controls, problem.control_substeps):
            world.step(action, int(steps))
            rolled.append(world.state())
        states.append(np.array(rolled))
    np.testing.assert_array_equal(states[0], states[1])
    np.testing.assert_allclose(
        np.c_[result.qpos, result.qvel], states[0], rtol=1e-9, atol=1e-12
    )
