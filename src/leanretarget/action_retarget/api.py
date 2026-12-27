"""Method factory and execution of the action stage.

This is the only module the task layer uses. It validates the method before anything is
simulated, builds the planner from plain configuration values and runs nominal replay,
planning and an independent verification replay. All of it uses MuJoCo on the CPU.
"""

from dataclasses import asdict
from typing import cast

import numpy as np
from omegaconf import OmegaConf

from leanretarget.action_retarget.evaluate import replay
from leanretarget.action_retarget.methods.ilqr.native import (
    CapturedLinearizer,
    NativeInverseSeed,
    NativeLibrary,
    NativeRiccati,
    NativeRollout,
)
from leanretarget.action_retarget.methods.ilqr.options import ILQROptions
from leanretarget.action_retarget.methods.ilqr.planner import ILQRPlanner
from leanretarget.action_retarget.problem import ActionProblem
from leanretarget.action_retarget.product import reference_arrays
from leanretarget.action_retarget.result import RunResult
from leanretarget.action_retarget.scene.build import _columns, materialize_action_problem
from leanretarget.action_retarget.scene.derive import dynamics_scene
from leanretarget.action_retarget.world import MujocoWorld

__all__ = [
    "build_method",
    "execute",
    "materialize_action_problem",
    "reference_arrays",
]


def _plain(config) -> dict:
    container = (
        OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else config
    )
    return dict(cast(dict, container)) if container is not None else {}


def build_method(method_config, problem: ActionProblem) -> ILQRPlanner:
    """Validate the configuration and construct the planner; nothing is simulated here."""
    method = _plain(method_config)
    if (name := method.pop("name", None)) != "ilqr":
        raise ValueError(f"action.method must be ilqr; received {name!r}")
    options = ILQROptions(**method)
    library = NativeLibrary.build()
    return ILQRPlanner(
        options,
        NativeRollout(library),
        CapturedLinearizer(problem, library, blocks=options.backward_blocks),
        NativeRiccati(library),
        NativeInverseSeed(library),
    )


def execute(problem: ActionProblem, method_config) -> RunResult:
    """Nominal replay, planning and an independent replay of the optimized actions.

    The planner works on a dynamics-only copy of the scene, the replays on the full scene.
    """
    planner = build_method(method_config, problem)
    nominal = replay(
        problem,
        np.clip(problem.nominal_controls, problem.action_ranges[:, 0], problem.action_ranges[:, 1]),
        planner.objective,
    )
    nominal.diagnostics.update(planner.integral(nominal, problem))
    result = planner.plan(problem, MujocoWorld(dynamics_scene(problem)))
    verification = replay(problem, result.controls, planner.objective)
    # A parked hand can differ by solver noise between split planning and full-scene replay.
    parked_q, parked_v = _columns(problem.model, problem.parked_joint_names)
    q = np.setdiff1d(np.arange(result.qpos.shape[1]), parked_q)
    v = np.setdiff1d(np.arange(result.qvel.shape[1]), parked_v)
    np.testing.assert_allclose(verification.qpos[:, q], result.qpos[:, q], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(verification.qvel[:, v], result.qvel[:, v], atol=1e-6, rtol=1e-5)
    return RunResult(
        nominal,
        result,
        float(np.max(np.abs(verification.qpos - result.qpos))),
        float(np.max(np.abs(verification.qvel - result.qvel))),
        asdict(planner.options),
    )
