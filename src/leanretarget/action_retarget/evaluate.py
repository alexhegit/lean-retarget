"""Independent replay of an action sequence and tracking diagnostics."""

import mujoco
import numpy as np

from leanretarget.action_retarget.problem import ActionProblem
from leanretarget.action_retarget.result import ActionRetargetResult
from leanretarget.action_retarget.world import MujocoWorld


def tracking_errors(result: ActionRetargetResult, problem: ActionProblem, objective):
    """Mean tracking cost, joint RMSE per group and task-space errors against the reference.

    Joint groups follow the scene semantics: the fingers, and every other tracked DOF
    (arm or body) split into translation (m) and rotation (rad). Task-space errors use the
    wrist frames and fingertip points of the problem, computed by forward kinematics.
    """
    states = objective.error(
        np.c_[result.qpos, result.qvel], np.c_[problem.reference_q, problem.reference_dq], problem
    )
    error = states[:, : problem.layout.nv]
    tracked = np.zeros(error.shape[1], dtype=bool)
    tracked[np.concatenate([np.asarray(ids, dtype=np.intp)
                            for ids in problem.component_indices])] = True
    fingers = np.zeros_like(tracked) if problem.finger_dofs is None else problem.finger_dofs
    translation = problem.layout.translation_dofs
    diagnostics = {"tracking_cost": float(objective.cost(states[1:], problem).mean())}
    for key, mask in (
        ("arm_translation_rmse_m", tracked & ~fingers & translation),
        ("arm_rotation_rmse_rad", tracked & ~fingers & ~translation),
        ("finger_rmse_rad", tracked & fingers),
    ):
        if mask.any():
            diagnostics[key] = float(np.sqrt(np.mean(error[1:, mask] ** 2)))
    diagnostics.update(task_space_errors(result.qpos, problem))
    return diagnostics


def task_space_errors(qpos, problem: ActionProblem) -> dict:
    """RMSE of the wrist frames (m, rad) and fingertip points (m) against the reference."""
    if not problem.wrist_frames and not problem.fingertip_points:
        return {}
    from scipy.spatial.transform import Rotation

    model = problem.model
    data = mujoco.MjData(model)

    def poses(rows):
        wrist_xyz, wrist_rotation, tips = [], [], []
        for row in rows:
            data.qpos[:] = row
            mujoco.mj_kinematics(model, data)
            for body, xyz, wxyz in problem.wrist_frames:
                rotation = data.xmat[body].reshape(3, 3)
                wrist_xyz.append(data.xpos[body] + rotation @ xyz)
                frame = Rotation.from_matrix(rotation) * Rotation.from_quat(wxyz, scalar_first=True)
                wrist_rotation.append(frame.as_quat())
            for bodies, xyz in problem.fingertip_points:
                rotation = data.xmat[bodies].reshape(-1, 3, 3)
                tips.append(data.xpos[bodies] + (rotation @ xyz[..., None])[..., 0])
        return np.asarray(wrist_xyz), np.asarray(wrist_rotation), tips

    rows = slice(1, None)
    xyz, rotation, tips = poses(qpos[rows])
    ref_xyz, ref_rotation, ref_tips = poses(problem.reference_q[rows])
    errors = {}
    if problem.wrist_frames:
        errors["wrist_position_rmse_m"] = float(
            np.sqrt(np.mean(np.sum((xyz - ref_xyz) ** 2, axis=-1)))
        )
        angle = (Rotation.from_quat(ref_rotation).inv() * Rotation.from_quat(rotation)).magnitude()
        errors["wrist_rotation_rmse_rad"] = float(np.sqrt(np.mean(angle**2)))
    if problem.fingertip_points:
        distance = np.linalg.norm(np.concatenate(tips) - np.concatenate(ref_tips), axis=-1)
        errors["fingertip_rmse_m"] = float(np.sqrt(np.mean(distance**2)))
    return errors


def replay(problem: ActionProblem, controls, objective) -> ActionRetargetResult:
    """Open-loop replay on the full scene by code independent of the planner's rollout.

    Robots without pose joints go through MuJoCo's own rollout API; pose servos need their
    force before every physics step.
    """
    controls = np.asarray(controls)
    if controls.shape != problem.nominal_controls.shape:
        raise ValueError("replay requires one action per control interval")
    world = MujocoWorld(problem)
    if problem.layout.poses:
        states = [world.state()]
        for action, steps in zip(controls, problem.control_substeps):
            world.step(action, int(steps))
            states.append(world.state())
        states = np.asarray(states)
    else:
        states = _native_rollout(problem, world, controls)
    nq = problem.model.nq
    result = ActionRetargetResult(
        problem.timestamps.copy(), controls, states[:, :nq], states[:, nq:], {}
    )
    result.diagnostics.update(tracking_errors(result, problem, objective))
    return result


def _native_rollout(problem: ActionProblem, world: MujocoWorld, controls) -> np.ndarray:
    from mujoco.rollout import Rollout

    model, data = problem.model, world.data
    if model.na:
        raise ValueError("native replay requires actuators without activation")
    size = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    initial = np.empty(size)
    mujoco.mj_getState(model, data, initial, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    expanded = np.repeat(controls[:, problem.ctrl_columns], problem.control_substeps, axis=0)[None]
    with Rollout(nthread=0) as runner:
        states, _ = runner.rollout(
            model, data, initial[None], expanded,
            initial_warmstart=data.qacc_warmstart[None].copy(),
        )
    states = np.asarray(states)
    ends = np.cumsum(problem.control_substeps) - 1
    expected = (ends + 1) * model.opt.timestep
    if not np.allclose(states[0, ends, 0], expected, rtol=0, atol=1e-9):
        raise RuntimeError("MuJoCo native replay reset during unstable rollout")
    return np.vstack((initial[1:], states[0, ends, 1:]))
