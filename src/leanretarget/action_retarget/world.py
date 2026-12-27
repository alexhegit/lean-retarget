"""One contact-free MuJoCo world of the robot, shared by the compiled planner and the replay."""

import mujoco
import numpy as np

from leanretarget.action_retarget.layout import servo_force
from leanretarget.action_retarget.problem import ActionProblem

# Integration and solver inputs, enough to continue a rollout exactly.
FIELDS = ("time", "qpos", "qvel", "act", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied")


class MujocoWorld:
    """Starts at the first reference state.

    The compiled kernels step ``data`` in place. Prescribed objects cannot affect the robot
    without contacts, so their mocap bodies stay where the scene puts them.
    """

    def __init__(self, problem: ActionProblem):
        self.problem = problem
        self.model = problem.model
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = problem.reference_q[0]
        self.data.qvel[:] = problem.reference_dq[0]
        mujoco.mj_forward(self.model, self.data)

    def state(self) -> np.ndarray:
        return np.concatenate((self.data.qpos, self.data.qvel))

    def snapshot(self) -> dict:
        return {name: np.array(getattr(self.data, name)) for name in FIELDS}

    def restore(self, snapshot: dict):
        for name, value in snapshot.items():
            if name == "time":
                self.data.time = float(value)
            else:
                getattr(self.data, name)[:] = value
        mujoco.mj_forward(self.model, self.data)
        self.data.qacc_warmstart[:] = snapshot["qacc_warmstart"]

    def step(self, action, substeps: int):
        """Hold one action, in the robot's qpos layout, for some physics steps."""
        self.data.ctrl[:] = action[self.problem.ctrl_columns]
        expected = self.data.time + self.model.opt.timestep * substeps
        for _ in range(substeps):
            servo_force(
                self.problem.layout, self.data.qpos, self.data.qvel, action, self.data.qfrc_applied
            )
            mujoco.mj_step(self.model, self.data)
        if not np.isclose(self.data.time, expected, rtol=0, atol=1e-9):
            raise RuntimeError("MuJoCo auto-reset during unstable action rollout")
