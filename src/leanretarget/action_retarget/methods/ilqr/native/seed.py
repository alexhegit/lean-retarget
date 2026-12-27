"""Inverse-dynamics initial controls; the nonlinear optimization still follows."""

import mujoco
import numpy as np

from leanretarget.action_retarget.layout import dof_coefficients
from leanretarget.action_retarget.problem import ActionProblem


class NativeInverseSeed:
    """Reference-tracking controls from batched ``mj_inverse`` on the compiled library."""

    def __init__(self, library):
        self.inverse_seed_batch = library.inverse_seed_batch

    def generate(self, problem: ActionProblem, world) -> np.ndarray:
        model = world.model
        layout = problem.layout
        dof_coefficients(model, layout)
        servo_joints, servo_gains = layout.servo_arrays()
        data = mujoco.MjData(model)
        q, v, timestamps = (
            np.ascontiguousarray(array, dtype=np.float64)
            for array in (problem.reference_q, problem.reference_dq, problem.timestamps)
        )
        controls = np.empty(problem.nominal_controls.shape, dtype=np.float64)
        count = len(controls)
        if (
            controls.shape != (count, model.nq)
            or q.shape != (count + 1, model.nq)
            or v.shape != (count + 1, model.nv)
            or timestamps.shape != (count + 1,)
        ):
            raise ValueError(
                "native inverse seed requires qpos targets and one more state than controls"
            )
        self.inverse_seed_batch(
            model._address,
            data._address,
            len(controls),
            q.ctypes.data,
            v.ctypes.data,
            timestamps.ctypes.data,
            controls.ctypes.data,
            len(servo_gains),
            servo_joints.ctypes.data,
            servo_gains.ctypes.data,
        )
        return np.clip(controls, problem.action_ranges[:, 0], problem.action_ranges[:, 1])
