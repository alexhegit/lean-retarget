"""Native feedback rollout; retains MuJoCo integration and solver state."""

import ctypes

import numpy as np

from leanretarget.action_retarget.methods.ilqr.components import Feedback, Rollout
from leanretarget.action_retarget.problem import ActionProblem
from leanretarget.action_retarget.scene.topology import independent_coordinates
from leanretarget.action_retarget.world import MujocoWorld


class NativeRollout:
    """Whole-trajectory feedback rollout in one C call on a MujocoWorld.

    States are augmented with the two previous controls. The first substep of
    every control interval captures the mass matrix and active constraint
    diagonal of each independent tree for the captured linearizer.
    """

    def __init__(self, library):
        self.rollout_function = library.feedback_rollout
        self._capture = None

    def _capture_groups(self, problem):
        if self._capture is None or self._capture[0] is not problem:
            groups = [q for q, _ in independent_coordinates(problem)]
            self._capture = (
                problem,
                np.asarray([len(q) for q in groups], dtype=np.int32),
                np.concatenate(groups).astype(np.int32),
            )
        return self._capture[1:]

    def simulate(
        self,
        problem: ActionProblem,
        world: MujocoWorld,
        start: dict,
        controls: np.ndarray,
        feedback: Feedback | None = None,
    ) -> Rollout | None:
        """Roll out from the snapshot ``start``; ``None`` when a trial with feedback diverges."""
        world.restore(start)
        controls = np.ascontiguousarray(controls, dtype=np.float64)
        count, nu = controls.shape
        nq, nv = world.model.nq, world.model.nv
        if nu != nq:
            raise ValueError("native rollout actions must have the robot qpos layout")
        previous = np.zeros((2, nu))  # No control precedes the trajectory.
        states = np.empty((count + 1, nq + nv + 2 * nu))
        actions = np.empty_like(controls)
        warm = np.empty((count + 1, nv))  # Written by the kernel, not used here.
        steps = np.ascontiguousarray(problem.control_substeps[:count], dtype=np.int32)
        groups = feedback.law.feedback if feedback is not None else ()
        sizes = np.asarray([(len(u), len(z)) for z, u, _ in groups], dtype=np.int32)
        zi = (
            np.concatenate([z for z, _, _ in groups]).astype(np.int32)
            if groups
            else np.zeros(0, dtype=np.int32)
        )
        ui = (
            np.concatenate([u for _, u, _ in groups]).astype(np.int32)
            if groups
            else np.zeros(0, dtype=np.int32)
        )
        matrices = [np.ascontiguousarray(gain) for _, _, gain in groups]
        matrix_pointers = (ctypes.c_void_p * len(matrices))(*[g.ctypes.data for g in matrices])
        arrays = [
            controls,
            feedback.nominal if feedback is not None else None,
            feedback.law.feedforward if feedback is not None else None,
            *(feedback.scales if feedback is not None else (None, None)),
            problem.action_ranges,
        ]
        arrays = [
            np.ascontiguousarray(array, dtype=np.float64) if array is not None else None
            for array in arrays
        ]
        pointers = [array.ctypes.data if array is not None else None for array in arrays]
        capture_sizes, capture_indices = self._capture_groups(problem)
        width = int((capture_sizes * (capture_sizes + 3)).sum())
        dynamics = np.empty((count, width))
        servo_joints, servo_gains = problem.layout.servo_arrays()
        status = self.rollout_function(
            world.model._address,
            world.data._address,
            count,
            steps.ctypes.data,
            *pointers[:3],
            matrix_pointers,
            len(groups),
            sizes.ctypes.data,
            zi.ctypes.data,
            ui.ctypes.data,
            *pointers[3:],
            feedback.alpha if feedback is not None else 1.0,
            previous.ctypes.data,
            states.ctypes.data,
            actions.ctypes.data,
            warm.ctypes.data,
            len(capture_sizes),
            capture_sizes.ctypes.data,
            capture_indices.ctypes.data,
            dynamics.ctypes.data,
            problem.ctrl_columns.ctypes.data,
            len(servo_joints),
            servo_joints.ctypes.data,
            servo_gains.ctypes.data,
        )
        if status:
            if feedback is None:
                raise RuntimeError(f"native nominal rollout failed: {status}")
            return None
        return Rollout(states, actions, dynamics)
