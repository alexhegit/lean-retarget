"""Control acceleration smoothing: integrated squared acceleration of three controls."""

import numpy as np

from leanretarget.action_retarget.methods.ilqr.components import StageTerms
from leanretarget.action_retarget.problem import ActionProblem


class ControlAcceleration:
    """Integrated squared acceleration of three chronological physical controls.

    This measures sample curvature, not the derivative of a ZOH signal, and is
    scaled per joint by ``joint_position_scales``.
    """

    def __init__(self, weight: float):
        self.weight = weight

    @property
    def enabled(self) -> bool:
        return self.weight > 0

    def validate(self, problem: ActionProblem):
        scales = problem.joint_position_scales
        if not self.enabled:
            return
        if (
            scales is None
            or np.shape(scales) != (problem.layout.nv,)
            or not np.isfinite(scales).all()
            or np.any(np.asarray(scales) <= 0)
        ):
            raise ValueError("control acceleration requires positive robot joint_position_scales")

    def _integrated(self, oldest, recent, current, h0, h1, scales, local) -> np.ndarray:
        """Integrated cost per sample: weight * support * mean_j (accel_j / scale_j)^2."""
        support = (h0 + h1) / 2
        oldest, recent, current = (
            local(oldest, recent),
            local(recent, recent),
            local(current, recent),
        )
        acceleration = (
            oldest / h0[:, None] - recent * (1 / h0 + 1 / h1)[:, None] + current / h1[:, None]
        ) / (support[:, None] * scales)
        return self.weight / current.shape[1] * (support @ (acceleration**2).sum(axis=1))

    def cost(self, states, actions, problem: ActionProblem) -> float:
        """Rollout cost; the two predecessors of a control sit in its state history."""
        if not self.enabled or len(actions) < 3:  # Two real predecessors are required.
            return 0.0
        width = problem.layout.nq + problem.layout.nv
        t = np.arange(2, len(actions))
        timestamps = problem.timestamps
        previous = states[:-1, width:].reshape(len(actions), 2, -1)[2:]
        return float(
            self._integrated(
                previous[:, 1],
                previous[:, 0],
                actions[2:],
                timestamps[t - 1] - timestamps[t - 2],
                timestamps[t] - timestamps[t - 1],
                problem.joint_position_scales,
                problem.layout.local,
            ).sum()
        )

    def integral(self, result, problem: ActionProblem) -> float:
        """Diagnostic integral of a saved result over its whole control sequence."""
        controls = result.controls
        if not self.enabled or len(controls) < 3:
            return 0.0
        spans = np.diff(problem.timestamps)
        return float(
            self._integrated(
                controls[:-2],
                controls[1:-1],
                controls[2:],
                spans[: len(controls) - 2],
                spans[1 : len(controls) - 1],
                problem.joint_position_scales,
                problem.layout.local,
            ).sum()
        )

    def stencil(self, problem: ActionProblem, index) -> tuple[np.ndarray, np.ndarray]:
        """Second-difference coefficients [recent, oldest, current] and their integrated support."""
        timestamps = problem.timestamps
        h0 = timestamps[index - 1] - timestamps[index - 2]
        h1 = timestamps[index] - timestamps[index - 1]
        support = (h0 + h1) / 2
        return np.c_[-1 / h0 - 1 / h1, 1 / h0, 1 / h1] / support[:, None], support

    def derivatives(
        self, states, controls, control_scale, solver_scale: float, problem
    ) -> StageTerms:
        """Gradients and the stencil of the acceleration stage cost, in scaled units.

        Returned as the acceleration part of ``StageTerms``: ``gradients`` holds
        the history rows (the caller adds them to the tracking rows), and the
        diagonal is all zero.
        """
        horizon, nu = len(controls), len(control_scale)
        nx = 2 * nu
        coefficients = np.zeros((horizon, 3))
        factors = np.zeros((horizon, nu))
        if self.enabled and horizon > 2:
            coefficients[2:], support = self.stencil(problem, np.arange(2, horizon))
            factors[2:] = (2 * self.weight * support / nu * solver_scale)[:, None] * (
                control_scale / problem.joint_position_scales
            ) ** 2
        local = problem.layout.local
        previous = states[:-1, problem.layout.nq + problem.layout.nv :].reshape(horizon, 2, -1)
        recent, oldest = previous[:, 0], previous[:, 1]
        recent, oldest, controls = (
            local(recent, recent),
            local(oldest, recent),
            local(controls, recent),
        )
        combination = (
            recent / control_scale * coefficients[:, 0, None]
            + oldest / control_scale * coefficients[:, 1, None]
            + controls / control_scale * coefficients[:, 2, None]
        )
        gradients = np.zeros((horizon + 1, nx + 2 * nu))
        gradients[:-1, nx : nx + nu] = factors * coefficients[:, 0, None] * combination  # recent
        gradients[:-1, nx + nu :] = factors * coefficients[:, 1, None] * combination  # oldest
        return StageTerms(
            gradients,
            np.zeros((horizon + 1, nx)),
            factors * coefficients[:, 2, None] * combination,
            coefficients,
            factors,
        )
