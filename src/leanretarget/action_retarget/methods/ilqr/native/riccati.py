"""Native Riccati sweep with the same projected-Newton box QP as the Python solver."""

import numpy as np

from leanretarget.action_retarget.methods.ilqr.components import (
    ControlLaw,
    Linearization,
    StageTerms,
)


class NativeRiccati:
    """One C sweep per backward block; gains stay packed for the native rollout."""

    def __init__(self, library):
        self.compact_riccati = library.compact_riccati

    def _solve_block(
        self,
        a,
        b,
        gradients,
        diagonal,
        ugrad,
        coefficients,
        factors,
        controls,
        bounds,
        regularization,
    ):
        horizon, p, _ = a.shape
        n = controls.shape[1]
        arrays = [
            np.ascontiguousarray(x, dtype=np.float64)
            for x in (a, b, gradients, diagonal, ugrad, coefficients, factors, controls, bounds)
        ]
        steps = np.empty((horizon, n))
        gains = np.empty((horizon, n, p + 2 * n))
        predicted = np.zeros(2)
        status = self.compact_riccati(
            horizon,
            p,
            n,
            *[x.ctypes.data for x in arrays],
            regularization,
            steps.ctypes.data,
            gains.ctypes.data,
            predicted.ctypes.data,
        )
        if status:
            raise np.linalg.LinAlgError(f"native Riccati/box QP failed: {status}")
        return steps, gains, *predicted

    def solve(
        self,
        linearization: Linearization,
        terms: StageTerms,
        controls: np.ndarray,
        bounds: np.ndarray,
        regularization: float,
        control_scale: np.ndarray,
    ) -> ControlLaw:
        nx = terms.diagonal.shape[1]
        nu = controls.shape[1]
        feedforward = np.zeros_like(controls)
        groups = []
        d1 = d2 = 0.0
        for block in linearization.blocks:
            x, u = block.state, block.control
            z = np.r_[x, nx + u, nx + nu + u]
            k, gain, dd1, dd2 = self._solve_block(
                block.a,
                block.b,
                np.ascontiguousarray(terms.gradients[:, z]),
                np.ascontiguousarray(terms.diagonal[:, x]),
                np.ascontiguousarray(terms.control_gradients[:, u]),
                terms.coefficients,
                np.ascontiguousarray(terms.factors[:, u]),
                np.ascontiguousarray(controls[:, u] / control_scale[u]),
                np.ascontiguousarray(bounds[u] / control_scale[u, None]),
                regularization,
            )
            feedforward[:, u] = k
            groups.append((z, u, gain))
            d1 += dd1
            d2 += dd2
        return ControlLaw(feedforward, tuple(groups), d1, d2)
