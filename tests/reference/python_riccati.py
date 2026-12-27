"""Dense Riccati recursion with a projected-Newton box QP: the oracle of the compiled sweep."""

import numpy as np

from leanretarget.action_retarget.methods.ilqr.components import (
    ControlLaw,
    Linearization,
    StageTerms,
)


def box_qp(hessian, gradient, lower, upper, *, tolerance=1e-9, max_iterations=100):
    """Projected Newton solve of a strictly convex box QP, including coupling.

    Return the step and its free set after checking the projected KKT residual.
    Active variables can leave their bounds when the gradient points inward.
    """
    np.linalg.cholesky(hessian)
    step = np.clip(np.zeros_like(gradient), lower, upper)
    for _ in range(max_iterations):
        grad = gradient + hessian @ step
        active = ((step <= lower + 1e-12) & (grad >= 0)) | ((step >= upper - 1e-12) & (grad <= 0))
        free = ~active
        residual = step - np.clip(step - grad, lower, upper)
        if np.max(np.abs(residual)) <= tolerance:
            return step, free
        direction = np.zeros_like(step)
        direction[free] = np.linalg.solve(hessian[np.ix_(free, free)], -grad[free])
        # Projection can change the active set; Armijo uses the actual move.
        value = gradient @ step + 0.5 * step @ hessian @ step
        for exponent in range(30):
            candidate = np.clip(step + 0.5**exponent * direction, lower, upper)
            move = candidate - step
            trial = gradient @ candidate + 0.5 * candidate @ hessian @ candidate
            if trial <= value + 1e-4 * grad @ move + 1e-15:
                step = candidate
                break
        else:
            raise np.linalg.LinAlgError("box QP line search failed")
    raise np.linalg.LinAlgError("box QP did not satisfy KKT within its iteration limit")


def backward_pass(
    a,
    b,
    gradients,
    hessians,
    controls,
    bounds,
    regularization,
    control_gradients: np.ndarray | None = None,
    control_hessians: np.ndarray | None = None,
    cross_hessians: np.ndarray | None = None,
):
    """Riccati recursion with direct control cost and u/state cross derivatives."""
    horizon, nu = controls.shape
    nx = a.shape[-1]
    feedforward = np.empty((horizon, nu))
    feedback = np.empty((horizon, nu, nx))
    value_x, value_xx = gradients[-1].copy(), hessians[-1].copy()
    expected_linear = expected_quadratic = 0.0
    for index in reversed(range(horizon)):
        ax, bu = a[index], b[index]
        qx = gradients[index] + ax.T @ value_x
        qu = bu.T @ value_x
        qxx = hessians[index] + ax.T @ value_xx @ ax
        qux = bu.T @ value_xx @ ax
        quu = bu.T @ value_xx @ bu
        if control_gradients is not None and control_hessians is not None:
            qu += control_gradients[index]
            quu += control_hessians[index]
            if cross_hessians is not None:
                qux += cross_hessians[index]
        quu = (quu + quu.T) / 2
        regularized = quu + regularization * np.eye(nu)
        k, free = box_qp(
            regularized, qu, bounds[:, 0] - controls[index], bounds[:, 1] - controls[index]
        )
        gain = np.zeros((nu, nx))
        gain[free] = np.linalg.solve(regularized[np.ix_(free, free)], -qux[free])
        feedforward[index], feedback[index] = k, gain
        expected_linear += qu @ k
        expected_quadratic += 0.5 * k @ quu @ k
        value_x = qx + gain.T @ qu + qux.T @ k + gain.T @ quu @ k
        value_xx = qxx + gain.T @ qux + qux.T @ gain + gain.T @ quu @ gain
        value_xx = (value_xx + value_xx.T) / 2
    return feedforward, feedback, expected_linear, expected_quadratic


class PythonRiccati:
    """Assemble the dense augmented recursion and solve it."""

    def solve(
        self,
        linearization: Linearization,
        terms: StageTerms,
        controls: np.ndarray,
        bounds: np.ndarray,
        regularization: float,
        control_scale: np.ndarray,
    ) -> ControlLaw:
        horizon, nu = controls.shape
        nx = terms.diagonal.shape[1]
        nz = nx + 2 * nu
        a = np.zeros((horizon, nz, nz))
        b = np.zeros((horizon, nz, nu))
        for block in linearization.blocks:
            a[:, block.state[:, None], block.state] = block.a
            b[:, block.state[:, None], block.control] = block.b
        # History shift: z' = A z + B u appends the applied control and drops the oldest.
        a[:, nx + nu :, nx : nx + nu] = np.eye(nu)
        b[:, nx : nx + nu] = np.eye(nu)
        hessians = np.zeros((horizon + 1, nz, nz))
        hessians[:, np.arange(nx), np.arange(nx)] = terms.diagonal
        control_hessians = np.zeros((horizon, nu, nu))
        cross = np.zeros((horizon, nu, nz))
        joints = np.arange(nu)
        recent, oldest = nx + joints, nx + nu + joints
        c, f = terms.coefficients, terms.factors
        hessians[:-1, recent, recent] += f * c[:, 0, None] ** 2
        hessians[:-1, oldest, oldest] += f * c[:, 1, None] ** 2
        coupling = f * c[:, 0, None] * c[:, 1, None]
        hessians[:-1, recent, oldest] += coupling
        hessians[:-1, oldest, recent] += coupling
        control_hessians[:, joints, joints] = f * c[:, 2, None] ** 2
        cross[:, joints, recent] = f * c[:, 2, None] * c[:, 0, None]
        cross[:, joints, oldest] = f * c[:, 2, None] * c[:, 1, None]
        k, gain, d1, d2 = backward_pass(
            a,
            b,
            terms.gradients,
            hessians,
            controls / control_scale,
            bounds / control_scale[:, None],
            regularization,
            terms.control_gradients,
            control_hessians,
            cross,
        )
        return ControlLaw(k, ((np.arange(nz), np.arange(nu), gain),), d1, d2)
