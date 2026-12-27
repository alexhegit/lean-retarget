"""iLQR: independent quadratic solutions, line search and control smoothing.

The planner runs here on a linear robot through small Python components, with the Python
oracle of the compiled backward sweep.
"""

import mujoco
import numpy as np
import pytest
from tests.action_retarget.scenes import wrist_tracking
from tests.reference.python_riccati import PythonRiccati

from leanretarget.action_retarget.methods.ilqr.components import Block, Linearization, Rollout
from leanretarget.action_retarget.methods.ilqr.objective import ControlAcceleration
from leanretarget.action_retarget.methods.ilqr.options import ILQROptions
from leanretarget.action_retarget.methods.ilqr.planner import ILQRPlanner
from leanretarget.action_retarget.problem import ActionProblem
from leanretarget.action_retarget.result import ActionRetargetResult

UNITS = ("m", "m", "m", "rad", "rad", "rad", "rad")
MODEL = mujoco.MjModel.from_xml_string(
    "<mujoco><worldbody>"
    + "".join(
        f'<body><joint type="{"slide" if unit == "m" else "hinge"}"/><geom size="0.1"/></body>'
        for unit in UNITS
    )
    + "</worldbody></mujoco>"
)


class LinearRobot:
    """``q' = q + u * substeps`` without velocity: rollout, linearization, seed and world."""

    def __init__(self, sign=1):
        self.sign = sign  # -1: a local model that points the wrong way.

    def snapshot(self):
        return {}

    def restore(self, start):
        pass

    def generate(self, problem, world):
        return problem.nominal_controls

    def simulate(self, problem, world, start, controls, feedback=None):
        states = np.zeros((len(controls) + 1, 28))
        actions = np.empty_like(controls)
        for index, action in enumerate(controls):
            if feedback is not None:
                (sx, su), law = feedback.scales, feedback.law
                delta = (states[index] - feedback.nominal[index]) / sx
                step = feedback.alpha * law.feedforward[index]
                for z, u, gain in law.feedback:
                    step[u] += gain[index] @ delta[z]
                action = action + su * step
            low, high = problem.action_ranges.T
            actions[index] = np.clip(action, low, high)
            states[index + 1] = np.r_[
                states[index, :7] + actions[index] * problem.control_substeps[index],
                np.zeros(7), actions[index], states[index, 14:21],
            ]
        return Rollout(states, actions, np.empty(0))

    def linearize(self, problem, dynamics):
        steps = problem.control_substeps
        a = np.tile(np.eye(14), (len(steps), 1, 1))
        b = np.zeros((len(steps), 14, 7))
        b[:, :7] = self.sign * steps[:, None, None] * np.eye(7)
        return Linearization((Block(np.arange(14), np.arange(7), a, b),))


def problem_fixture(moving=True):
    target = np.zeros((6, 7))
    if moving:
        target[:, 0] = np.arange(6) * 0.1
    return ActionProblem(
        model=MODEL,
        scene_xml=None,
        timestamps=np.arange(6.0),
        reference_q=target,
        reference_dq=np.zeros_like(target),
        nominal_controls=np.zeros((5, 7)),
        control_substeps=np.array([2, 2, 2, 2, 1]),
        component_indices=(np.arange(7),),
        **wrist_tracking((np.arange(7),), 7),
        action_names=("a",) * 7,
        action_units=UNITS,
        action_ranges=np.tile([-1.0, 1.0], (7, 1)),
        part_names=(),
        part_pose=np.zeros((0, 0, 7)),
        action_joint_names=("j",) * 7,
    )


def smoothing_problem():
    """Irregular clock and joint scales, with a moving wrist angle."""
    problem = problem_fixture()
    problem.timestamps = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9])
    problem.joint_position_scales = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    problem.reference_q[:, 3] = [0.0, 0.1, -0.1, 0.15, 0.2, 0.1]
    return problem


def plan(problem, sign=1, **options):
    robot = LinearRobot(sign)
    planner = ILQRPlanner(ILQROptions(**options), robot, robot, PythonRiccati(), robot)
    return planner.plan(problem, robot)


@pytest.mark.parametrize("moving", [False, True])
def test_line_search_only_accepts_improvements(moving):
    diagnostics = plan(problem_fixture(moving), regularization_retries=2).diagnostics
    for update in diagnostics["updates"]:
        assert update["after"] < update["before"]
    assert bool(diagnostics["accepted_updates"]) is moving
    assert diagnostics["tracking_cost"] < 1e-5


def test_bad_local_model_rejects_updates_and_keeps_the_seed():
    problem = problem_fixture()
    result = plan(problem, sign=-1, regularization_retries=2)
    np.testing.assert_array_equal(result.controls, problem.nominal_controls)
    np.testing.assert_array_equal(result.qpos, 0)
    assert result.diagnostics["accepted_updates"] == 0
    assert result.diagnostics["rejected_updates"] > 0


def test_acceleration_cost_of_a_rollout_is_the_integral_of_its_controls():
    problem = smoothing_problem()
    acceleration = ControlAcceleration(0.2)
    nu = 7
    actions = np.random.default_rng(5).normal(size=(5, nu)) * 0.1
    states = np.zeros((6, 14 + 2 * nu))
    for t in range(2, 6):
        states[t, 14 : 14 + nu] = actions[t - 1]
        states[t, 14 + nu :] = actions[t - 2]
    result = ActionRetargetResult(
        problem.timestamps, actions, np.zeros((6, 7)), np.zeros((6, 7)), {}
    )
    assert acceleration.cost(states, actions, problem) == pytest.approx(
        acceleration.integral(result, problem), rel=1e-12
    )


def test_acceleration_derivatives_match_the_cost():
    problem = smoothing_problem()
    nu, nx = 7, 14
    acceleration = ControlAcceleration(0.002)
    rng = np.random.default_rng(11)
    states = rng.normal(size=(6, nx + 2 * nu)) * 0.1
    actions = rng.normal(size=(5, nu)) * 0.1
    solver_scale, su = 1 / 0.2, np.full(nu, 0.1)
    terms = acceleration.derivatives(states, actions, su, solver_scale, problem)
    direction = rng.normal(size=actions.shape)
    eps = 1e-6
    plus = acceleration.cost(states, actions + eps * direction, problem)
    minus = acceleration.cost(states, actions - eps * direction, problem)
    gradient = ((terms.control_gradients / solver_scale) * (direction / su)).sum()
    np.testing.assert_allclose((plus - minus) / (2 * eps), gradient, atol=1e-9)
    # The history rows of the state carry the two previous controls.
    recent = states[:, nx : nx + nu] + eps * direction[0]
    moved_plus = states.copy()
    moved_plus[:, nx : nx + nu] = recent
    moved_minus = states.copy()
    moved_minus[:, nx : nx + nu] = states[:, nx : nx + nu] - eps * direction[0]
    finite = (
        acceleration.cost(moved_plus, actions, problem)
        - acceleration.cost(moved_minus, actions, problem)
    ) / (2 * eps)
    np.testing.assert_allclose(
        finite,
        ((terms.gradients[:, nx : nx + nu] / solver_scale) * (direction[0] / su)).sum(),
        atol=1e-9,
    )
    np.testing.assert_array_equal(terms.diagonal, 0)


def test_solver_matches_an_independent_condensed_solve():
    """Compare with a dense physical-coordinate solve over all controls at once.

    This exercises the scaled cross derivatives, the feedback, an irregular clock and a short
    final interval independently of the Riccati algebra.
    """
    weight, terminal = 0.002, 1.7
    problem = smoothing_problem()
    result = plan(
        problem, terminal_weight=terminal, control_acceleration_weight=weight,
        regularization=1e-12, min_regularization=1e-12,
    )
    horizon, nu = problem.nominal_controls.shape
    n, scales = horizon * nu, problem.joint_position_scales
    tracking = ILQROptions().joint_position_weight / problem.tracking_scales**2
    spans = np.diff(problem.timestamps)
    spans[-1] *= terminal
    sensitivity, hessian, gradient = np.zeros((nu, n)), np.zeros((n, n)), np.zeros(n)
    for k in range(horizon):
        sensitivity[:, k * nu : (k + 1) * nu] = np.eye(nu) * problem.control_substeps[k]
        weighted = 2 * spans[k] * sensitivity.T * tracking
        hessian += weighted @ sensitivity
        gradient -= weighted @ problem.reference_q[k + 1]
        if k < 2:
            continue
        h0, h1 = np.diff(problem.timestamps[k - 2 : k + 1])
        support, jacobian = (h0 + h1) / 2, np.zeros((nu, n))
        for index, coefficient in zip(range(k - 2, k + 1), [1 / h0, -1 / h0 - 1 / h1, 1 / h1]):
            jacobian[:, index * nu : (index + 1) * nu] = np.diag(coefficient / support / scales)
        hessian += 2 * weight * support / nu * jacobian.T @ jacobian
    expected = np.linalg.solve(hessian, -gradient).reshape(horizon, nu)
    assert np.abs(expected).max() > 0.01
    np.testing.assert_allclose(result.controls, expected, atol=2e-7)
    velocity = np.diff(result.controls, axis=0) / np.diff(problem.timestamps[:-1])[:, None]
    support = (problem.timestamps[2:-1] - problem.timestamps[:-3]) / 2
    acceleration = np.diff(velocity, axis=0) / support[:, None]
    expected_cost = weight * np.sum(support * np.mean((acceleration / scales) ** 2, axis=1))
    assert result.diagnostics["control_acceleration_cost"] == pytest.approx(expected_cost)


def test_smoothing_requires_scales_only_when_enabled():
    with pytest.raises(ValueError, match="joint_position_scales"):
        plan(problem_fixture(), control_acceleration_weight=1)
    assert plan(problem_fixture()).diagnostics["control_acceleration_cost"] == 0
