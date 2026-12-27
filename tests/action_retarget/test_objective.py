"""Tracking objective: one set of weights behind the cost, its terms and its integral."""

import numpy as np
import pytest
from tests.action_retarget.scenes import make_problem

from leanretarget.action_retarget.objective import TrackingObjective, TrackingWeights


def test_terms_are_derivatives_of_the_cost(tmp_path):
    problem = make_problem(tmp_path, 6)
    objective = TrackingObjective(TrackingWeights(joint_position=0.003, joint_velocity=0.2))
    spans = np.full(7, 0.02)
    spans[-1] *= 1.7
    rng = np.random.default_rng(7)
    states = rng.normal(size=(7, 32)) * 0.2
    targets = rng.normal(size=(7, 32)) * 0.1
    error = objective.error(states, targets, problem)
    gradient, diagonal = objective.terms(error, problem, spans)
    # Gradient and Hessian agree with differences of the cost.
    direction = rng.normal(size=32)
    eps = 1e-6
    moved = [
        spans * objective.cost(error + sign * eps * direction, problem) for sign in (1, -1)
    ]
    np.testing.assert_allclose((moved[0] - moved[1]) / (2 * eps), gradient @ direction, atol=1e-8)
    plus, _ = objective.terms(error + eps * direction, problem, spans)
    minus, _ = objective.terms(error - eps * direction, problem, spans)
    np.testing.assert_allclose((plus - minus) / (2 * eps), diagonal * direction, atol=1e-9)
    np.testing.assert_allclose(gradient, diagonal * error, rtol=1e-12)
    # Only the time-weighted final sample carries the terminal multiplier.
    np.testing.assert_allclose(diagonal[-1] / diagonal[-2], np.full(32, 1.7))


def test_weights_follow_robot_scales_and_read_flat_options(tmp_path):
    class Options:
        joint_position_weight, joint_velocity_weight, terminal_weight = 0.3, 0.2, 1.5

    assert TrackingObjective.from_options(Options()).weights == TrackingWeights(
        joint_position=0.3, joint_velocity=0.2, terminal=1.5
    )
    # Every tracked DOF weighs weight / scale**2, whatever its place in the hand, in position
    # and in velocity with their own scales.
    problem = make_problem(tmp_path, 3)
    nv = problem.reference_dq.shape[1]
    problem.tracking_scales = np.linspace(0.1, 1.6, nv)
    problem.velocity_scales = np.linspace(2.0, 0.5, nv)
    problem.component_indices = (problem.component_indices[1],)  # One hand parked.
    objective = TrackingObjective(TrackingWeights(joint_position=0.5, joint_velocity=0.25))
    weights = objective.state_weights(problem)
    tracked = problem.component_indices[0]
    np.testing.assert_allclose(weights[tracked], 0.5 / problem.tracking_scales[tracked] ** 2)
    np.testing.assert_allclose(
        weights[nv + tracked], 0.25 / problem.velocity_scales[tracked] ** 2
    )
    assert not np.delete(weights[:nv], tracked).any()
    assert not np.delete(weights[nv:], tracked).any()
    for field, use in (("tracking_scales", "position"), ("velocity_scales", "velocity")):
        missing = make_problem(tmp_path / field, 3)
        setattr(missing, field, None)
        with pytest.raises(ValueError, match=f"action_retarget_{use}"):
            TrackingObjective().state_weights(missing)


def test_integral_is_time_integrated_error_with_terminal_multiplier(tmp_path):
    from leanretarget.action_retarget.result import ActionRetargetResult

    problem = make_problem(tmp_path, 5)
    objective = TrackingObjective(TrackingWeights(terminal=2.0))
    result = ActionRetargetResult(
        problem.timestamps,
        problem.nominal_controls,
        problem.reference_q + 0.1,
        problem.reference_dq,
        {},
    )
    spans = np.diff(problem.timestamps).copy()
    spans[-1] *= 2
    expected = sum(spans * 0.01 * objective.state_weights(problem)[:16].sum())
    assert objective.integral(result, problem) == pytest.approx(expected, rel=1e-12)
