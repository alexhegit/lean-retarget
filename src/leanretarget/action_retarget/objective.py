"""The tracking objective: weights, cost and local quadratic terms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from leanretarget.action_retarget.problem import ActionProblem


@dataclass(frozen=True)
class TrackingWeights:
    # Per finger joint and rad^2; a tracked DOF weighs joint_position / scale**2.
    joint_position: float = 0.02 / 22
    # Per finger joint and (rad/s)^2; a tracked DOF weighs joint_velocity / scale**2.
    joint_velocity: float = 1e-5 / 56
    terminal: float = 1.0  # Multiplier on the final tracking sample.

    @classmethod
    def from_options(cls, options):
        """Read the flat ``*_weight`` fields of a method options dataclass."""
        return cls(
            joint_position=options.joint_position_weight,
            joint_velocity=options.joint_velocity_weight,
            terminal=options.terminal_weight,
        )


class TrackingObjective:
    def __init__(self, weights: TrackingWeights | None = None):
        self.weights = weights or TrackingWeights()

    @classmethod
    def from_options(cls, options) -> TrackingObjective:
        """Build from a method options dataclass carrying flat ``*_weight`` fields."""
        return cls(TrackingWeights.from_options(options))

    def state_weights(self, problem: ActionProblem) -> np.ndarray:
        """Weights of the position and then the velocity error of every DOF.

        A tracked DOF weighs ``joint_position / scale**2`` in position and
        ``joint_velocity / scale**2`` in velocity, with the robot's
        ``action_retarget_position`` and ``action_retarget_velocity`` scales; untracked
        (parked) DOFs weigh zero.
        """
        nv = problem.layout.nv
        tracked = np.concatenate([np.asarray(ids, dtype=np.intp)
                                  for ids in problem.component_indices])
        weights = np.zeros(2 * nv)
        for offset, scales, weight, use in (
            (0, problem.tracking_scales, self.weights.joint_position, "position"),
            (nv, problem.velocity_scales, self.weights.joint_velocity, "velocity"),
        ):
            if scales is None or np.shape(scales) != (nv,):
                raise ValueError(
                    f"action tracking needs one robot.joint_scales.action_retarget_{use} "
                    "scale per DOF"
                )
            if not np.isfinite(scales).all() or np.any(np.asarray(scales) <= 0):
                raise ValueError(f"action {use} tracking scales must be positive and finite")
            weights[offset + tracked] = weight / np.asarray(scales)[tracked] ** 2
        return weights

    def error(self, states, targets, problem: ActionProblem):
        """State difference in DOF coordinates: tangent errors for pose joints."""
        nq = problem.layout.nq
        return np.concatenate(
            (
                problem.layout.difference(states[..., :nq], targets[..., :nq]),
                states[..., nq:] - targets[..., nq:],
            ),
            axis=-1,
        )

    def cost(self, error, problem: ActionProblem) -> np.ndarray:
        """Weighted squared tracking error of every sample."""
        return error**2 @ self.state_weights(problem)

    def integrate(self, error, sample_weights, problem: ActionProblem) -> float:
        """The cost summed over samples, e.g. integrated over time."""
        return float(sample_weights @ self.cost(error, problem))

    def terms(self, error, problem: ActionProblem, sample_weights):
        """Stage gradient and Hessian diagonal in physical DOF coordinates.

        ``sample_weights`` carries each sample's time span and terminal multiplier.
        """
        weights = self.state_weights(problem)
        return 2 * weights * error * sample_weights[:, None], 2 * weights * sample_weights[:, None]

    def integral(self, result, problem: ActionProblem) -> float:
        """Physical time integral of a saved result's tracking error, terminal-weighted."""
        error = self.error(
            np.c_[result.qpos, result.qvel],
            np.c_[problem.reference_q, problem.reference_dq],
            problem,
        )
        spans = np.diff(problem.timestamps).copy()
        spans[-1] *= self.weights.terminal
        return self.integrate(error[1:], spans, problem)
