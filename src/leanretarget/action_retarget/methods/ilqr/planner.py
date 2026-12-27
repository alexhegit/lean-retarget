"""iLQR over the whole trajectory: nonlinear rollouts, local backward sweeps, line search."""

import time
from dataclasses import asdict

import numpy as np

from leanretarget.action_retarget.evaluate import tracking_errors
from leanretarget.action_retarget.methods.ilqr.components import Feedback, Rollout, StageTerms
from leanretarget.action_retarget.methods.ilqr.objective import ControlAcceleration
from leanretarget.action_retarget.methods.ilqr.options import ILQROptions
from leanretarget.action_retarget.objective import TrackingObjective
from leanretarget.action_retarget.problem import ActionProblem
from leanretarget.action_retarget.result import ActionRetargetResult, PlanStats
from leanretarget.action_retarget.world import MujocoWorld


class ILQRPlanner:
    """Box-constrained iLQR; the compiled components are passed in.

    Feedback is used during the nonlinear search only; the result is an offline
    action sequence, not a deployed feedback controller.
    """

    def __init__(self, options: ILQROptions, rollout, linearizer, backward, seed):
        self.options = options
        self.rollout, self.linearizer, self.backward, self.seed = (
            rollout,
            linearizer,
            backward,
            seed,
        )
        self.objective = TrackingObjective.from_options(options)
        self.acceleration = ControlAcceleration(options.control_acceleration_weight)

    @staticmethod
    def scales(problem: ActionProblem):
        """Physical units per scaled unit: 10 cm / 1 rad, and 1 m/s / 10 rad/s, by DOF unit."""
        scale = np.where(problem.layout.translation_dofs, 0.1, 1.0)
        return np.r_[scale, 10 * scale], scale.copy()

    def integral(self, result: ActionRetargetResult, problem: ActionProblem) -> dict:
        """Physical time integrals of tracking (terminal-weighted) and of control acceleration."""
        return {
            "tracking_integral": self.objective.integral(result, problem),
            "control_acceleration_cost": self.acceleration.integral(result, problem),
        }

    def plan(self, problem: ActionProblem, world: MujocoWorld) -> ActionRetargetResult:
        """Optimize from the current state of the world, which must be the reference start."""
        timestamps = problem.timestamps
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
            raise ValueError("iLQR requires finite increasing execution timestamps")
        self.acceleration.validate(problem)
        started = time.monotonic()
        stats = PlanStats()
        controls = np.clip(
            self.seed.generate(problem, world),
            problem.action_ranges[:, 0],
            problem.action_ranges[:, 1],
        )
        best = self._optimize(controls, problem, world, stats)
        stats.planning_seconds = time.monotonic() - started
        nq, nv = problem.layout.nq, problem.layout.nv
        result = ActionRetargetResult(
            timestamps.copy(),
            best.actions,
            best.states[:, :nq],
            best.states[:, nq : nq + nv],
            asdict(stats),
        )
        result.diagnostics.update(tracking_errors(result, problem, self.objective))
        result.diagnostics.update(self.integral(result, problem))
        return result

    def _error(self, states, problem: ActionProblem):
        width = problem.layout.nq + problem.layout.nv
        targets = np.c_[problem.reference_q, problem.reference_dq]
        return self.objective.error(states[:, :width], targets, problem)

    def _spans(self, problem: ActionProblem):
        """Time weight of every state after the first; the last carries the terminal weight."""
        spans = np.diff(problem.timestamps)
        spans[-1] *= self.objective.weights.terminal
        return spans

    def _cost(self, rolled: Rollout, problem: ActionProblem) -> float:
        """Physical objective J: integrated tracking plus acceleration."""
        error = self._error(rolled.states, problem)[1:]
        cost = self.objective.integrate(error, self._spans(problem), problem)
        return cost + self.acceleration.cost(rolled.states, rolled.actions, problem)

    def _terms(
        self, rolled: Rollout, state_scale, control_scale, solver_scale, problem
    ) -> StageTerms:
        """Stage derivatives in scaled augmented coordinates, as J / first interval."""
        spans = np.r_[0, np.diff(problem.timestamps)] * solver_scale
        spans[-1] *= self.objective.weights.terminal
        gradient, diagonal = self.objective.terms(
            self._error(rolled.states, problem), problem, spans
        )
        acceleration = self.acceleration.derivatives(
            rolled.states, rolled.actions, control_scale, solver_scale, problem
        )
        gradients = acceleration.gradients
        nx = gradient.shape[1]
        gradients[:, :nx] += gradient * state_scale[:nx]
        return StageTerms(
            gradients,
            diagonal * state_scale[:nx] * state_scale[:nx],
            acceleration.control_gradients,
            acceleration.coefficients,
            acceleration.factors,
        )

    def _optimize(self, controls, problem: ActionProblem, world, stats: PlanStats) -> Rollout:
        options, layout = self.options, problem.layout
        start = world.snapshot()
        best = self.rollout.simulate(problem, world, start, controls)
        cost = self._cost(best, problem)
        sx, su = self.scales(problem)
        sx = np.r_[sx, su, su]
        # Solver objective: J / first_dt. Line search compares physical J (equivalent under
        # positive scaling); predicted decreases and the stopping floor are converted back.
        solver_scale = 1 / (problem.timestamps[1] - problem.timestamps[0])
        regularization = options.regularization
        bounds = layout.dof_ranges(problem.action_ranges)
        for _ in range(options.iterations):
            stats.iterations += 1
            started = time.perf_counter()
            linearization = self.linearizer.linearize(problem, best.dynamics).scaled(sx, su)
            stats.linearization_seconds += time.perf_counter() - started
            stats.linearizations += len(best.actions)
            terms = self._terms(best, sx, su, solver_scale, problem)
            values = layout.tangent_values(best.actions)
            improved = converged = False
            # Reuse the same nominal dynamics across all regularization retries.
            for _retry in range(options.regularization_retries):
                try:
                    law = self.backward.solve(
                        linearization, terms, values, bounds, regularization, su
                    )
                except np.linalg.LinAlgError:
                    stats.backward_failures += 1
                else:
                    for exponent in range(options.line_search_steps):
                        alpha = 0.5**exponent
                        trial = self.rollout.simulate(
                            problem,
                            world,
                            start,
                            best.actions,
                            Feedback(law, best.states, (sx, su), alpha),
                        )
                        trial_cost = np.inf if trial is None else self._cost(trial, problem)
                        if trial is not None and trial_cost < cost:
                            decrease = cost - trial_cost
                            predicted = (
                                -(alpha * law.expected_linear + alpha**2 * law.expected_quadratic)
                                / solver_scale
                            )
                            stats.updates.append(
                                {
                                    "before": cost,
                                    "after": trial_cost,
                                    "alpha": alpha,
                                    "regularization": regularization,
                                    "actual_decrease": decrease,
                                    "predicted_decrease": predicted,
                                    "improvement_ratio": decrease / predicted
                                    if predicted > 0
                                    else None,
                                }
                            )
                            converged = decrease <= options.relative_tolerance * max(
                                cost, 1e-12 / solver_scale
                            )
                            cost, best = trial_cost, trial
                            stats.accepted_updates += 1
                            improved = True
                            regularization = max(options.min_regularization, regularization / 10)
                            break
                        stats.rejected_updates += 1
                    if improved:
                        break
                stats.regularization_retries += 1
                regularization *= 10
                if regularization > options.max_regularization:
                    break
            if not improved or converged:
                break
        world.restore(start)
        return best
