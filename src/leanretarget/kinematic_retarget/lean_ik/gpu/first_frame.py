# Matrix symbols follow the QP notation.
# ruff: noqa: N803, N806
"""Frame-zero elastic SQP with scaled box steps and nonlinear merit acceptance."""

import numpy as np
import torch
import warp as wp

from .accept import GpuSolveError
from .lazy import LazyRows
from .model import translation_columns
from .qp import solve_ipm
from .step import qp_failed


def solve_first_frame(
    model, collision, geometry, opt, low, high, reference, lam, options, *, tolerance,
):
    """Keep every accepted step bounded; never finish with an unbounded projection.

    One nonnegative slack bounds the maximum collision violation. This keeps
    the elastic QP small even with thousands of collision pairs. FK, objective,
    collision queries and QP algebra stay on the GPU.
    """
    n = len(opt)
    device = model.device
    scale = torch.full_like(low, options["angular_step_rad"])
    translation = translation_columns(model.data)
    scale[torch.as_tensor(translation, device=device, dtype=torch.int64)] = (
        options["translation_step_m"]
    )
    distance_scale = options["translation_step_m"]
    penalty = options["collision_penalty"]
    radius = 1.0
    indices = torch.zeros(1, device=device, dtype=torch.int64)
    eye = torch.eye(n, device=device, dtype=torch.float64)[None]
    rows = LazyRows(collision)

    def evaluate():
        model.forward()
        collision.query()
        collision.check()
        distances = wp.to_torch(collision.certificates)[0]
        violation = (-distances - collision.penetration_tolerance).clamp_min(0).amax()
        cost = geometry.frame_cost(model, indices)[0] + lam[0] * geometry.motion_cost(
            model.q[:, opt] - reference
        )[0]
        values = torch.stack([cost, violation, distances.amin()]).cpu().numpy()
        if not np.isfinite(values).all():
            raise GpuSolveError("First-frame nonlinear query is not finite")
        return tuple(float(value) for value in values)

    cost, violation, distance = evaluate()
    # Near the collision boundary small accepted steps can still end one step outside it;
    # keep the cheapest feasible iterate to return if the final one is infeasible.
    best = (cost, model.q.clone()) if violation <= tolerance else None
    history = []
    status = "iteration_limit"
    for iteration in range(options["max_iterations"]):
        current = model.q.clone()
        P, c, constant = geometry.quadratic(model, indices)
        displacement = current[:, opt] - reference
        P = P + 2 * lam[:, None, None] * eye * geometry.metric
        c = c + 2 * lam[:, None] * geometry.metric * displacement
        constant = constant + lam * geometry.motion_cost(displacement)
        near = (wp.to_torch(collision.distance)[0] <= collision.threshold).nonzero().T
        A, lower = rows.gather(near)
        # Work in dimensionless step/slack coordinates for the inner QP.
        H = torch.zeros((1, n + 1, n + 1), device=device, dtype=torch.float64)
        H[:, :n, :n] = P * scale[None, :, None] * scale[None, None, :]
        H[:, -1, -1] = 1e-10
        linear = torch.cat([c * scale, c.new_full((1, 1), penalty * distance_scale)], -1)
        constraints = torch.cat([A * scale / distance_scale,
                                 torch.ones_like(lower[:, :, None])], -1)
        bound = lower / distance_scale
        lo = torch.cat([
            ((low - current[0, opt]) / scale).clamp_min(-radius), scale.new_zeros(1),
        ])[None]
        hi = torch.cat([
            ((high - current[0, opt]) / scale).clamp_max(radius), scale.new_full((1,), torch.inf),
        ])[None]
        step, stats = solve_ipm(
            H, linear, constraints, bound, lo, hi, iterations=64, early_exit=True,
        )
        if bool(qp_failed(step, stats)[0]):
            raise GpuSolveError("First-frame elastic QP failed KKT checks")
        delta = step[:, :n] * scale
        local_cost = constant + (c * delta).sum(-1) + (
            0.5 * (delta * (P @ delta[:, :, None]).squeeze(-1)).sum(-1)
        )
        linear_violation = (lower - (A @ delta[:, :, None]).squeeze(-1)).clamp_min(0)
        predicted_violation = float(linear_violation.amax()) if lower.numel() else 0.0
        predicted = cost - float(local_cost[0]) + penalty * (violation - predicted_violation)
        scaled_step = float(step[:, :n].abs().amax())
        model.q[:, opt] = current[:, opt] + delta
        trial_cost, trial_violation, trial_distance = evaluate()
        actual = cost + penalty * violation - trial_cost - penalty * trial_violation
        ratio = actual / predicted if predicted > 0 else -np.inf
        accepted = actual > 0 and ratio >= 0.1
        record = dict(iteration=iteration + 1, accepted=accepted, radius=radius,
                      scaled_step=scaled_step, predicted_reduction=predicted,
                      actual_reduction=actual, cost=trial_cost,
                      maximum_violation_m=trial_violation, minimum_distance_m=trial_distance)
        history.append(record)
        if accepted:
            previous_cost = cost
            cost, violation, distance = trial_cost, trial_violation, trial_distance
            if violation <= tolerance and (best is None or cost < best[0]):
                best = (cost, model.q.clone())
            if ratio > 0.75 and scaled_step > 0.8 * radius:
                radius = min(options["max_radius"], 2 * radius)
            elif ratio < 0.25:
                radius *= 0.5
            if (violation <= tolerance and scaled_step <= options["step_tolerance"]
                    and abs(previous_cost - cost) <= options["cost_tolerance"]):
                # A tiny trust-constrained step is a stopping criterion, not a
                # certificate of stationarity for the nonlinear problem.
                status = "small_step"
                break
        else:
            model.q.copy_(current)
            cost, violation, distance = evaluate()
            if (violation <= tolerance and scaled_step <= options["step_tolerance"]
                    and abs(predicted) <= options["cost_tolerance"]):
                status = "small_step"
                break
            radius *= 0.5
        if radius < 1e-4:
            status = "stalled"
            break
    returned = "final"
    if violation > tolerance and best is not None:
        model.q.copy_(best[1])
        cost, violation, distance = evaluate()
        returned = "best_feasible"
    if violation > tolerance:
        raise GpuSolveError(
            f"First-frame trust region {status} with {violation:.6g} m collision violation"
        )
    summary = dict(status=status, returned_iterate=returned, iterations=len(history),
                   accepted_steps=sum(row["accepted"] for row in history),
                   maximum_violation_m=violation, history=history)
    print(f"lean_ik first-frame trust region: {status}, {len(history)} QPs, cost={cost:.8g}, "
          f"{returned} iterate", flush=True)
    return distance, cost, len(history), summary
