# Matrix symbols follow the QP notation.
# ruff: noqa: N806
"""Whole-trajectory mesh IK: joint SQP over all frames of the unchanged objective.

    J(q) = sum_t E_geometry(q_t) + first*||q_0 - q_initial||^2 + sum_t later_t*||q_t - q_{t-1}||^2
           + sum_t ||a_t||^2_W

with the original joint limits and every original convex collision pair at every frame. a_t is
the joint acceleration of interior frame t on the solve clock, weighted per joint; the term is
present only for robots with acceleration scales. The sequential solver minimizes each frame
given the previous one, which makes the temporal term act as a one-sided lag; minimizing J over
all frames together removes it.

One iteration, batched over all frames:
1. linearize the objective and the nearby collision pairs;
2. solve one QP that couples the frames through the temporal term (chain_qp);
3. evaluate the full step with the FP64 collision certificate. A frame that violates gets a
   second-order correction (projection onto the rows relinearized at the trial pose); only a
   frame that still violates has its own step halved;
4. accept if the actual objective decreased.
Every accepted trajectory satisfies the same certificate as the sequential solver, so the
feasible sequential result is a valid start and the result is never worse than it.
"""

import time

import numpy as np
import torch
import warp as wp

from .config import frame_motion_weights
from .gpu.chain_qp import acceleration_bands, pad_rows, solve_chain_qp
from .gpu.free_steps import FreeSteps
from .gpu.lazy import LazyRows
from .gpu.model import GpuModel
from .gpu.precision_source import configure_polytope_floor
from .objective import MeshGeometry

# Pairs closer than this get a linearized row.
ROW_DISTANCE_M = 0.005
# Rows ask for this clearance beyond the tolerance so that curvature does not immediately violate
# it; scaled down for pairs whose distance barely depends on the joints (row norm below the
# sensitivity), which would otherwise demand large motions.
ROW_CLEARANCE_M = 5e-5
ROW_SENSITIVITY = 0.02


class TrajectoryProblem:
    """Batched geometry, objective and collision queries over a complete trajectory."""

    def __init__(self, solver, *, batch_size):
        config = solver.config
        torch.cuda.set_device(config["gpu_device"])
        configure_polytope_floor(1e-22)
        from .gpu.precision import GpuPrecisionCollision

        self.exported, self.source = solver.exported, solver.source
        self.frames = len(self.source["human"])
        self.batch = min(batch_size, self.frames)
        self.model = GpuModel(self.exported, self.batch, device=config["gpu_device"], geom_soa=True)
        self.device = self.model.device
        self.geometry = MeshGeometry(solver, self.source, self.device, precise=True)
        self.collision = GpuPrecisionCollision(
            self.model,
            threshold=0.1,
            penetration_tolerance=config["penetration_tolerance_m"],
            refine_threshold=ROW_DISTANCE_M,
            pair_major=True,
            pair_storage=True,
            epa_capacity_per_world=128,
            worker_stride=32,
        )
        self.collision.certify = True
        self.lazy = LazyRows(self.collision)
        self.opt = self.tensor(self.exported["optimized_indices"], torch.int64)
        self.locked = self.tensor(self.source["locked"])
        self.initial = self.tensor(self.source["initial"][solver.optimized_indices])
        # Optimized free bodies step from their own pose in the locked positions.
        self.steps = FreeSteps(self.exported, self.device)
        self.start = self.tensor(self.source["initial"])
        self.low = self.tensor(solver.optimized_lower)
        self.high = self.tensor(solver.optimized_upper)
        smoothing = config["cost_weights"]["temporal_smoothing"]
        weights = self.tensor(
            frame_motion_weights(smoothing, getattr(solver, "timestamps", None), self.frames)
        )
        self.first = weights[0] * self.geometry.metric
        self.later = weights[1:, None] * self.geometry.metric  # one row per interval
        # The acceleration term needs its weight, the robot's per-joint scales and the clock.
        self.acceleration_weight = None
        weight = smoothing["acceleration"]
        metric = getattr(solver, "acceleration_metric", None)
        if weight > 0 and metric is not None and self.frames >= 3:
            clock = self.tensor(solver.timestamps)
            if clock.shape != (self.frames,) or not bool((clock[1:] > clock[:-1]).all()):
                raise ValueError("Joint optimization needs one increasing timestamp per frame")
            self.alpha, self.beta, self.e0, self.e1, self.e2 = acceleration_bands(clock)
            self.acceleration_weight = weight * self.tensor(metric)
        tolerance, margin = config["penetration_tolerance_m"], config["gpu_feasibility_tolerance_m"]
        self.accept = -tolerance - margin  # acceptance threshold of the sequential solver
        self.target = -tolerance - 0.1 * margin  # linearized rows aim here, plus the clearance
        self.trust_region = config["joint_optimization"]["trust_region"]
        limit = np.asarray(config["joint_step"], dtype=np.float64)
        if limit.shape != (len(solver.optimized_indices),) or not np.all(
            np.isfinite(limit) & (limit > 0)
        ):
            raise ValueError("joint_step must supply a positive finite length for each optimized joint")
        self.step_limit = self.tensor(limit)

    def tensor(self, value, dtype=torch.float64):
        return torch.as_tensor(value, device=self.device, dtype=dtype)

    def _load(self, poses, frames, *, jacobians):
        """Put one padded batch on the model and query every original collision pair."""
        pad = torch.arange(self.batch, device=self.device).clamp_max(len(frames) - 1)
        index = frames[pad]
        self.model.q.copy_(self.locked[index])
        self.model.q[:, self.opt] = poses[pad]
        self.model.forward(tracking_jacobians=jacobians)
        self.collision.query()
        self.collision.check()
        return index

    def evaluate(self, poses, frames):
        """Geometry cost and certified minimum signed distance of the given frames."""
        costs, distances = [], []
        for start in range(0, len(frames), self.batch):
            chunk = frames[start : start + self.batch]
            index = self._load(poses[start : start + self.batch], chunk, jacobians=False)
            costs.append(self.geometry.frame_cost(self.model, index)[: len(chunk)].clone())
            certificates = wp.to_torch(self.collision.certificates)[: len(chunk)]
            distances.append(certificates.min(-1).values.clone())
        return torch.cat(costs), torch.cat(distances)

    def linearize(self, poses, frames, *, objective=True):
        """Collision rows (frame slot, Jacobian, lower bound) and optionally the objective model."""
        H, G, C, slots, jacobians, bounds = [], [], [], [], [], []
        for start in range(0, len(frames), self.batch):
            chunk = frames[start : start + self.batch]
            index = self._load(poses[start : start + self.batch], chunk, jacobians=objective)
            if objective:
                P, c, constant = self.geometry.quadratic(self.model, index)
                H.append(P[: len(chunk)].clone())
                G.append(c[: len(chunk)].clone())
                C.append(constant[: len(chunk)].clone())
            near = wp.to_torch(self.collision.distance) < ROW_DISTANCE_M
            near[len(chunk) :] = False
            width = max(1, int(near.sum(-1).max()))
            order = torch.argsort(near.to(torch.int8), dim=1, descending=True, stable=True)
            order = order[:, :width]
            rows, _ = self.lazy.gather(order)
            slot, column = torch.nonzero(torch.gather(near, 1, order), as_tuple=True)
            rows = rows[slot, column]
            certificate = wp.to_torch(self.collision.certificates)[slot, order[slot, column]]
            clearance = ROW_CLEARANCE_M * (rows.norm(dim=1) / ROW_SENSITIVITY).clamp(max=1.0)
            moving = rows.abs().sum(1) > 1e-14
            slots.append(start + slot[moving])
            jacobians.append(rows[moving])
            bounds.append((self.target + clearance - certificate)[moving])
        collision = (torch.cat(slots), torch.cat(jacobians), torch.cat(bounds))
        return (torch.cat(H), torch.cat(G), torch.cat(C), collision) if objective else collision

    def geometry_terms(self, poses, frames):
        """The three weighted geometry contributions per frame, as in the sequential summary."""
        terms = []
        for start in range(0, len(frames), self.batch):
            chunk = frames[start : start + self.batch]
            index = self._load(poses[start : start + self.batch], chunk, jacobians=False)
            targets = self.geometry.at(index)
            terms.append(self.geometry.cost_terms(self.model.points, targets)[: len(chunk)].clone())
        return torch.cat(terms)

    def displacements(self, q):
        """Motion of frame 0 from the initial pose and of every later frame from its predecessor."""
        first, later = q[0] - self.initial, q[1:] - q[:-1]
        if self.steps:
            first = self.steps.replace(first, self.locked[0], q[0], self.start, self.initial)
            later = self.steps.replace(later, self.locked[1:], q[1:], self.locked[:-1], q[:-1])
        return first, later

    def second_difference(self, later):
        """Accelerations of the interior frames from the displacements between frames."""
        return self.alpha[:, None] * later[1:] - self.beta[:, None] * later[:-1]

    def acceleration_costs(self, later):
        """Acceleration cost of each interior frame."""
        return (self.acceleration_weight * self.second_difference(later).square()).sum(-1)

    def frame_costs(self, geometry, q):
        """Per-frame objective: geometry, incoming temporal edge and the frame's acceleration."""
        costs = geometry.clone()
        first, later = self.displacements(q)
        costs[0] += (self.first * first.square()).sum()
        costs[1:] += (self.later * later.square()).sum(-1)
        if self.acceleration_weight is not None:
            costs[1:-1] += self.acceleration_costs(later)
        return costs


def _step(problem, q, radius, threshold):
    """Propose a joint step and update each frame's trust radius after acceptance."""
    frames, n = q.shape
    low, high = problem.low, problem.high
    everything = torch.arange(frames, device=q.device)
    started = time.perf_counter()
    H, G, geometry, rows = problem.linearize(q, everything)
    cost = float(problem.frame_costs(geometry, q).sum())
    first, difference = problem.displacements(q)
    G[0] += 2 * problem.first * first
    G[1:] += 2 * problem.later * difference
    G[:-1] -= 2 * problem.later * difference
    diagonal = torch.full_like(q, 1e-8)
    diagonal[1:] += 2 * problem.later
    diagonal[:-1] += 2 * problem.later
    diagonal[0] += 2 * problem.first
    # Acceleration term: gradient 2W S'a; Hessian 2W S'S, its diagonal here and its bands in the QP.
    acceleration = None
    if problem.acceleration_weight is not None:
        weight = 2 * problem.acceleration_weight
        a = problem.second_difference(difference)
        G[2:] += weight * problem.alpha[:, None] * a
        G[1:-1] -= weight * (problem.alpha + problem.beta)[:, None] * a
        G[:-2] += weight * problem.beta[:, None] * a
        diagonal = diagonal + weight * problem.e0[:, None]
        acceleration = (weight, problem.e1, problem.e2)
    D = H + diagonal[:, None, :] * torch.eye(n, device=q.device, dtype=q.dtype)
    torch.cuda.synchronize(q.device)
    linearized = time.perf_counter()

    limit = radius[:, None] * problem.step_limit
    A, lower = pad_rows(*rows, frames)
    delta, qp = solve_chain_qp(
        D, 2 * problem.later, G, A, lower,
        torch.maximum(low - q, -limit), torch.minimum(high - q, limit),
        acceleration=acceleration,
    )
    torch.cuda.synchronize(q.device)
    solved = time.perf_counter()

    candidate = (q + delta).clamp(low, high)
    geometry, distance = problem.evaluate(candidate, everything)
    corrected = 0
    violating = torch.nonzero(distance < threshold).squeeze(-1)
    if len(violating):
        # Second-order correction: the smallest step in the model metric that satisfies the rows
        # relinearized at the trial pose. Without it, frames in contact creep along surfaces.
        poses = candidate[violating]
        A, lower = pad_rows(*problem.linearize(poses, violating, objective=False), len(violating))
        half = 0.5 * problem.step_limit
        correction, _ = solve_chain_qp(
            D[violating], 0.0, torch.zeros_like(poses), A, lower,
            torch.maximum(low - poses, -half), torch.minimum(high - poses, half), iterations=30,
        )
        trial = (poses + correction).clamp(low, high)
        trial_geometry, trial_distance = problem.evaluate(trial, violating)
        better = trial_distance > distance[violating]
        chosen = violating[better]
        candidate[chosen] = trial[better]
        geometry[chosen], distance[chosen] = trial_geometry[better], trial_distance[better]
        corrected = int((trial_distance[better] >= threshold[chosen]).sum())
    fraction = torch.ones(frames, device=q.device, dtype=q.dtype)
    new_cost, accepted = cost, False
    local_backtracks = global_backtracks = 0
    for attempt in range(14):
        violating = torch.nonzero(distance < threshold).squeeze(-1)
        if len(violating):  # only these frames change: shrink their own step
            local_backtracks += 1
            fraction[violating] *= 0.0 if attempt >= 8 else 0.5
            poses = (q[violating] + fraction[violating, None] * delta[violating]).clamp(low, high)
            candidate[violating] = poses
            geometry[violating], distance[violating] = problem.evaluate(poses, violating)
            continue
        new_cost = float(problem.frame_costs(geometry, candidate).sum())
        if np.isfinite(new_cost) and new_cost < cost - 1e-10:
            accepted = True
            break
        global_backtracks += 1
        fraction *= 0.5
        candidate = (q + fraction[:, None] * delta).clamp(low, high)
        geometry, distance = problem.evaluate(candidate, everything)
    predicted = ratio = None
    if accepted:
        # G includes all temporal gradients. Evaluate the geometry curvature and exact
        # temporal curvature on the delivered step, including corrections and backtracking.
        displacement = candidate - q
        curvature = (displacement * (H @ displacement.unsqueeze(-1)).squeeze(-1)).sum()
        temporal = (
            (problem.first * displacement[0].square()).sum()
            + (problem.later * (displacement[1:] - displacement[:-1]).square()).sum()
        )
        if problem.acceleration_weight is not None:
            temporal = temporal + problem.acceleration_costs(
                displacement[1:] - displacement[:-1]
            ).sum()
        predicted = -float((G * displacement).sum() + 0.5 * curvature + temporal)
        ratio = (cost - new_cost) / predicted if predicted > 0 else None
        region = problem.trust_region
        shrink = (fraction < 1) | (ratio is None or ratio < region["shrink_ratio"])
        near_boundary = (displacement.abs() >= region["boundary_fraction"] * limit).any(dim=1)
        grow = near_boundary & ~shrink & (ratio is not None and ratio > region["expand_ratio"])
        expanded = (region["expand_factor"] * radius).clamp(max=region["max_radius"])
        reduced = (region["shrink_factor"] * radius).clamp(min=region["min_radius"])
        radius = torch.where(grow, expanded, torch.where(shrink, reduced, radius))
    torch.cuda.synchronize(q.device)
    finished = time.perf_counter()
    summary = dict(
        cost=cost,
        new_cost=new_cost if accepted else cost,
        accepted=accepted,
        collision_rows=int(len(rows[2])),
        qp_iterations=qp["iterations"],
        full_step_frames=int((fraction == 1).sum()),
        corrected_frames=corrected,
        predicted_reduction=predicted,
        reduction_ratio=ratio,
        local_backtracks=local_backtracks,
        global_backtracks=global_backtracks,
        linearize_s=linearized - started,
        qp_s=solved - linearized,
        step_control_s=finished - solved,
    )
    if accepted and problem.steps:
        # The next iteration linearizes each free body at zero steps from its accepted pose.
        problem.steps.fold(problem.locked, candidate)
    return (candidate if accepted else q), radius, summary


def optimize_trajectory(solver, seed):
    """Refine a feasible trajectory; return poses, per-frame costs and distances, and a summary."""
    started = time.perf_counter()
    options = solver.config["joint_optimization"]
    problem = TrajectoryProblem(solver, batch_size=options["batch_size"])
    if seed.shape != (problem.frames, len(solver.optimized_indices)):
        raise ValueError("Joint optimization requires the complete sequential trajectory")
    q = problem.tensor(seed).clamp(problem.low, problem.high)
    everything = torch.arange(problem.frames, device=q.device)
    geometry, distance = problem.evaluate(q, everything)
    # The start already passed the sequential acceptance; a frame may sit a rounding error below
    # this query's threshold, so no frame is required to be better than its own start.
    threshold = distance.clamp(max=problem.accept)
    initial_objective = float(problem.frame_costs(geometry, q).sum())
    preparation_s = time.perf_counter() - started
    region = problem.trust_region
    radius = torch.full((problem.frames,), region["initial_radius"], device=q.device, dtype=q.dtype)
    history, decreases = [], []
    for _ in range(options["max_iterations"]):
        q, radius, step = _step(problem, q, radius, threshold)
        history.append(step)
        if not step["accepted"]:
            # Even the halved steps did not decrease the objective. Retry once with a smaller
            # box; much smaller boxes cannot reach the row clearance and make the QP infeasible.
            radius *= region["rejection_factor"]
            if float(radius.max()) < region["min_radius"]:
                break
            radius.clamp_(min=region["min_radius"])
            continue
        # Single decreases are bursty (a lagging frame catches up once its trust region has grown
        # back), so stop on the total over the last three accepted iterations.
        decreases.append(step["cost"] - step["new_cost"])
        if len(decreases) >= 3 and sum(decreases[-3:]) < options["cost_tolerance"]:
            break
    geometry, distance = problem.evaluate(q, everything)
    costs = problem.frame_costs(geometry, q)
    if not bool(torch.isfinite(q).all() & torch.isfinite(costs).all()):
        raise RuntimeError("Joint optimization produced non-finite values")
    if bool((distance < threshold).any()):
        raise RuntimeError(
            f"Joint optimization collision validation failed: {float(distance.min())}"
        )
    terms = problem.geometry_terms(q, everything)
    first, later = problem.displacements(q)
    acceleration_cost = 0.0
    if problem.acceleration_weight is not None:
        acceleration_cost = float(problem.acceleration_costs(later).sum())
    summary = dict(
        algorithm="chain_qp_sqp_with_second_order_correction",
        iterations=len(history),
        accepted_iterations=sum(step["accepted"] for step in history),
        initial_objective=initial_objective,
        objective=float(costs.sum()),
        geometry_cost=float(terms.sum()),
        temporal_cost=float(
            (problem.first * first.square()).sum() + (problem.later * later.square()).sum()
        ),
        acceleration_cost=acceleration_cost,
        geometry_cost_terms={
            name: dict(mean=float(values.mean()), maximum=float(values.max()))
            for name, values in zip(problem.geometry.term_names, terms.T, strict=True)
        },
        minimum_signed_distance_lower_bound_m=float(distance.min()),
        preparation_s=preparation_s,
        linearize_s=sum(step["linearize_s"] for step in history),
        qp_s=sum(step["qp_s"] for step in history),
        step_control_s=sum(step["step_control_s"] for step in history),
        total_s=time.perf_counter() - started,
        history=history,
    )
    if problem.geometry.posture is not None:
        per_joint = (problem.geometry.posture_weight * (q - problem.geometry.rest).square()).sum(0)
        for group, name in (("body", "torso"), ("arm", "arm"), ("fingers", "fingers")):
            mask = torch.as_tensor(solver.joint_groups == group, device=q.device)
            summary[f"{name}_posture_cost"] = float(per_joint[mask].sum())
    if problem.steps:
        base = problem.steps.base.flatten()
        solver.source["locked"][:, base.cpu().numpy()] = problem.locked[:, base].cpu().numpy()
    return q.cpu().numpy(), costs.cpu().numpy(), distance.cpu().numpy(), summary
