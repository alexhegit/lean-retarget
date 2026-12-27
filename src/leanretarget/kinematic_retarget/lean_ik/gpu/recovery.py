# Matrix symbols follow the mathematical notation.
# ruff: noqa: N806
"""GPU recovery of a lean_ik frame whose QP or feasibility restoration failed.

The captured QP fails on degenerate contact sets and on linearizations that are infeasible
within the joint limits, e.g. a seed deep inside an object after a large motion. Recovery
follows the strategy of the former CPU recovery: an elastic SQP on the frame objective and, if
that cannot reach feasibility, a bisection of the object motion starting from the previous
frame's feasible pose.
"""

import torch

from .accept import GpuSolveError, minimum_for_acceptance
from .chain_qp import pad_rows, solve_chain_qp
from .model import translation_columns

PENALTY = 1e4  # objective units per metre of penetration beyond the tolerance
STEP_RAD, STEP_M = 0.15, 0.02  # trust region at radius 1
CLEARANCE_M = 1e-5  # rows aim this far inside the tolerance, so curvature does not undo steps
ITERATIONS = 40  # elastic steps per attempt
MAX_DEPTH = 5  # bisections of the object motion


def _slerp(a, b, s):
    """Spherical interpolation of wxyz quaternions."""
    a, b = a / a.norm(), b / b.norm()
    dot = float((a * b).sum())
    if dot < 0:
        b, dot = -b, -dot
    if dot > 1 - 1e-12:
        mixed = (1 - s) * a + s * b
        return mixed / mixed.norm()
    angle = torch.arccos(torch.as_tensor(dot, dtype=a.dtype))
    return (torch.sin((1 - s) * angle) * a + torch.sin(s * angle) * b) / torch.sin(angle)


class FrameRecovery:
    """Bound to the sequential solver's frame state: model, collision rows, objective, anchor."""

    def __init__(self, model, collision, rows, geometry, exported, opt, low, high, data, *,
                 indices, lam, reference, threshold):
        self.model, self.collision, self.rows, self.geometry = model, collision, rows, geometry
        self.opt, self.low, self.high, self.data = opt, low, high, data
        self.indices, self.lam, self.reference, self.threshold = indices, lam, reference, threshold
        limit = torch.full_like(low, STEP_RAD)
        limit[torch.as_tensor(translation_columns(exported), device=low.device)] = STEP_M
        self.step_limit = limit
        self.free = [int(exported["qindex"][b]) for b in range(exported["nb"])
                     if exported["kind"][b] == 3]

    def merit(self):
        """Objective plus penalized penetration at the model's current pose."""
        model = self.model
        model.forward()
        self.collision.query()
        self.collision.check()
        distance = float(minimum_for_acceptance(self.collision)[0])
        current = model.q[:, self.opt]
        objective = self.geometry.frame_cost(model, self.indices)[0]
        objective += self.lam[0] * self.geometry.motion_cost(current - self.reference)[0]
        return float(objective) + PENALTY * max(0.0, self.threshold - distance), distance

    def _step(self, radius):
        """Elastic QP at the current pose: frame model + PENALTY * t, A d + t >= lower."""
        model, n = self.model, len(self.opt)
        current = model.q[0, self.opt].clone()
        P, c, _ = self.geometry.quadratic(model, self.indices)
        diagonal = torch.eye(n, device=P.device, dtype=P.dtype) * self.geometry.metric
        P = P[0] + 2 * self.lam[0] * diagonal
        c = c[0] + 2 * self.lam[0] * self.geometry.metric * (current - self.reference[0])
        near = torch.nonzero(self.collision.lower[0] > -0.5).squeeze(-1)  # far rows are inert
        if len(near):
            A, lower = self.rows.gather(near[None])
            A, lower = A[0].clone(), lower[0].clone()
        else:
            A, lower = P.new_zeros((0, n)), P.new_zeros(0)
        norm = A.norm(dim=1)
        moving = norm > 1e-12
        A, lower, norm = A[moving], lower[moving], norm[moving]
        # Insensitive rows would demand large motions for the clearance; scale it down.
        lower = lower + CLEARANCE_M * (norm / 0.02).clamp(max=1.0)
        A = torch.cat([A / norm[:, None], torch.ones_like(lower)[:, None]], dim=1)
        D = torch.zeros((n + 1, n + 1), device=P.device, dtype=P.dtype)
        D[:n, :n], D[n, n] = P, 1e-6
        g = torch.cat([c, c.new_tensor([PENALTY])])
        limit = radius * self.step_limit
        lo = torch.cat([torch.maximum(self.low - current, -limit), c.new_zeros(1)])
        hi = torch.cat([torch.minimum(self.high - current, limit), c.new_ones(1)])
        frame = torch.zeros(len(lower), dtype=torch.int64, device=A.device)
        A, lower = pad_rows(frame, A, lower / norm, 1)
        step, _ = solve_chain_qp(D[None], 0.0, g[None], A, lower, lo[None], hi[None])
        return current, step[0, :n]

    def elastic(self):
        """Elastic SQP from the current pose until feasible and converged; returns steps."""
        model, opt = self.model, self.opt
        value, distance = self.merit()
        radius, kept = 1.0, 0
        for _ in range(ITERATIONS):
            current, step = self._step(radius)
            for halving in range(8):
                model.q[:, opt] = current + 0.5**halving * step
                new_value, new_distance = self.merit()
                if new_value < value - 1e-12:
                    break
            else:
                model.q[:, opt] = current
                value, distance = self.merit()
                if distance >= self.threshold:
                    return kept  # feasible, and no step decreases the objective further
                radius *= 0.25
                if radius < 1e-3:
                    break
                continue
            decrease = value - new_value
            value, distance, kept = new_value, new_distance, kept + 1
            radius = min(2 * radius, 2.0)
            if distance >= self.threshold and decrease < 1e-9 * (1 + abs(value)):
                return kept
        if distance >= self.threshold:
            return kept
        raise GpuSolveError(f"elastic recovery left {self.threshold - distance:.3g} m penetration")

    def _locked_between(self, start, end, s):
        mixed = (1 - s) * start + s * end
        for q in self.free:
            mixed[q : q + 4] = _slerp(start[q : q + 4], end[q : q + 4], s)
        return mixed

    def __call__(self, frame, previous):
        """Recover the current frame in place; returns the number of elastic steps."""
        try:
            return self.elastic()
        except GpuSolveError:
            if frame == 0:
                raise
        locked = self.data["locked"]

        def advance(start_q, start_locked, end_locked, depth):
            self.model.q.copy_(end_locked[None])
            self.model.q[0, self.opt] = start_q
            try:
                return self.elastic()
            except GpuSolveError:
                if depth >= MAX_DEPTH:
                    raise
            middle = self._locked_between(start_locked, end_locked, 0.5)
            steps = advance(start_q, start_locked, middle, depth + 1)
            return steps + advance(
                self.model.q[0, self.opt].clone(), middle, end_locked, depth + 1
            )

        # The previous frame's output is feasible with the previous object pose; move the
        # object to the current pose in bisected steps, restoring feasibility along the way.
        return advance(previous, locked[frame - 1], locked[frame], 1)
