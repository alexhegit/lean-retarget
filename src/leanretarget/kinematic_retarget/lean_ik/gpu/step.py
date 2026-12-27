# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N803, N806
"""Capture geometry, objective assembly and a provisional QP in one CUDA graph.

The caller must check every original linear inequality and all KKT residuals,
then use constraint generation if the provisional solve is not acceptable.
"""

import torch
import warp as wp

from .cuda_active import cuda_active_solver
from .qp import solve_factor


def qp_failed(delta, stats):
    valid = torch.isfinite(delta).all(-1)
    for name, tolerance in (("violation", 1e-8), ("dual", 1e-7), ("gap", 1e-9)):
        value = stats[name]
        valid &= torch.isfinite(value) & (value <= tolerance)
    return ~valid


def iteration_status(P, c, constant, delta, stats, collision):
    """Pack unchanged KKT checks, geometry errors and objective into one host read."""
    cost = (
        0.5 * (delta * (P @ delta[:, :, None]).squeeze(-1)).sum(-1)
        + (c * delta).sum(-1) + constant
    )
    return torch.stack([
        qp_failed(delta, stats).to(delta.dtype),
        wp.to_torch(collision.overflow).to(delta.dtype), cost,
    ], dim=-1)


class CapturedIteration:
    def __init__(
        self,
        model,
        collision,
        opt,
        low,
        high,
        reference,
        indices,
        lam,
        rows=32,
        iterations=12,
        *,
        lazy_rows,
        geometry,
        threads=128,
        advance=False,
    ):
        self.model = model
        self.geometry = geometry
        self.advance = advance
        self.collision = collision
        self.opt = opt
        self.low = low
        self.high = high
        self.reference = reference.clone()
        self.indices = indices.clone()
        self.lam = lam.clone()
        self.rows = min(rows, collision.lower.shape[1])
        self.iterations = iterations
        self.lazy = lazy_rows
        self.solve = cuda_active_solver(len(opt), self.rows, threads=threads)
        self.eye = torch.eye(len(opt), dtype=reference.dtype, device=reference.device)
        stream = torch.cuda.Stream()
        initial_q = model.q.clone() if advance else None
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            wp.ScopedStream(wp.stream_from_torch(stream), sync_enter=False),
        ):
            for _ in range(3):
                self.output = self._step()
                if advance:
                    model.q.copy_(initial_q)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            with wp.ScopedStream(
                wp.stream_from_torch(torch.cuda.current_stream()), sync_enter=False
            ):
                self.output = self._step()
        if advance:
            model.q.copy_(initial_q)
        self.collision.reset()

    def _step(self):
        m = self.model
        collision = self.collision
        m.forward()
        collision.query()
        current = m.q[:, self.opt]
        P, c, constant = self.geometry.quadratic(m, self.indices)
        displacement = current - self.reference
        P = P + 2 * self.lam[:, None, None] * self.eye * self.geometry.metric
        c = c + 2 * self.lam[:, None] * self.geometry.metric * displacement
        constant = constant + self.lam * self.geometry.motion_cost(displacement)
        lo = self.low - current
        hi = self.high - current
        factor, _ = torch.linalg.cholesky_ex(P, check_errors=False)
        prediction = solve_factor(factor, -c[:, :, None]).squeeze(-1).clamp(lo, hi)
        scores = collision.lower - self.lazy.project(prediction)
        selected = scores.topk(self.rows, dim=1).indices
        A, lower = self.lazy.gather(selected)
        delta, stats = self.solve(
            P, c, A, lower, lo, hi, iterations=self.iterations, precomputed_factor=factor
        )
        full_violation = (collision.lower - self.lazy.project(delta)).clamp_min(0).amax(-1)
        stats = {**stats, "violation": torch.maximum(stats["violation"], full_violation)}
        self.current = current
        if self.advance:
            status = iteration_status(P, c, constant, delta, stats, collision)
            stats["host_status"] = status
            m.q[:, self.opt] = torch.where(
                (status[:, :1] == 0), current + delta, current,
            )
        return P, c, constant, delta, stats

    def __call__(self, reference, indices, lam):
        if reference is not self.reference:
            self.reference.copy_(reference)
        if indices is not self.indices:
            self.indices.copy_(indices)
        if lam is not self.lam:
            self.lam.copy_(lam)
        self.graph.replay()
        return self.output
