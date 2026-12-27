# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N803, N806
"""Batched convex QPs with small n and many linear inequalities."""

from __future__ import annotations

import torch


def inequalities(A, lower, lo, hi):
    B, M, n = A.shape
    eye = torch.eye(n, device=A.device, dtype=A.dtype).expand(B, n, n)
    G = torch.cat([-A, eye, -eye], dim=1)
    h = torch.cat([-lower, hi, -lo], dim=1)
    finite = torch.isfinite(h)
    G = torch.where(finite[:, :, None], G, 0.0)
    h = torch.where(finite, h, 1.0)
    # Positive row scaling leaves the feasible set unchanged.
    scale = G.norm(dim=-1).clamp_min(1.0)
    return G / scale[:, :, None], h / scale


def fraction_to_boundary(s, ds, fraction=1.0):
    ratio = torch.where(ds < 0, -s / ds, torch.inf)
    return (fraction * ratio.amin(dim=-1)).clamp(max=1.0)


def solve_factor(factor, rhs):
    # torch.cholesky_solve selects MAGMA's allocating batched potrs here,
    # which is not CUDA-graph safe. Two triangular solves are equivalent.
    y = torch.linalg.solve_triangular(factor, rhs, upper=False)
    return torch.linalg.solve_triangular(factor.transpose(-1, -2), y, upper=True)


def solve_ipm(
    P,
    c,
    A,
    lower,
    lo,
    hi,
    iterations=24,
    tol=1e-9,
    dual_tol=1e-7,
    early_exit=False,
):
    """Infeasible-start Mehrotra predictor-corrector; batches remain independent.

    ``early_exit`` stops once every batch has converged, with the same result as running all
    iterations. It reads the device each iteration, so leave it off inside a CUDA graph.
    """
    G, h = inequalities(A, lower, lo, hi)
    GT = G.transpose(1, 2)
    B, M, n = G.shape
    x = torch.zeros_like(c)
    s = h.clamp_min(0.01)
    z = torch.ones_like(s)
    done = torch.zeros(B, device=c.device, dtype=torch.bool)
    used = torch.zeros(B, device=c.device, dtype=torch.int32)
    for i in range(iterations):
        rd = (P @ x[:, :, None]).squeeze(-1) + c + (GT @ z[:, :, None]).squeeze(-1)
        rp = (G @ x[:, :, None]).squeeze(-1) + s - h
        sz = s * z
        mu = sz.mean(dim=-1)
        converged = (
            (rd.abs().amax(dim=-1) < dual_tol)
            & (rp.abs().amax(dim=-1) < tol)
            & (sz.sum(dim=-1) < tol)
        )
        done = done | converged
        used = used + (~done).to(torch.int32)
        d = z / s
        K = P + GT @ (d[:, :, None] * G)
        factor, info = torch.linalg.cholesky_ex(K, check_errors=False)
        if early_exit and bool(done.all()):
            break

        def direction(rc):
            rhs = -rd + (GT @ ((rc - z * rp) / s)[:, :, None]).squeeze(-1)
            dx = solve_factor(factor, rhs[:, :, None]).squeeze(-1)
            ds = -rp - (G @ dx[:, :, None]).squeeze(-1)
            dz = (-rc - z * ds) / s
            return dx, ds, dz

        _, dsa, dza = direction(sz)
        ap = fraction_to_boundary(s, dsa)
        ad = fraction_to_boundary(z, dza)
        mua = ((s + ap[:, None] * dsa) * (z + ad[:, None] * dza)).mean(dim=-1)
        sigma = (mua / mu).clamp(min=0, max=1) ** 3
        rc = sz + dsa * dza - sigma[:, None] * mu[:, None]
        dx, ds, dz = direction(rc)
        ap = fraction_to_boundary(s, ds, 0.995)
        ad = fraction_to_boundary(z, dz, 0.995)
        live = (~done)[:, None]
        x = torch.where(live, x + ap[:, None] * dx, x)
        s = torch.where(live, (s + ap[:, None] * ds).clamp_min(1e-12), s)
        z = torch.where(live, (z + ad[:, None] * dz).clamp_min(1e-30), z)
    slack = h - (G @ x[:, :, None]).squeeze(-1)
    violation = (-slack).clamp_min(0).amax(dim=-1)
    dual = (
        ((P @ x[:, :, None]).squeeze(-1) + c + (GT @ z[:, :, None]).squeeze(-1)).abs().amax(dim=-1)
    )
    # Check the original inequalities. The interior slack has a positivity
    # floor, whose product with large multipliers is not a KKT residual.
    gap = (slack * z).abs().sum(dim=-1)
    stats = {
        "violation": violation,
        "dual": dual,
        "gap": gap,
        "iterations": used,
        "factor_info": info,
    }
    return x, stats


class CapturedQp:
    """Fixed-shape CUDA graph, with independent dense QPs along the batch axis."""

    def __init__(self, inputs, method="ipm", **options):
        self.inputs = [torch.empty_like(x) for x in inputs]
        for dst, src in zip(self.inputs, inputs):
            dst.copy_(src)
        self.solve = solve_ipm
        if method == "cuda_active":
            from .cuda_active import cuda_active_solver

            self.solve = cuda_active_solver(
                inputs[1].shape[1],
                inputs[2].shape[1],
                threads=options.pop("threads", 128),
                matrix_free=options.pop("matrix_free", False),
            )
        elif method != "ipm":
            raise ValueError(method)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.output = self.solve(*self.inputs, **options)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.solve(*self.inputs, **options)

    def __call__(self, inputs):
        for dst, src in zip(self.inputs, inputs):
            dst.copy_(src)
        self.graph.replay()
        return self.output
