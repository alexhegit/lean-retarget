# Matrix symbols follow the mathematical notation.
# ruff: noqa: N803, N806
"""QP coupled along a chain of frames, solved on the GPU.

    min 1/2 x'Px + g'x   s.t.  A_t x_t >= lower_t per frame,  lo <= x <= hi

P is block-tridiagonal: diagonal blocks D_t and diagonal off-diagonal blocks -c. Mehrotra's
interior-point method keeps that structure in every Newton system, which block cyclic reduction
solves exactly in O(log frames) batched dense operations.

An acceleration term w*||S x||^2 (S the second difference along the frames) adds diagonal
blocks w*e1_t*I between frames t and t+1 and w*e2_t*I between frames t and t+2. Pairs of frames
then form a block-tridiagonal chain of twice the block size.
"""

import math
from functools import lru_cache

import torch


@lru_cache(maxsize=64)
def _levels(count, device, tail=12):
    """Index structure of the reduction levels; depends only on the number of blocks."""
    levels = []
    while count > tail:
        even = torch.arange(0, count, 2, device=device)
        odd = torch.arange(1, count, 2, device=device)
        slot = torch.arange(len(even), device=device)
        has_left = (slot >= 1).to(torch.float64)
        has_right = (slot < len(odd)).to(torch.float64)
        following = torch.arange(1, len(odd) + 1, device=device)
        levels.append(dict(
            even=even, odd=odd,
            left=(slot - 1).clamp_min(0), right=slot.clamp_max(len(odd) - 1),
            has_left=has_left[:, None, None], has_right=has_right[:, None, None],
            following=following.clamp_max(len(even) - 1),
            has_following=(following < len(even)).to(torch.float64)[:, None],
        ))
        count = len(even)
    return levels


class BlockTridiagonal:
    """Factor a symmetric positive definite chain; L[i] couples block i to block i-1."""

    def __init__(self, D, L):
        self.levels = _levels(D.shape[0], str(D.device))
        self.factors = []
        U = torch.zeros_like(L)
        U[:-1] = L[1:].transpose(1, 2)
        L = L.clone()
        L[0] = 0
        for level in self.levels:
            even, odd, left, right = level["even"], level["odd"], level["left"], level["right"]
            inverse = torch.linalg.inv(D[odd])
            LD = (L[even] @ inverse[left]) * level["has_left"]
            UD = (U[even] @ inverse[right]) * level["has_right"]
            lower, upper = L[odd], U[odd]
            reduced = D[even] - LD @ upper[left] - UD @ lower[right]
            L, U = -(LD @ lower[left]), -(UD @ upper[right])
            D = 0.5 * (reduced + reduced.transpose(1, 2))
            self.factors.append((inverse, LD, UD, lower, upper))
        count, size = D.shape[:2]
        dense = torch.zeros((count, count, size, size), device=D.device, dtype=D.dtype)
        index = torch.arange(count, device=D.device)
        dense[index, index] = D
        dense[index[1:], index[:-1]] = L[1:]
        dense[index[:-1], index[1:]] = U[:-1]
        self.root = torch.linalg.inv(dense.permute(0, 2, 1, 3).reshape(count * size, count * size))
        self.shape = (count, size)

    def solve(self, b):
        stack = []
        for level, (_, LD, UD, _, _) in zip(self.levels, self.factors):
            odd = b[level["odd"]]
            stack.append((b, odd))
            b = (
                b[level["even"]]
                - (LD @ odd[level["left"]][:, :, None]).squeeze(-1)
                - (UD @ odd[level["right"]][:, :, None]).squeeze(-1)
            )
        x = (self.root @ b.reshape(-1)).reshape(self.shape)
        for level, (inverse, _, _, lower, upper), (full, odd) in zip(
            self.levels[::-1], self.factors[::-1], stack[::-1]
        ):
            after = x[level["following"]] * level["has_following"]
            residual = (
                odd
                - (lower @ x[: len(odd)][:, :, None]).squeeze(-1)
                - (upper @ after[:, :, None]).squeeze(-1)
            )
            result = torch.empty_like(full)
            result[level["even"]] = x
            result[level["odd"]] = (inverse @ residual[:, :, None]).squeeze(-1)
            x = result
        return x


def acceleration_bands(timestamps):
    """Second differences of a trajectory on a (possibly nonuniform) clock and the bands of S'S.

    Row t-1 of S gives the acceleration at frame t (1 <= t <= T-2):
    a_t = beta_t*q_{t-1} - (alpha_t + beta_t)*q_t + alpha_t*q_{t+1}. Returns alpha and beta (T-2),
    and S'S as its diagonal e0 (T), first off-diagonal e1 (T-1) and second off-diagonal e2 (T-2).
    """
    h = timestamps[1:] - timestamps[:-1]
    before, after = h[:-1], h[1:]
    alpha = 2 / ((before + after) * after)
    beta = 2 / ((before + after) * before)
    c0, c1, c2 = beta, -(alpha + beta), alpha
    frames = len(timestamps)
    e0 = timestamps.new_zeros(frames)
    e0[:-2] += c0.square()
    e0[1:-1] += c1.square()
    e0[2:] += c2.square()
    e1 = timestamps.new_zeros(frames - 1)
    e1[:-1] += c0 * c1
    e1[1:] += c1 * c2
    return alpha, beta, e0, e1, c0 * c2


def _add_band_product(y, x, coupling, acceleration):
    """Add the off-diagonal blocks of P times x to y, in place."""
    y[1:] -= coupling * x[:-1]
    y[:-1] -= coupling * x[1:]
    if acceleration is not None:
        weight, e1, e2 = acceleration
        y[1:] += weight * e1[:, None] * x[:-1]
        y[:-1] += weight * e1[:, None] * x[1:]
        y[2:] += weight * e2[:, None] * x[:-2]
        y[:-2] += weight * e2[:, None] * x[2:]
    return y


def _paired_factor(D, coupling, acceleration):
    """Solve the five-band chain as a three-band chain of frame pairs (2k, 2k+1)."""
    frames, n, _ = D.shape
    weight, e1, e2 = acceleration
    padded = frames + frames % 2
    pairs = padded // 2
    # Diagonal entries of the (t, t+1) and (t, t+2) blocks; a padding frame couples to nothing.
    first = D.new_zeros((padded - 1, n))
    first[: frames - 1] = -coupling + weight * e1[:, None]
    second = D.new_zeros((padded - 2, n))
    second[: frames - 2] = weight * e2[:, None]
    blocks = torch.eye(n, dtype=D.dtype, device=D.device).repeat(padded, 1, 1)
    blocks[:frames] = D
    diagonal = D.new_zeros((pairs, 2 * n, 2 * n))
    diagonal[:, :n, :n] = blocks[0::2]
    diagonal[:, n:, n:] = blocks[1::2]
    within = torch.diag_embed(first[0::2])
    diagonal[:, :n, n:] = within
    diagonal[:, n:, :n] = within
    lower = D.new_zeros((pairs, 2 * n, 2 * n))
    lower[1:, :n, :n] = torch.diag_embed(second[0::2])
    lower[1:, :n, n:] = torch.diag_embed(first[1::2])
    lower[1:, n:, n:] = torch.diag_embed(second[1::2])
    solver = BlockTridiagonal(diagonal, lower)

    def solve(b):
        rhs = b.new_zeros((padded, n))
        rhs[:frames] = b
        return solver.solve(rhs.reshape(pairs, 2 * n)).reshape(padded, n)[:frames]

    return solve


def _factor(D, coupling, acceleration=None):
    if acceleration is not None:
        return _paired_factor(D, coupling, acceleration)
    # Independent frames need only one batched dense factorization.
    if isinstance(coupling, (int, float)) and coupling == 0:
        lu, pivots = torch.linalg.lu_factor(D)
        return lambda b: torch.linalg.lu_solve(lu, pivots, b[:, :, None]).squeeze(-1)
    lower = torch.zeros_like(D)
    lower[1:] = torch.diag_embed(-coupling * torch.ones_like(D[1:, 0]))
    return BlockTridiagonal(D, lower).solve


def pad_rows(frame, jacobian, lower, frames):
    """Group rows sorted by frame into padded [frames, rows, n] with unit-norm rows."""
    norm = jacobian.norm(dim=1).clamp_min(1e-12)
    counts = torch.bincount(frame, minlength=frames)
    slot = torch.arange(len(frame), device=frame.device) - (torch.cumsum(counts, 0) - counts)[frame]
    width = max(1, int(counts.max())) if len(frame) else 1
    A = jacobian.new_zeros((frames, width, jacobian.shape[1]))
    bound = jacobian.new_full((frames, width), -float("inf"))
    A[frame, slot] = jacobian / norm[:, None]
    bound[frame, slot] = lower / norm
    return A, bound


def solve_chain_qp(
    D, coupling, g, A, lower, lo, hi, *, iterations=40, tolerance=1e-9, acceleration=None
):
    """Return the bound-feasible solution [frames, n] and the residuals of the returned iterate.

    ``coupling`` is a scalar, one value per joint [n] or one row per interval [frames-1, n].

    ``acceleration=(weight, e1, e2)`` adds the off-diagonal blocks of weight*S'S (see
    ``acceleration_bands``); its diagonal ``weight*e0`` belongs in D.
    """
    frames, n, _ = D.shape
    mask = torch.isfinite(lower)
    h = torch.where(mask, lower, torch.zeros_like(lower))
    At = A.transpose(1, 2)

    def apply(M, v):
        return (M @ v[:, :, None]).squeeze(-1)

    def objective_gradient(x):
        return _add_band_product(apply(D, x) + g, x, coupling, acceleration)

    def step_length(value, change, valid=None):
        ratio = torch.where(change < 0, -value / change, torch.full_like(value, float("inf")))
        if valid is not None:
            ratio = torch.where(valid, ratio, torch.full_like(value, float("inf")))
        return float(ratio.min())

    x = torch.zeros_like(g)
    sc = torch.where(mask, (apply(A, x) - h).clamp_min(1e-3), torch.ones_like(h))
    sl, su = (x - lo).clamp_min(1e-3), (hi - x).clamp_min(1e-3)
    zc, zl, zu = 1e-2 / sc * mask, 1e-2 / sl, 1e-2 / su
    count = float(mask.sum()) + 2 * frames * n
    best = (float("inf"), x, dict(iterations=0))
    for iteration in range(iterations):
        rc = (apply(A, x) - sc - h) * mask
        rl, ru = x - lo - sl, hi - x - su
        rd = objective_gradient(x) - (apply(At, zc) + zl - zu)
        mu = float(((sc * zc * mask).sum() + (sl * zl).sum() + (su * zu).sum()) / count)
        primal = max(float(rc.abs().max()), float(rl.abs().max()), float(ru.abs().max()))
        dual = float(rd.abs().max())
        # Late iterations can lose the dual on degenerate rows; keep the best iterate.
        score = dual + 1e3 * primal + 1e3 * mu
        if score < best[0]:
            best = (score, x.clone(), dict(iterations=iteration, mu=mu, primal=primal, dual=dual))
        converged = mu < tolerance and primal < 1e-8 and dual < 1e-6
        if converged or (mu < 1e-8 and iteration - best[2]["iterations"] >= 3):
            break
        # An infeasible QP shows up as diverging duals and, eventually, a singular Newton system.
        # Stop with the best iterate; the residuals tell the caller it is not a solution.
        if not math.isfinite(mu) or mu > 1e20:
            break
        weights = zc / sc * mask
        try:
            solve = _factor(
                D + At @ (weights[:, :, None] * A) + torch.diag_embed(zl / sl + zu / su),
                coupling, acceleration,
            )
        except torch.linalg.LinAlgError:
            break

        def direction(cc, cl, cu):
            rhs = -rd - (
                apply(At, (cc + zc * rc) / sc * mask) + (cl + zl * rl) / sl - (cu + zu * ru) / su
            )
            dx = solve(rhs)
            dsc, dsl, dsu = (apply(A, dx) + rc) * mask, dx + rl, -dx + ru
            return (
                dx, dsc, dsl, dsu,
                -(cc + zc * dsc) / sc * mask, -(cl + zl * dsl) / sl, -(cu + zu * dsu) / su,
            )

        def lengths(d):
            primal_step = min(
                step_length(sc, d[1], mask), step_length(sl, d[2]), step_length(su, d[3])
            )
            dual_step = min(
                step_length(zc, d[4], mask), step_length(zl, d[5]), step_length(zu, d[6])
            )
            return primal_step, dual_step

        affine = direction(sc * zc, sl * zl, su * zu)
        ap, ad = (min(1.0, v) for v in lengths(affine))
        mu_affine = float((
            ((sc + ap * affine[1]) * (zc + ad * affine[4]) * mask).sum()
            + ((sl + ap * affine[2]) * (zl + ad * affine[5])).sum()
            + ((su + ap * affine[3]) * (zu + ad * affine[6])).sum()
        ) / count)
        centering = (mu_affine / mu) ** 3 * mu
        d = direction(
            sc * zc + affine[1] * affine[4] - centering,
            sl * zl + affine[2] * affine[5] - centering,
            su * zu + affine[3] * affine[6] - centering,
        )
        ap, ad = (min(1.0, 0.995 * v) for v in lengths(d))
        x = x + ap * d[0]
        sc, sl, su = sc + ap * d[1], sl + ap * d[2], su + ap * d[3]
        zc, zl, zu = zc + ad * d[4], zl + ad * d[5], zu + ad * d[6]
        sc = torch.where(mask, sc, torch.ones_like(sc))
    return best[1].clamp(lo, hi), best[2]
