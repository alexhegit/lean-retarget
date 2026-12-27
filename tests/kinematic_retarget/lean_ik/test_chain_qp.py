# Matrix symbols follow the mathematical notation.
# ruff: noqa: N806
"""Chain QP: cyclic reduction and the interior-point solve against dense references."""

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from leanretarget.kinematic_retarget.lean_ik.gpu.chain_qp import (
    BlockTridiagonal,
    _factor,
    acceleration_bands,
    pad_rows,
    solve_chain_qp,
)


def _chain(frames, n, coupling, seed):
    generator = torch.Generator().manual_seed(seed)
    factor = torch.randn((frames, n, n), generator=generator, dtype=torch.float64)
    eye = torch.eye(n, dtype=torch.float64)
    blocks = factor @ factor.transpose(1, 2) + (2 * coupling + 0.1) * eye
    dense = torch.block_diag(*blocks)
    for frame in range(1, frames):
        rows, columns = slice(frame * n, (frame + 1) * n), slice((frame - 1) * n, frame * n)
        dense[rows, columns] = dense[columns, rows] = -coupling * eye
    return blocks, dense, generator


def test_cyclic_reduction_matches_dense_solve():
    # 37 blocks pass through two reduction levels with odd and even counts.
    frames, n, coupling = 37, 3, 0.7
    blocks, dense, generator = _chain(frames, n, coupling, seed=0)
    b = torch.randn((frames, n), generator=generator, dtype=torch.float64)
    off_diagonal = (-coupling * torch.eye(n, dtype=torch.float64)).expand(frames, n, n).contiguous()
    solution = BlockTridiagonal(blocks, off_diagonal).solve(b)
    reference = torch.linalg.solve(dense, b.reshape(-1)).reshape(frames, n)
    torch.testing.assert_close(solution, reference, atol=1e-10, rtol=0)


def _assert_matches_slsqp(blocks, dense, coupling, generator, **options):
    """Solve with random active rows and bounds, and compare with a dense reference."""
    frames, n = blocks.shape[:2]
    size = frames * n
    g = 3 * torch.randn((frames, n), generator=generator, dtype=torch.float64)
    row_frame = torch.arange(frames).repeat_interleave(2)[:-3]  # last frames have fewer rows
    jacobian = torch.randn((len(row_frame), n), generator=generator, dtype=torch.float64)
    # Zero is strictly feasible; the unconstrained optimum is not.
    row_lower = -0.05 * torch.rand(len(row_frame), generator=generator, dtype=torch.float64)
    lo = torch.full((frames, n), -0.4, dtype=torch.float64)
    hi = torch.full((frames, n), 0.6, dtype=torch.float64)
    matrix, lower = pad_rows(row_frame, jacobian, row_lower, frames)
    solution, stats = solve_chain_qp(blocks, coupling, g, matrix, lower, lo, hi, **options)

    hessian, linear = dense.numpy(), g.reshape(-1).numpy()
    rows = np.zeros((len(row_frame), size))
    for index, frame in enumerate(row_frame.tolist()):
        rows[index, frame * n : (frame + 1) * n] = jacobian[index].numpy()
    bound = row_lower.numpy()

    def objective(x):
        return 0.5 * x @ hessian @ x + linear @ x

    reference = minimize(
        objective, np.zeros(size), jac=lambda x: hessian @ x + linear, method="SLSQP",
        bounds=[(-0.4, 0.6)] * size, options=dict(ftol=1e-12, maxiter=500),
        constraints=[dict(type="ineq", fun=lambda x: rows @ x - bound, jac=lambda x: rows)],
    )
    assert reference.success, reference.message
    x = solution.reshape(-1).numpy()
    assert (rows @ x - bound).min() > -1e-8
    assert np.abs(rows @ x - bound).min() < 1e-7  # some row is active
    assert objective(x) <= objective(reference.x) + 1e-6  # interior-point duality gap
    # A weakly active constraint is resolved to about sqrt(tolerance), not tolerance.
    np.testing.assert_allclose(x, reference.x, atol=2e-4)
    assert stats["primal"] < 1e-8


# Per-joint smoothing is used by the whole-body adapter.
@pytest.mark.parametrize("coupling", [0.5, 0.0, torch.tensor([0.25, 1.5], dtype=torch.float64)])
def test_chain_qp_matches_reference_with_active_rows_and_bounds(coupling):
    blocks, dense, generator = _chain(15, 2, coupling, seed=1)
    _assert_matches_slsqp(blocks, dense, coupling, generator)


def test_chain_qp_stops_on_an_infeasible_problem():
    # x >= 1 with x <= 0.5: the duals diverge; the solver must stop, not raise.
    blocks = torch.eye(1, dtype=torch.float64)[None]
    matrix, lower = pad_rows(
        torch.zeros(1, dtype=torch.int64), torch.ones((1, 1), dtype=torch.float64),
        torch.ones(1, dtype=torch.float64), 1,
    )
    solution, stats = solve_chain_qp(
        blocks, 0.0, torch.zeros((1, 1), dtype=torch.float64), matrix, lower,
        torch.full((1, 1), -0.5, dtype=torch.float64), torch.full((1, 1), 0.5, dtype=torch.float64),
    )
    assert torch.isfinite(solution).all() and solution.abs().max() <= 0.5
    assert stats["primal"] > 0.1  # the caller sees that this is not a solution


def _clock(frames):
    # A 120 Hz grid whose last interval is shorter, as when the source endpoint is kept.
    timestamps = torch.arange(frames, dtype=torch.float64) / 120.0
    timestamps[-1] -= 0.003
    return timestamps


def _second_difference_matrix(timestamps):
    alpha, beta, *_ = acceleration_bands(timestamps)
    frames = len(timestamps)
    S = torch.zeros((frames - 2, frames), dtype=torch.float64)
    for row in range(frames - 2):
        S[row, row : row + 3] = torch.stack([beta[row], -(alpha[row] + beta[row]), alpha[row]])
    return S


def test_acceleration_bands_match_the_dense_second_difference():
    timestamps = _clock(9)
    alpha, beta, e0, e1, e2 = acceleration_bands(timestamps)
    S = _second_difference_matrix(timestamps)
    gram = S.T @ S
    torch.testing.assert_close(e0, torch.diagonal(gram))
    torch.testing.assert_close(e1, torch.diagonal(gram, 1))
    torch.testing.assert_close(e2, torch.diagonal(gram, 2))
    # A trajectory of constant acceleration has that acceleration at every interior frame.
    q = 0.5 * 3.0 * timestamps.square()
    torch.testing.assert_close(S @ q, torch.full((7,), 3.0, dtype=torch.float64))


def _acceleration_chain(frames, n, coupling, weight, seed):
    blocks, dense, generator = _chain(frames, n, coupling, seed)
    _, _, e0, e1, e2 = acceleration_bands(_clock(frames))
    S = _second_difference_matrix(_clock(frames))
    blocks = blocks + torch.diag_embed(weight * e0[:, None].expand(frames, n))
    dense = dense + torch.kron(S.T @ S, torch.diag(weight * torch.ones(n, dtype=torch.float64)))
    return blocks, dense, (weight, e1, e2), generator


@pytest.mark.parametrize("frames", [36, 37, 5])
def test_paired_factor_matches_the_dense_solve(frames):
    n, coupling = 3, 0.7
    weight = torch.tensor([1e-8, 2e-8, 5e-9], dtype=torch.float64)
    blocks, dense, acceleration, generator = _acceleration_chain(frames, n, coupling, weight, 2)
    b = torch.randn((frames, n), generator=generator, dtype=torch.float64)
    solution = _factor(blocks, coupling, acceleration)(b)
    reference = torch.linalg.solve(dense, b.reshape(-1)).reshape(frames, n)
    torch.testing.assert_close(solution, reference, atol=1e-9, rtol=1e-9)


def test_chain_qp_with_acceleration_matches_reference_with_active_rows_and_bounds():
    weight = torch.tensor([2e-8, 5e-9], dtype=torch.float64)
    blocks, dense, acceleration, generator = _acceleration_chain(15, 2, 0.5, weight, 3)
    _assert_matches_slsqp(blocks, dense, 0.5, generator, acceleration=acceleration)


def test_tridiagonal_factor_takes_one_coupling_per_interval():
    frames, n = 13, 3
    blocks, dense, generator = _chain(frames, n, 0.0, seed=4)
    coupling = 0.5 * torch.rand((frames - 1, n), generator=generator, dtype=torch.float64)
    blocks = blocks + torch.diag_embed(2 * torch.nn.functional.pad(coupling, (0, 0, 0, 1)))
    dense = torch.block_diag(*blocks)
    for frame in range(1, frames):
        rows, columns = slice(frame * n, (frame + 1) * n), slice((frame - 1) * n, frame * n)
        dense[rows, columns] = dense[columns, rows] = -torch.diag(coupling[frame - 1])
    b = torch.randn((frames, n), generator=generator, dtype=torch.float64)
    reference = torch.linalg.solve(dense, b.reshape(-1)).reshape(frames, n)
    torch.testing.assert_close(_factor(blocks, coupling)(b), reference, atol=1e-10, rtol=0)
