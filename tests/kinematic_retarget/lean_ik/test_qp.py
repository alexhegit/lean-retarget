"""Regressions for QP KKT checks and mixed-solver subset recovery."""

from types import SimpleNamespace

import torch

from leanretarget.kinematic_retarget.lean_ik.gpu.qp import solve_ipm


def test_ipm_gap_uses_original_inequalities():
    # The constrained optimum is (0, 1), with multipliers of magnitude 1e7.
    dtype = torch.float64
    solution, stats = solve_ipm(
        1e7 * torch.eye(2, dtype=dtype)[None],
        torch.tensor([[1e7, -2e7]], dtype=dtype),
        torch.tensor([[[1.0, 0.0]]], dtype=dtype),
        torch.tensor([[0.0]], dtype=dtype),
        torch.tensor([[-1.0, -1.0]], dtype=dtype),
        torch.tensor([[1.0, 1.0]], dtype=dtype),
        iterations=32,
    )
    torch.testing.assert_close(
        solution, torch.tensor([[0.0, 1.0]], dtype=dtype), atol=1e-10, rtol=0
    )
    assert stats["violation"].item() <= 1e-8
    assert stats["dual"].item() <= 1e-7
    assert stats["gap"].item() <= 1e-9


def test_subset_fallback_accepts_solver_specific_diagnostics():
    from leanretarget.kinematic_retarget.lean_ik.gpu.screen import (
        GeometricSubsetFallback,
    )
    from leanretarget.kinematic_retarget.lean_ik.gpu.step import qp_failed

    original = SimpleNamespace(batch=2, q=torch.zeros(2, 1))
    fallback = GeometricSubsetFallback(SimpleNamespace(model=original, collision=None))
    model = SimpleNamespace(q=torch.zeros(1, 1), forward=lambda **kwargs: None)
    collision = SimpleNamespace(query=lambda: None, check=lambda: None)
    diagnostics = {name: torch.zeros(1) for name in ("violation", "dual", "gap", "active")}
    fallback.cache[1] = (model, collision, lambda *args: (torch.ones(1, 1), diagnostics))
    stats = {name: torch.ones(2) for name in ("violation", "dual", "gap")}
    delta, checked = fallback(
        torch.ones(2, 1, 1),
        torch.zeros(2, 1),
        -torch.ones(2, 1),
        torch.ones(2, 1),
        torch.tensor([True, False]),
        torch.zeros(2, 1),
        stats,
    )
    torch.testing.assert_close(delta, torch.tensor([[1.0], [0.0]]))
    assert qp_failed(delta, checked).tolist() == [False, True]
