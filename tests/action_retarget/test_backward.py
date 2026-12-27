"""Native and Python backward sweeps consume the same Linearization and agree."""

import shutil

import numpy as np
import pytest
from tests.reference.python_riccati import PythonRiccati

from leanretarget.action_retarget.methods.ilqr.components import Block, Linearization, StageTerms

needs_native = pytest.mark.skipif(shutil.which("g++") is None, reason="native library needs g++")


def dense_feedback(law, state_size):
    """Scatter the packed block gains into one (T, nu, nz) matrix."""
    gain = np.zeros((*law.feedforward.shape, state_size))
    for z, u, block in law.feedback:
        gain[:, u[:, None], z] = block
    return gain


def structured_case(bound):
    """Two independent blocks with history coupling, random tracking and acceleration terms."""
    rng = np.random.default_rng(93)
    horizon, p, n = 4, 6, 3
    blocks = tuple(
        Block(
            np.arange(p) + i * p,
            np.arange(n) + i * n,
            np.ascontiguousarray(0.8 * np.eye(p) + rng.normal(0, 0.03, (horizon, p, p))),
            rng.normal(0, 0.1, (horizon, p, n)),
        )
        for i in range(2)
    )
    nz = 2 * (p + 2 * n)
    coefficients = rng.normal(size=(horizon, 3))  # One stencil per step for every control.
    factors = rng.uniform(0.1, 1, (horizon, 2 * n))
    gradients = rng.normal(0, 0.2, (horizon + 1, nz))
    diagonal = rng.uniform(0.1, 1, (horizon + 1, 2 * p))
    return (
        Linearization(blocks),
        StageTerms(
            gradients,
            diagonal,
            rng.normal(0, 0.2, (horizon, 2 * n)),
            coefficients,
            factors,
        ),
        np.zeros((horizon, 2 * n)),
        np.tile([-bound, bound], (2 * n, 1)),
    )


@needs_native
@pytest.mark.parametrize("bound", [0.1, 100.0])
def test_native_riccati_matches_python(bound):
    from leanretarget.action_retarget.methods.ilqr.native.library import NativeLibrary
    from leanretarget.action_retarget.methods.ilqr.native.riccati import NativeRiccati

    linearization, terms, controls, bounds = structured_case(bound)
    control_scale = np.full(6, 0.3)
    native = NativeRiccati(NativeLibrary.build()).solve(
        linearization, terms, controls, bounds, 1e-3, control_scale
    )
    python = PythonRiccati().solve(linearization, terms, controls, bounds, 1e-3, control_scale)
    np.testing.assert_allclose(native.feedforward, python.feedforward, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        dense_feedback(native, terms.gradients.shape[1]),
        dense_feedback(python, terms.gradients.shape[1]),
        rtol=1e-9,
        atol=1e-9,
    )
    assert native.expected_linear == pytest.approx(python.expected_linear, rel=1e-9)
    assert native.expected_quadratic == pytest.approx(python.expected_quadratic, rel=1e-9)
    # Gains of one block never reach the other block's state or history:
    # block 0 owns x 0:6 and history 12:15 / 18:21, block 1 the rest.
    gain = dense_feedback(native, terms.gradients.shape[1])
    assert np.all(gain[:, :3, 6:12] == 0) and np.all(gain[:, 3:, 0:6] == 0)
    assert np.all(gain[:, :3, [15, 16, 17, 21, 22, 23]] == 0)
    assert np.all(gain[:, 3:, [12, 13, 14, 18, 19, 20]] == 0)


def test_scaled_blocks_divide_by_their_own_units():
    block = Block(np.array([0, 2]), np.array([1]), np.full((1, 2, 2), 4.0), np.full((1, 2, 1), 6.0))
    scaled = Linearization((block,)).scaled(np.array([1.0, 2.0, 4.0]), np.array([1.0, 0.5, 1.0]))
    # a_ij *= sx[j] / sx[i]; b_ij *= su[j] / sx[i].
    np.testing.assert_array_equal(scaled.blocks[0].a[0], [[4.0, 16.0], [1.0, 4.0]])
    np.testing.assert_array_equal(scaled.blocks[0].b[0], [[3.0], [0.75]])
