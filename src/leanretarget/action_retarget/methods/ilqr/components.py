"""Data the iLQR components exchange.

All quantities a component hands to another are in scaled, augmented
coordinates: ``z = [x, u_{t-1}, u_{t-2}]`` with ``x = sx * x'`` and ``u = su * u'``.
The two previous controls ride along in the state so the acceleration cost can
differentiate against them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Block:
    """Dynamics of one state/control index group: ``x' = a x + b u`` per step."""

    state: np.ndarray  # Indices into the physical state.
    control: np.ndarray  # Indices into the control.
    a: np.ndarray  # (T, |state|, |state|)
    b: np.ndarray  # (T, |state|, |control|)


@dataclass(frozen=True)
class Linearization:
    """Trajectory dynamics as independent blocks."""

    blocks: tuple[Block, ...]

    def scaled(self, state_scale, control_scale) -> Linearization:
        """Express each block per scaled unit of its own rows and columns."""
        return Linearization(
            tuple(
                Block(
                    block.state,
                    block.control,
                    block.a
                    * state_scale[block.state][None, None, :]
                    / state_scale[block.state][None, :, None],
                    block.b
                    * control_scale[block.control][None, None, :]
                    / state_scale[block.state][None, :, None],
                )
                for block in self.blocks
            )
        )


@dataclass(frozen=True)
class StageTerms:
    """Derivatives of the stage cost ``l_t(z_t, u_t)`` over the trajectory.

    Tracking contributes ``gradients[:, :nx]`` and its diagonal ``diagonal`` on
    the physical state; the acceleration stencil couples the two controls in the
    state history with the current control through the remaining fields.
    """

    gradients: np.ndarray  # (T+1, nz)
    diagonal: np.ndarray  # (T+1, nx)
    control_gradients: np.ndarray  # (T, nu)
    coefficients: np.ndarray  # (T, 3): recent, oldest, current
    factors: np.ndarray  # (T, nu)


@dataclass(frozen=True)
class ControlLaw:
    """``du = alpha * feedforward + feedback @ (z - nominal)``, in scaled units."""

    feedforward: np.ndarray  # (T, nu)
    feedback: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]  # (z, u, gain (T, |u|, |z|))
    expected_linear: float
    expected_quadratic: float


@dataclass(frozen=True)
class Feedback:
    """Inputs of a line-search rollout: the control law around a nominal trajectory."""

    law: ControlLaw
    nominal: np.ndarray  # (T+1, nz) states the law linearizes about
    scales: tuple  # (state_scale, control_scale)
    alpha: float  # Line-search step on feedforward and feedback together.


@dataclass
class Rollout:
    states: np.ndarray  # (T+1, nz) in physical units
    actions: np.ndarray  # (T, nu): clipped controls actually applied
    dynamics: np.ndarray  # Mass matrix and constraint diagonal per interval and robot tree.
