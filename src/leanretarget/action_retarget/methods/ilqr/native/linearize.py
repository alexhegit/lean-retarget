"""Captured linearization: closed-form derivatives from rollout-captured dynamics."""

import numpy as np

from leanretarget.action_retarget.layout import dof_coefficients
from leanretarget.action_retarget.methods.ilqr.components import Block, Linearization
from leanretarget.action_retarget.problem import ActionProblem
from leanretarget.action_retarget.scene.derive import split_scenes
from leanretarget.action_retarget.scene.topology import solver_partitions


class CapturedLinearizer:
    """Per-tree A/B from the mass matrix and constraint diagonal the rollout captured.

    Inertia and constraint activity are frozen at the first substep of each
    control interval; derivatives of Coriolis and gravity with configuration are
    neglected. ``blocks="finger"`` additionally partitions a tree into its non-finger
    DOFs (arm, wrist or body) and its finger chains.
    """

    def __init__(self, problem: ActionProblem, library, *, blocks: str):
        self.trees = split_scenes(problem)
        coefficients = dof_coefficients(problem.model, problem.layout)
        self.coefficients = [
            np.ascontiguousarray(coefficients[:, tree.dofs]) for tree in self.trees
        ]
        self.blocks = blocks
        self.captured_batch = library.captured_batch

    def linearize(self, problem: ActionProblem, dynamics: np.ndarray) -> Linearization:
        """Derivatives of every control interval from the dynamics a rollout captured."""
        count = len(problem.control_substeps)
        steps = np.ascontiguousarray(problem.control_substeps, dtype=np.int32)
        blocks = []
        offset = 0
        for tree, coefficients in zip(self.trees, self.coefficients):
            q, model = tree.dofs, tree.model
            pieces = solver_partitions(problem, q, self.blocks)
            sizes = np.asarray([len(piece) for piece in pieces], dtype=np.int32)
            indices = np.concatenate(pieces).astype(np.int32)
            matrices = np.empty((count, sum(6 * len(piece) ** 2 for piece in pieces)))
            width = model.nv * (model.nv + 3)
            local = np.ascontiguousarray(dynamics[:, offset : offset + width])
            offset += width
            status = self.captured_batch(
                model._address,
                count,
                local.ctypes.data,
                steps.ctypes.data,
                None,  # Packed block output only.
                None,
                len(pieces),
                sizes.ctypes.data,
                indices.ctypes.data,
                matrices.ctypes.data,
                coefficients.ctypes.data,
            )
            if status:
                raise RuntimeError(f"native captured derivative failed: {status}")
            start = 0
            for piece in pieces:
                size = len(piece)
                matrix = matrices[:, start : start + 6 * size * size].reshape(
                    count, 2 * size, 3 * size
                )
                state = np.r_[q[piece], q[piece] + problem.model.nv]
                blocks.append(
                    Block(state, q[piece], matrix[:, :, : 2 * size], matrix[:, :, 2 * size :])
                )
                start += 6 * size * size
        return Linearization(tuple(blocks))
