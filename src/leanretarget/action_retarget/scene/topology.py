"""Exploit independent robot trees when contact and cross-tree constraints are absent."""

import mujoco
import numpy as np

from leanretarget.action_retarget.problem import ActionProblem


def independent_coordinates(problem: ActionProblem):
    """Group qpos/dof and actuator indices per kinematic tree of an uncoupled robot."""
    model = problem.model
    if (
        not model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT
        or model.neq
        or model.ntendon
        or model.na
        or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
    ):
        raise ValueError("independent-tree optimization requires uncoupled robots")
    groups = []
    for root in np.unique(model.dof_treeid):
        dofs = np.flatnonzero(model.dof_treeid == root)
        groups.append((dofs, dofs.copy()))
    return groups


def solver_partitions(problem: ActionProblem, q, kind):
    """Optional approximate blocks within one robot tree.

    ``finger`` keeps every non-finger DOF of the tree (arm, wrist or body) in one block and
    gives each finger chain its own block.
    """
    n = len(q)
    finger = (
        np.zeros(problem.model.nv, dtype=bool) if problem.finger_dofs is None
        else np.asarray(problem.finger_dofs, dtype=bool)
    )
    local = {int(gid): i for i, gid in enumerate(q)}
    head = [i for i in range(n) if not finger[int(q[i])]]
    if kind == "hand" or len(head) == n:
        return [np.arange(n)]
    roots = {}
    for i in range(n):
        if i in head:
            continue
        root = int(q[i])
        parent = int(problem.model.dof_parentid[root])
        while parent in local and finger[parent]:
            root = parent
            parent = int(problem.model.dof_parentid[root])
        roots.setdefault(root, []).append(i)
    return [np.asarray(head)] + [np.asarray(v) for v in roots.values()]
