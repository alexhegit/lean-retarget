# Matrix symbols follow the mathematical notation.
# ruff: noqa: N806
"""CPU kinematics of the GPU model arrays and the first-frame wrist fit of scalar arm joints."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

WELD, REVOLUTE, PRISMATIC, FREE = 0, 1, 2, 3


def _axis_rotation(axis, angle):
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    v = 1.0 - c
    return np.stack([
        np.stack([c + x * x * v, x * y * v - z * s, x * z * v + y * s], -1),
        np.stack([y * x * v + z * s, c + y * y * v, y * z * v - x * s], -1),
        np.stack([z * x * v - y * s, z * y * v + x * s, c + z * z * v], -1),
    ], -2)


def body_poses(exported, q, bodies):
    """World poses of the given bodies for a batch of configurations, as the GPU kernel."""
    q = np.atleast_2d(q)
    rotations, translations = [], []
    for body in bodies:
        R = np.broadcast_to(np.eye(3), (len(q), 3, 3)).copy()
        p = np.zeros((len(q), 3))
        for b in exported["chains"][body]:
            if b < 0:
                break
            p = p + R @ exported["pre_p"][b]
            R = R @ exported["pre_R"][b]
            kind, index = exported["kind"][b], exported["qindex"][b]
            if kind == REVOLUTE:
                R = R @ _axis_rotation(exported["axis"][b], q[:, index])
            elif kind == PRISMATIC:
                p = p + (R @ exported["axis"][b]) * q[:, index, None]
            elif kind == FREE:
                R = Rotation.from_quat(q[:, [index + 1, index + 2, index + 3, index]]).as_matrix()
                p = q[:, index + 4 : index + 7].copy()
            p = p + R @ exported["post_p"][b]
            R = R @ exported["post_R"][b]
        rotations.append(R)
        translations.append(p)
    return np.stack(rotations, 1), np.stack(translations, 1)


def _wrist_pose(exported, q, state):
    """Tracked wrist pose (xyz + wxyz) of one component."""
    R, p = body_poses(exported, q, [state["wrist_body"]])
    position = p[0, 0] + R[0, 0] @ state["wrist_xyz"]
    quaternion = Rotation.from_matrix(R[0, 0] @ state["wrist_rotation"]).as_quat()
    return np.concatenate([position, quaternion[[3, 0, 1, 2]]])


def _initialize_arm(exported, state, q, target, lower, upper):
    """Fit the tracked wrist pose with bounded arm joints, keeping fingers fixed."""
    indices = state["wrist_indices"]
    lower, upper = lower[indices], upper[indices]
    if np.any(lower >= upper):
        raise ValueError("arm joints must have nonzero position ranges")
    seed = np.clip(q[indices], lower, upper)
    candidate = q.copy()
    target_rotation = Rotation.from_quat(target[[4, 5, 6, 3]])

    def residual(positions):
        candidate[indices] = positions
        pose = _wrist_pose(exported, candidate, state)
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
        return np.concatenate([
            pose[:3] - target[:3],
            (target_rotation.inv() * rotation).as_rotvec(),
            1.0e-4 * (positions - seed),
        ])

    result = least_squares(
        residual, seed, bounds=(lower, upper), jac="3-point",
        ftol=1.0e-10, xtol=1.0e-10, gtol=1.0e-10, max_nfev=300,
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"arm IK initialization failed for {state['name']}: {result.message}")
    error = residual(result.x)
    q[indices] = result.x
    return {
        "method": "bounded_model_fk_least_squares",
        "converged": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "evaluations": int(result.nfev),
        "position_error_m": float(np.linalg.norm(error[:3])),
        "orientation_error_rad": float(np.linalg.norm(error[3:6])),
    }
