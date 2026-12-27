"""Rigid poses as arrays of x, y, z, qw, qx, qy, qz in the last dimension."""

import numpy as np
from unisim.utils.math import np_quat_apply, np_quat_conjugate, np_quat_mul


def compose_poses(parent: np.ndarray, child: np.ndarray) -> np.ndarray:
    """The pose of ``child``, given in the frame of ``parent``, in the frame of the latter."""
    parent, child = np.asarray(parent, dtype=np.float64), np.asarray(child, dtype=np.float64)
    quaternion = np_quat_mul(parent[..., 3:], child[..., 3:])
    quaternion /= np.linalg.norm(quaternion, axis=-1, keepdims=True)
    return np.concatenate((transform_points(parent, child[..., :3]), quaternion), axis=-1)


def invert_pose(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    quaternion = np_quat_conjugate(pose[..., 3:])
    return np.concatenate((np_quat_apply(quaternion, -pose[..., :3]), quaternion), axis=-1)


def transform_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Points from the frame of ``pose`` to its parent; the leading dimensions broadcast."""
    pose = np.asarray(pose, dtype=np.float64)
    return pose[..., :3] + np_quat_apply(pose[..., 3:], points)
