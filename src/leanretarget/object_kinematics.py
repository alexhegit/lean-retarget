"""Object-part forward kinematics in canonical world coordinates."""

import numpy as np

from leanretarget.contracts.demo import ObjectAsset, ObjectJoint, ObjectTrajectory


def object_part_world_poses(
    asset: ObjectAsset, trajectory: ObjectTrajectory
) -> dict[str, np.ndarray]:
    """Compose root and joint motion into a world pose track for every object part."""
    root = np.asarray(trajectory.root_pose, dtype=np.float64)
    values = np.asarray(trajectory.q, dtype=np.float64)
    if root.ndim != 2 or root.shape[1] != 7:
        raise ValueError("object root_pose must have shape (T,7)")
    if tuple(trajectory.joint_names) != asset.joint_names:
        raise ValueError("object trajectory joint order does not match its asset")
    if values.shape != (root.shape[0], len(asset.joints)):
        raise ValueError("object articulation must align with frames and asset joints")
    if not np.isfinite(root).all() or not np.isfinite(values).all():
        raise ValueError("object pose and articulation arrays must be finite")
    if not np.allclose(np.linalg.norm(root[:, 3:], axis=1), 1.0, atol=1.0e-5):
        raise ValueError("object root quaternions must be unit wxyz values")
    poses: dict[str, np.ndarray] = {asset.root_part: root}
    unresolved = list(enumerate(asset.joints))
    while unresolved:
        remaining: list[tuple[int, ObjectJoint]] = []
        progressed = False
        for joint_index, joint in unresolved:
            parent = poses.get(joint.parent)
            if parent is None:
                remaining.append((joint_index, joint))
                continue
            poses[joint.child] = _compose_pose(
                parent, _joint_pose(joint, values[:, joint_index])
            )
            progressed = True
        if not progressed:
            raise ValueError(f"object asset {asset.asset_id!r} has a disconnected tree")
        unresolved = remaining
    if set(poses) != set(asset.parts):
        raise ValueError("object part poses do not cover the complete object asset")
    return poses


def _joint_pose(joint: ObjectJoint, q: np.ndarray) -> np.ndarray:
    motion = np.zeros((q.shape[0], 7), dtype=np.float64)
    motion[:, 3] = 1.0
    axis = np.asarray(joint.axis, dtype=np.float64)
    if joint.joint_type == "revolute":
        half = q / 2.0
        motion[:, 3] = np.cos(half)
        motion[:, 4:] = np.sin(half)[:, None] * axis[None, :]
    else:
        motion[:, :3] = q[:, None] * axis[None, :]
    origin = np.broadcast_to(np.asarray(joint.origin_pose, dtype=np.float64), motion.shape)
    child = np.broadcast_to(np.asarray(joint.child_pose, dtype=np.float64), motion.shape)
    return _compose_pose(_compose_pose(origin, motion), child)


def joint_body_parameters(joint: ObjectJoint):
    """Rest body pose and joint axis/pivot in the unchanged child mesh frame."""
    from scipy.spatial.transform import Rotation

    rest = _compose_pose(np.asarray(joint.origin_pose)[None], np.asarray(joint.child_pose)[None])[0]
    child_rotation = Rotation.from_quat(joint.child_pose[3:], scalar_first=True)
    pivot = child_rotation.inv().apply(-np.asarray(joint.child_pose[:3]))
    axis = child_rotation.inv().apply(joint.axis)
    return rest, pivot, axis


def _compose_pose(parent: np.ndarray, child: np.ndarray) -> np.ndarray:
    translation = parent[:, :3] + _rotate_vectors(parent[:, 3:], child[:, :3])
    quaternion = quaternion_multiply(parent[:, 3:], child[:, 3:])
    return np.ascontiguousarray(np.concatenate([translation, quaternion], axis=1))


def _rotate_vectors(quaternion: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    vector_part = quaternion[..., 1:]
    uv = np.cross(vector_part, vectors)
    uuv = np.cross(vector_part, uv)
    return vectors + 2.0 * (quaternion[..., :1] * uv + uuv)


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        axis=-1,
    )
