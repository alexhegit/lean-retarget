"""Pose arrays against homogeneous matrices."""

import numpy as np
from scipy.spatial.transform import Rotation

from leanretarget.scene.poses import compose_poses, invert_pose, transform_points


def test_poses_compose_and_invert_like_matrices() -> None:
    def matrix(pose):
        result = np.eye(4)
        result[:3, :3] = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
        result[:3, 3] = pose[:3]
        return result

    parent = np.asarray([0.2, -0.1, 0.3, 0.5, 0.5, 0.5, 0.5])
    child = np.asarray([0.03, -0.02, 0.01, 0.6, 0.0, -0.8, 0.0])
    np.testing.assert_allclose(
        matrix(compose_poses(parent, child)), matrix(parent) @ matrix(child), atol=1e-12
    )
    np.testing.assert_allclose(
        matrix(invert_pose(child)), np.linalg.inv(matrix(child)), atol=1e-12
    )
    point = np.array([0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        transform_points(parent, point), (matrix(parent) @ [*point, 1])[:3], atol=1e-12
    )
    # Leading dimensions broadcast: one child for a track of parents.
    track = compose_poses(np.stack([parent, child]), child)
    np.testing.assert_allclose(track[0], compose_poses(parent, child))
