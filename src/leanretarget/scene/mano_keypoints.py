"""Method-local MANO fingertip selection on the unchanged 778-vertex surface."""

import numpy as np

MANO21_TIP_INDICES = (4, 8, 12, 16, 20)
# Thumb, index, middle, ring, pinky. Checked separately on both licensed meshes.
# Distal pad arc: normals approximately halfway between palmward and tipward.
# Prefer the central curved surface over lateral vertices with a closer distance.
MANO_FINGERTIP_VERTEX_IDS = {
    "right": (766, 327, 442, 576, 691),
    "left": (766, 332, 442, 578, 694),
}


def select_mano_fingertips(keypoints, vertices, side, profile="native"):
    """Replace only the five tips; accept either a frame or a frame sequence."""
    if profile == "native":
        return np.asarray(keypoints)
    if profile != "surface":
        raise ValueError("fingertip_keypoints must be 'native' or 'surface'")
    points = np.array(keypoints, copy=True)
    points[..., MANO21_TIP_INDICES, :] = np.asarray(vertices)[
        ..., MANO_FINGERTIP_VERTEX_IDS[side], :
    ]
    return points
