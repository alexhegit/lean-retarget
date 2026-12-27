"""Shared camera settings for RL diagnostics and saved trajectory videos."""

import math
from collections.abc import Mapping

import numpy as np


def camera_options_from_mapping(
    value: Mapping[str, object], *, allow_auto_distance: bool = False,
) -> dict[str, object]:
    """Validate camera distances in meters, angles in degrees and optional xyz target."""
    if set(value) != {"distance", "lookat", "elevation", "azimuth", "tracking"}:
        raise ValueError("video.camera requires distance, lookat, elevation, azimuth, tracking")
    result = dict(value)
    for name in ("distance", "elevation", "azimuth"):
        number = value[name]
        if name == "distance" and number is None and allow_auto_distance:
            continue
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise TypeError(f"video.camera.{name} must be numeric")
        if not math.isfinite(number) or (name == "distance" and number <= 0):
            raise ValueError(f"invalid video.camera.{name}")
        result[name] = float(number)
    if not isinstance(value["tracking"], bool):
        raise TypeError("video.camera.tracking must be a boolean")
    if value["tracking"] and value["distance"] is None:
        raise ValueError("video.camera.tracking=true requires an explicit distance")
    lookat = value["lookat"]
    if lookat is not None:
        if not isinstance(lookat, (list, tuple)) or len(lookat) != 3:
            raise ValueError("video.camera.lookat must be null or an xyz vector")
        if any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
            for x in lookat
        ):
            raise ValueError("video.camera.lookat must contain finite numbers")
        result["lookat"] = [float(x) for x in lookat]
    return result


def fit_reference_camera(
    points, *, elevation, azimuth, fovy, width=1280, height=720,
    header_height=0, near=0.01, lookat=None,
):
    """Fit static world points to a MuJoCo free camera, reserving image margins.

    The camera axes use MuJoCo's azimuth/elevation convention. Perspective
    constraints include each point's depth; a world-space bounding sphere is
    unnecessarily wide for flat hands and articulated objects.
    """
    azimuth, elevation = np.radians([azimuth, elevation])
    ca, sa, ce, se = np.cos(azimuth), np.sin(azimuth), np.cos(elevation), np.sin(elevation)
    basis = np.array([[sa, -ca, 0], [-se * ca, -se * sa, ce], [ce * ca, ce * sa, se]])
    projected = np.asarray(points) @ basis.T
    tangent = math.tan(math.radians(fovy) / 2)
    # Leave 10% at each edge; the header needs its own space above the subject.
    horizontal = tangent * width / height * 0.8
    bottom = tangent * 0.8
    top = tangent * (1 - 2 * max(0.1, header_height / height + 0.03))
    if top <= 0:
        raise ValueError("video diagnostic header leaves too little space for automatic framing")

    if lookat is None:
        x, y, z = projected.T
        # Each side of the frustum bounds the eye's position. Intersect those
        # intervals to find the closest camera that fits every selected point.
        left = np.max(x - horizontal * z)
        right = np.min(x + horizontal * z)
        lower = np.max(y - top * z)
        upper = np.min(y + bottom * z)
        eye_z = min(
            (right - left) / (2 * horizontal),
            (upper - lower) / (top + bottom),
            z.min() - near,
        )
        center = np.array([
            (left + right) / 2,
            (lower + upper + (top - bottom) * eye_z) / 2,
            (z.min() + z.max()) / 2,
        ])
        lookat = (center @ basis).tolist()
        distance = center[2] - eye_z
    else:
        x, y, z = (projected - np.asarray(lookat) @ basis.T).T
        distance = max(
            np.max(np.abs(x) / horizontal - z),
            np.max(y / top - z),
            np.max(-y / bottom - z),
            near - z.min(),
        )
    return list(lookat), float(distance)
