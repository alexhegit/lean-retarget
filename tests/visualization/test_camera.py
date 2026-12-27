"""Camera framing checks against MuJoCo's own camera axes."""

from itertools import product

import numpy as np
import pytest

from leanretarget.physics_retarget.tracking.training.playback import _camera_kwargs
from leanretarget.visualization.camera import camera_options_from_mapping, fit_reference_camera


@pytest.mark.parametrize("azimuth,elevation", [(90, -30), (35, -65)])
@pytest.mark.parametrize("width,height", [(1280, 720), (720, 1280)])
@pytest.mark.parametrize("lookat", [None, [0.2, -0.1, 0.8]])
def test_auto_frame_fits_native_perspective_and_leaves_header_space(
    azimuth, elevation, width, height, lookat,
):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>'
    )
    corners = np.array(list(product((-1, 1), repeat=3)))
    points = np.concatenate((corners * [.2, .1, .05], corners * [.1, .3, .2] + [.4, .2, .5]))
    target, distance = fit_reference_camera(
        points, azimuth=azimuth, elevation=elevation, fovy=model.vis.global_.fovy,
        width=width, height=height, header_height=106, lookat=lookat,
    )
    if lookat is not None:
        assert target == lookat
    camera = mujoco.MjvCamera()
    camera.lookat, camera.distance = target, distance
    camera.azimuth, camera.elevation = azimuth, elevation
    scene = mujoco.MjvScene(model, maxgeom=10)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mujoco.mjv_updateScene(
        model, data, mujoco.MjvOption(), None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene,
    )
    left, right = scene.camera
    delta = points - (left.pos + right.pos) / 2
    depth = delta @ left.forward
    tangent = (left.frustum_top - left.frustum_bottom) / (2 * left.frustum_near)
    x = delta @ np.cross(left.forward, left.up) / (depth * tangent * width / height)
    y = delta @ left.up / (depth * tangent)
    assert np.all(depth > 0)
    assert np.max(np.abs(x)) <= 0.8 + 1e-6
    assert y.min() >= -0.8 - 1e-6
    assert y.max() <= 1 - 2 * max(0.1, 106 / height + 0.03) + 1e-6


def test_manual_camera_needs_no_reference_geometry():
    camera = dict(distance=.8, lookat=[.1, -.2, 1.0], elevation=-40, azimuth=45, tracking=False)
    result = _camera_kwargs(object(), camera)
    assert result == {f"cam_{name}": value for name, value in camera.items()}


def test_auto_distance_is_opt_in_and_requires_static_camera():
    camera = dict(distance=None, lookat=None, elevation=-30, azimuth=90, tracking=False)
    assert camera_options_from_mapping(camera, allow_auto_distance=True)["distance"] is None
    with pytest.raises(TypeError, match="distance"):
        camera_options_from_mapping(camera)
    with pytest.raises(ValueError, match="explicit distance"):
        camera_options_from_mapping({**camera, "tracking": True}, allow_auto_distance=True)
