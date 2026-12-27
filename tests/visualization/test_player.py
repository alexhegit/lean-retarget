"""The player on a fake Viser server: what it sends, and what it shows."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from leanretarget.visualization.player import Player
from leanretarget.visualization.scene import (
    DeformingMesh,
    Frame,
    Lines,
    Points,
    RigidMesh,
    Scene,
    resample,
    resample_valid,
)

TRIANGLE = {
    "vertices": np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]]),
    "faces": np.array([[0, 1, 2]]),
}
STYLE = {"color": (100, 120, 140)}


class _Server:
    """Keeps the handles that are created in the scene, and the controls by name."""

    def __init__(self):
        self.handles, self.controls, self.markdown = {}, {}, []
        self.scene = self.gui = self
        self.initial_camera = SimpleNamespace()

    def atomic(self):
        return nullcontext()

    def set_up_direction(self, direction):
        assert direction == "+z"

    def add_grid(self, name, **options):
        pass

    def _add(self, name, **properties):
        assert name not in self.handles  # Geometry is sent only once.
        self.handles[name] = SimpleNamespace(visible=True, **properties)
        return self.handles[name]

    add_mesh_simple = add_point_cloud = add_line_segments = add_frame = _add

    def add_markdown(self, content):
        self.markdown.append(SimpleNamespace(content=content))
        return self.markdown[-1]

    def _control(self, name, *, initial_value, **options):
        self.controls[name] = SimpleNamespace(value=initial_value, on_update=lambda callback: None)
        return self.controls[name]

    add_slider = add_checkbox = add_number = _control


def _poses(*x):
    return np.array([[value, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] for value in x])


def _player(*tracks, frames=2, **scene):
    server = _Server()
    return server, Player(server, Scene(
        title="Scene", timestamps=np.arange(frames) * 0.1, tracks=tracks, **scene
    ))


def test_a_track_is_shown_while_all_of_its_layers_are_on() -> None:
    server, player = _player(
        RigidMesh(name="/a", layers=("Left", "Mesh"), poses=_poses(0, 1), **TRIANGLE, **STYLE),
        RigidMesh(name="/b", layers=("Right", "Mesh"), poses=_poses(0, 1), **TRIANGLE, **STYLE),
        hidden=frozenset({"Right"}),
    )
    assert [name for name in server.controls if name in ("Left", "Right", "Mesh")] == [
        "Left", "Right", "Mesh",
    ]
    assert set(server.handles) == {"/a"}  # A hidden mesh is not even sent.
    server.controls["Right"].value = True
    player.render(1)
    assert server.handles["/b"].visible and server.handles["/b"].position[0] == 1
    server.controls["Mesh"].value = False
    player.render(1)
    assert not server.handles["/a"].visible and not server.handles["/b"].visible


def test_every_kind_of_track_follows_the_frame() -> None:
    points = np.arange(12.0).reshape(2, 2, 3)
    server, player = _player(
        DeformingMesh(name="/hand", vertices=points, faces=TRIANGLE["faces"], **STYLE),
        Points(name="/points", positions=points, size=0.01, **STYLE),
        Lines(name="/lines", positions=points, edges=np.array([[1, 0]]), **STYLE),
        Frame(name="/frame", poses=_poses(0, 1)),
    )
    player.render(1)
    np.testing.assert_array_equal(server.handles["/hand"].vertices, points[1])
    np.testing.assert_array_equal(server.handles["/points"].points, points[1])
    np.testing.assert_array_equal(server.handles["/lines"].points, [points[1][[1, 0]]])
    np.testing.assert_array_equal(server.handles["/frame"].position, [1, 0, 0])
    assert "1/1" in server.markdown[1].content


def test_a_track_disappears_in_frames_that_are_not_valid() -> None:
    server, player = _player(RigidMesh(
        name="/a", poses=_poses(0, 1), valid=np.array([True, False]), **TRIANGLE, **STYLE
    ))
    assert server.handles["/a"].visible
    player.render(1)
    assert not server.handles["/a"].visible
    assert server.handles["/a"].position[0] == 0  # Its pose is meaningless then.


def test_the_first_view_shows_what_moves() -> None:
    server, _ = _player(
        RigidMesh(name="/fixed", poses=_poses(9, 9), **TRIANGLE, **STYLE),
        RigidMesh(name="/moving", poses=_poses(2, 4), **TRIANGLE, **STYLE),
    )
    np.testing.assert_allclose(server.initial_camera.look_at, [3, 0, 0])


def test_scenes_with_inconsistent_tracks_are_rejected() -> None:
    mesh = {"poses": _poses(0, 1), **TRIANGLE, **STYLE}
    with pytest.raises(ValueError, match="different names"):
        _player(RigidMesh(name="/a", **mesh), RigidMesh(name="/a", **mesh))
    with pytest.raises(ValueError, match="/a does not cover the timestamps"):
        _player(RigidMesh(name="/a", **mesh), frames=3)


def test_resampled_values_need_both_neighbors_valid() -> None:
    times, wanted = [0.0, 1.0, 2.0], [0.0, 0.5, 1.0, 2.0]
    values = np.array([[0.0], [2.0], [4.0]])
    np.testing.assert_allclose(resample(times, values, wanted)[:, 0], [0, 1, 2, 4])
    np.testing.assert_array_equal(
        resample_valid(times, np.array([True, False, True]), wanted), [True, False, False, True]
    )
    assert resample_valid(times, None, wanted) is None
    with pytest.raises(ValueError, match="outside"):
        resample(times, values, [2.5])
