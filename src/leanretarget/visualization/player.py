"""Play a scene in the browser with Viser."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np
import viser
from unisim.visualization.playback_clock import PlaybackClock
from unisim.visualization.viser_playback_controls import PlaybackTimelineGui
from unisim.visualization.viser_utils import set_handle_property

from leanretarget.visualization.scene import (
    DeformingMesh,
    Frame,
    Lines,
    Points,
    RigidMesh,
    Scene,
    Track,
)

LOGGER = logging.getLogger(__name__)
UPDATE_HZ = 30.0
# Messages per websocket window; one playback frame (a pose per mesh, robot and ghost) must
# fit in one, or the browser draws part of a frame, e.g. the robot ahead of its ghost.
FRAME_WINDOW_MESSAGES = 8192


class Player:
    """The meshes and controls of one scene in a Viser server."""

    def __init__(self, server: Any, scene: Scene) -> None:
        self.scene = scene
        self._server = server
        self._lock = threading.RLock()
        # A mesh is sent when it is first shown: deforming hands and collision shapes are large.
        self._handles: dict[str, Any] = {}
        self._frames: dict[str, int] = {}
        server.scene.set_up_direction("+z")
        server.scene.add_grid(
            "/world/grid", width=2.0, height=2.0, cell_size=0.05, section_size=0.25, plane="xy"
        )
        gui = server.gui
        gui.add_markdown(f"## {scene.title}\n\n{scene.description}")
        self._time = gui.add_markdown("")
        self._clock = PlaybackClock(scene.timestamps, playing=True)
        self._timeline = PlaybackTimelineGui(gui, self._clock, on_seek=self.render)
        self._layers = {
            layer: gui.add_checkbox(layer, initial_value=layer not in scene.hidden)
            for layer in scene.layers
        }
        for checkbox in self._layers.values():
            checkbox.on_update(self._refresh)
        self._contacts = None
        if scene.contacts is not None:
            from leanretarget.visualization.human_contacts import HumanContactOverlay

            self._contacts = HumanContactOverlay(server, scene.contacts, self._refresh)
        self._aim_camera()
        self.render(0)

    def _aim_camera(self) -> None:
        """Let a page open with a view of everything that moves."""
        moving = [
            np.asarray(track.poses)[:, :3] for track in self.scene.tracks
            if isinstance(track, RigidMesh) and np.ptp(track.poses, axis=0).any()
        ]
        if moving:
            points = np.concatenate(moving)
            center, size = (points.min(axis=0) + points.max(axis=0)) / 2, np.ptp(points, axis=0)
            camera = self._server.initial_camera
            camera.look_at = center
            # At 0.8 times its size, everything fits into the field of view of 75 degrees.
            distance = max(0.8, 0.8 * float(size.max()))
            camera.position = center + distance * np.array([0.6, 0.6, 0.53])

    def advance(self) -> None:
        """Show the frame of the current time."""
        frame = self._clock.advance()
        if self._timeline.sync(frame):
            self.render(frame)

    def shown(self, *layers: str) -> bool:
        return all(self._layers[layer].value for layer in layers)

    def render(self, frame: int) -> None:
        with self._lock, self._server.atomic():
            for track in self.scene.tracks:
                visible = self.shown(*track.layers) and (
                    track.valid is None or bool(track.valid[frame])
                )
                if visible:
                    self._draw(track, frame)
                if track.name in self._handles:
                    set_handle_property(self._handles[track.name], "visible", visible)
            if self._contacts is not None:
                self._contacts.render(frame, self.shown)
            self._time.content = (
                f"Frame **{frame}/{len(self.scene.timestamps) - 1}**  "
                f"Time **{self.scene.timestamps[frame]:.3f} s**"
            )

    def _refresh(self, _event: Any) -> None:
        self.render(self._clock.current_frame)

    def _draw(self, track: Track, frame: int) -> None:
        """Bring the handle of a track to a frame; the first time, create it."""
        if self._frames.get(track.name) == frame:
            return
        self._frames[track.name] = frame
        state = _state(track, frame)
        if track.name not in self._handles:
            self._handles[track.name] = _create(self._server.scene, track, state)
            return
        for name, value in state.items():
            set_handle_property(self._handles[track.name], name, value)


def _state(track: Track, frame: int) -> dict[str, np.ndarray]:
    """The properties of a Viser handle that change from frame to frame."""
    match track:
        case RigidMesh() | Frame():
            pose = np.asarray(track.poses[frame], dtype=np.float32)
            return {"position": pose[:3], "wxyz": pose[3:]}
        case DeformingMesh():
            return {"vertices": np.asarray(track.vertices[frame], dtype=np.float32)}
        case Points():
            return {"points": np.asarray(track.positions[frame], dtype=np.float32)}
        case Lines():
            return {"points": np.asarray(track.positions[frame][track.edges], dtype=np.float32)}
    raise TypeError(f"the player cannot draw a {type(track).__name__}")


def _create(api: Any, track: Track, state: dict[str, np.ndarray]) -> Any:
    match track:
        case RigidMesh() | DeformingMesh():
            return api.add_mesh_simple(track.name, **{
                "vertices": np.asarray(track.vertices, dtype=np.float32), **state,
                "faces": np.asarray(track.faces, dtype=np.uint32), "color": track.color,
                "opacity": track.opacity, "side": "double",
            })
        case Points():
            return api.add_point_cloud(
                track.name, **state, colors=track.color, point_size=track.size,
                point_shape="circle", precision="float32",
            )
        case Lines():
            return api.add_line_segments(track.name, **state, colors=track.color, line_width=3.0)
        case Frame():
            return api.add_frame(track.name, **state, axes_length=0.04, axes_radius=0.002)


def start_server(host: str, port: int, label: str) -> viser.ViserServer:
    """A Viser server that sends every playback frame as a whole.

    Viser splits its broadcast queue into windows of 128 messages (``max_window_size`` of the
    private ``AsyncMessageBuffer``; there is no public setting). A frame of a two-arm scene with
    its ghost has about 500 pose updates, so the browser could render between the windows.
    """
    server = viser.ViserServer(host=host, port=port, label=f"leanretarget: {label}")
    buffer = getattr(getattr(server, "_websock_server", None), "_broadcast_buffer", None)
    if buffer is not None and hasattr(buffer, "max_window_size"):
        buffer.max_window_size = max(buffer.max_window_size, FRAME_WINDOW_MESSAGES)
    display_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    LOGGER.info("Viser viewer: http://%s:%d", display_host, server.get_port())
    return server


def run_until_interrupted(server: viser.ViserServer, advance: Any) -> None:
    try:
        while True:
            advance()
            time.sleep(1.0 / UPDATE_HZ)
    except KeyboardInterrupt:
        LOGGER.info("stopping the viewer")
    finally:
        server.stop()


def play(scene: Scene, host: str, port: int) -> None:
    """Show a scene until the process receives an interrupt."""
    server = start_server(host, port, scene.title)
    run_until_interrupted(server, Player(server, scene).advance)
