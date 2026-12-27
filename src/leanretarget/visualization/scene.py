"""What the player shows: a timeline and tracks, grouped into layers that can be switched off."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from leanretarget.visualization.human_contacts import HumanContactScene

Color = tuple[int, int, int]
SIDE_COLORS: dict[str, Color] = {"right": (70, 130, 255), "left": (255, 120, 150)}


@dataclass(frozen=True, kw_only=True)
class Track:
    """Something that is drawn in every frame in which it is valid."""

    name: str  # The path in the Viser scene.
    # Each layer has a checkbox; the track is shown while all of its layers are on.
    layers: tuple[str, ...] = ()
    color: Color
    opacity: float | None = None
    valid: np.ndarray | None = None  # (T,); None: in all frames.


@dataclass(frozen=True, kw_only=True)
class RigidMesh(Track):
    vertices: np.ndarray
    faces: np.ndarray
    poses: np.ndarray  # (T, 7)


@dataclass(frozen=True, kw_only=True)
class DeformingMesh(Track):
    vertices: np.ndarray  # (T, V, 3)
    faces: np.ndarray


@dataclass(frozen=True, kw_only=True)
class Points(Track):
    positions: np.ndarray  # (T, N, 3)
    size: float


@dataclass(frozen=True, kw_only=True)
class Lines(Track):
    positions: np.ndarray  # (T, N, 3)
    edges: np.ndarray  # (E, 2), the points that each line connects.


@dataclass(frozen=True, kw_only=True)
class Frame(Track):
    """Coordinate axes, which have their own colors."""

    color: Color = (0, 0, 0)
    poses: np.ndarray  # (T, 7)


@dataclass(frozen=True, kw_only=True)
class Scene:
    title: str
    description: str = ""  # Markdown.
    timestamps: np.ndarray
    tracks: tuple[Track, ...]
    hidden: frozenset[str] = frozenset()  # Layers that are off at first.
    contacts: HumanContactScene | None = None

    def __post_init__(self) -> None:
        if not self.tracks:
            raise ValueError("there is nothing to show")
        if len({track.name for track in self.tracks}) != len(self.tracks):
            raise ValueError("the tracks of a scene need different names")
        for track in self.tracks:
            for name in ("poses", "positions", "valid"):
                value = getattr(track, name, None)
                if value is not None and len(value) != len(self.timestamps):
                    raise ValueError(f"{track.name} does not cover the timestamps of the scene")

    @property
    def layers(self) -> tuple[str, ...]:
        """In the order of the tracks, the first layers of all tracks before the second ones."""
        depth = max(len(track.layers) for track in self.tracks)
        return tuple(dict.fromkeys(
            track.layers[i] for i in range(depth) for track in self.tracks if i < len(track.layers)
        ))


def resample(source_times, values: np.ndarray, times) -> np.ndarray:
    """Interpolate any array linearly along its first dimension."""
    left, right, alpha = _neighbors(source_times, times)
    alpha = alpha.reshape(-1, *(1,) * (values.ndim - 1))
    return values[left] + alpha * (values[right] - values[left])


def resample_valid(source_times, valid: np.ndarray | None, times) -> np.ndarray | None:
    """Valid where both neighbors that contribute are."""
    if valid is None:
        return None
    left, right, alpha = _neighbors(source_times, times)
    return valid[left] & (valid[right] | (alpha == 0))


def _neighbors(source_times, times):
    source_times, times = np.asarray(source_times, float), np.asarray(times, float)
    if times[0] < source_times[0] - 1e-9 or times[-1] > source_times[-1] + 1e-9:
        raise ValueError("the timestamps lie outside those of the source")
    position = np.interp(times, source_times, np.arange(len(source_times)))
    # A frame of the source stays that frame despite rounding.
    nearest = np.rint(position)
    position = np.where(np.abs(position - nearest) < 1e-9, nearest, position)
    left = np.floor(position).astype(int)
    right = np.minimum(left + 1, len(source_times) - 1)
    return left, right, position - left
