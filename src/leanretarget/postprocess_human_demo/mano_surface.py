"""MANO wrist-cap topology for imported human surfaces."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict

import numpy as np

from leanretarget.contracts import MANO_CLOSED_HAND_SURFACE_SCHEMA

MANOTORCH_COMMIT = "a2a70c591f91551078b7bb2af9b5d9f275b626e0"
MANO_VERTEX_COUNT = 778
MANO_OPEN_FACE_COUNT = 1538
MANO_WRIST_CLOSING_FACE_COUNT = 14
MANO_CLOSED_FACE_COUNT = MANO_OPEN_FACE_COUNT + MANO_WRIST_CLOSING_FACE_COUNT
MANO_OPEN_TOPOLOGY_IDENTITY = "mano_open_778_native"

_RIGHT_WRIST_CLOSING_FACES = np.asarray(
    [
        [92, 38, 122],
        [234, 92, 122],
        [239, 234, 122],
        [279, 239, 122],
        [215, 279, 122],
        [215, 122, 118],
        [215, 118, 117],
        [215, 117, 119],
        [215, 119, 120],
        [215, 120, 108],
        [215, 108, 79],
        [215, 79, 78],
        [215, 78, 121],
        [214, 215, 121],
    ],
    dtype=np.int64,
)


class VerifiedSurfaceDescriptor(TypedDict, total=False):
    """Typed keyword payload for a verified canonical ``HandSurface``."""

    surface_schema: str
    topology_fingerprint: str
    frame: str
    unit: str
    source_fingerprint: str
    provenance: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class ManoSurfaceTopology:
    """Validated side-specific MANO faces and their reproducible identity."""

    side: str
    faces: np.ndarray
    closed: bool
    fingerprint: str

    @property
    def surface_schema(self) -> str | None:
        """Return the public verified schema only for the closed topology."""
        return MANO_CLOSED_HAND_SURFACE_SCHEMA if self.closed else None

    @property
    def topology_identity(self) -> str:
        """Return the provenance identity for closed or native-open faces."""
        return self.surface_schema or MANO_OPEN_TOPOLOGY_IDENTITY

    @property
    def face_winding(self) -> str:
        """Describe the side-specific face winding retained by the helper."""
        if self.closed:
            return "manotorch_closed_faces_side_native"
        return "licensed_mano_model_faces_side_native"


def build_mano_surface_topology(
    native_faces: np.ndarray,
    side: str,
    *,
    close_wrist_topology: bool,
) -> ManoSurfaceTopology:
    """Validate native MANO faces and optionally append the MANO wrist cap."""
    if side not in {"left", "right"}:
        raise ValueError("MANO surface side must be 'left' or 'right'")
    if not isinstance(close_wrist_topology, bool):
        raise TypeError("close_wrist_topology must be boolean")
    native = _validated_faces(
        native_faces,
        expected_face_count=MANO_OPEN_FACE_COUNT,
        label=f"{side} native MANO faces",
    )
    if close_wrist_topology:
        closing = _RIGHT_WRIST_CLOSING_FACES
        if side == "left":
            closing = closing[:, [2, 1, 0]]
        faces = np.ascontiguousarray(np.concatenate([native, closing]), dtype=np.int64)
    else:
        faces = native
    return validate_mano_surface_topology(
        faces,
        side,
        closed=close_wrist_topology,
    )


def validate_mano_surface_topology(
    faces: np.ndarray,
    side: str,
    *,
    closed: bool,
) -> ManoSurfaceTopology:
    """Validate already selected MANO faces and derive their fingerprint."""
    if side not in {"left", "right"}:
        raise ValueError("MANO surface side must be 'left' or 'right'")
    if not isinstance(closed, bool):
        raise TypeError("closed must be boolean")
    expected_face_count = MANO_CLOSED_FACE_COUNT if closed else MANO_OPEN_FACE_COUNT
    values = _validated_faces(
        faces,
        expected_face_count=expected_face_count,
        label=f"{side} {'closed' if closed else 'open'} MANO faces",
    )
    return ManoSurfaceTopology(
        side=side,
        faces=values,
        closed=closed,
        fingerprint=_faces_fingerprint(values),
    )


def verified_surface_descriptor(
    topology: ManoSurfaceTopology,
    *,
    producer: str,
    producer_version: str,
    source_model_sha256: str,
    manotorch_commit: str = MANOTORCH_COMMIT,
) -> VerifiedSurfaceDescriptor:
    """Return the complete verified ``HandSurface`` descriptor for closed faces."""
    if not topology.closed or topology.surface_schema is None:
        return VerifiedSurfaceDescriptor()
    return VerifiedSurfaceDescriptor(
        surface_schema=topology.surface_schema,
        topology_fingerprint=topology.fingerprint,
        frame="benchmark_world",
        unit="m",
        source_fingerprint=source_model_sha256,
        provenance={
            "producer": producer,
            "producer_version": producer_version,
            "vertex_order": "licensed_mano_778_native",
            "face_winding": topology.face_winding,
            "manotorch_commit": manotorch_commit,
            "source_model_sha256": source_model_sha256,
        },
    )


def _validated_faces(
    faces: np.ndarray,
    *,
    expected_face_count: int,
    label: str,
) -> np.ndarray:
    values = np.asarray(faces)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"{label} must use an integer dtype")
    if values.shape != (expected_face_count, 3):
        raise ValueError(f"{label} must have shape ({expected_face_count}, 3), got {values.shape}")
    if values.min() < 0 or values.max() >= MANO_VERTEX_COUNT:
        raise ValueError(f"{label} contain invalid vertex indices")
    return np.ascontiguousarray(values, dtype=np.int64)


def _faces_fingerprint(faces: np.ndarray) -> str:
    values = np.ascontiguousarray(faces, dtype=np.int64)
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()
