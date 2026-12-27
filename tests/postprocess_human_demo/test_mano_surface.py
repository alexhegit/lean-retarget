"""Focused checks for shared MANO wrist topology semantics."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from leanretarget.contracts import MANO_CLOSED_HAND_SURFACE_SCHEMA
from leanretarget.postprocess_human_demo.mano_surface import (
    MANO_OPEN_TOPOLOGY_IDENTITY,
    build_mano_surface_topology,
)


def _native_faces() -> np.ndarray:
    return np.tile(np.asarray([[0, 1, 2]], dtype=np.int32), (1538, 1))


def test_mano_wrist_closure_matches_side_specific_manotorch_winding() -> None:
    native = _native_faces()
    right = build_mano_surface_topology(native, "right", close_wrist_topology=True)
    left = build_mano_surface_topology(native, "left", close_wrist_topology=True)

    assert right.faces.dtype == np.int64
    assert right.faces.flags.c_contiguous
    assert right.faces.shape == (1552, 3)
    assert left.faces.shape == (1552, 3)
    np.testing.assert_array_equal(right.faces[:1538], native)
    np.testing.assert_array_equal(left.faces[:1538], native)
    np.testing.assert_array_equal(right.faces[-1], [214, 215, 121])
    np.testing.assert_array_equal(left.faces[-1], [121, 215, 214])
    np.testing.assert_array_equal(left.faces[1538:], right.faces[1538:, ::-1])
    assert right.surface_schema == MANO_CLOSED_HAND_SURFACE_SCHEMA
    assert right.fingerprint == hashlib.sha256(right.faces.tobytes()).hexdigest()
    assert right.fingerprint != left.fingerprint


def test_native_open_mano_topology_stays_unverified_and_unmodified() -> None:
    native = _native_faces()
    opened = build_mano_surface_topology(native, "right", close_wrist_topology=False)

    assert opened.faces.shape == (1538, 3)
    np.testing.assert_array_equal(opened.faces, native)
    assert opened.surface_schema is None
    assert opened.topology_identity == MANO_OPEN_TOPOLOGY_IDENTITY


@pytest.mark.parametrize(
    ("faces", "error", "message"),
    [
        (
            np.zeros((1538, 3), dtype=np.float32),
            TypeError,
            "integer dtype",
        ),
        (
            np.zeros((2, 3), dtype=np.int64),
            ValueError,
            r"shape \(1538, 3\)",
        ),
        (
            np.full((1538, 3), 778, dtype=np.int64),
            ValueError,
            "invalid vertex indices",
        ),
    ],
)
def test_mano_surface_topology_rejects_invalid_native_faces(
    faces: np.ndarray,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        build_mano_surface_topology(
            faces,
            "right",
            close_wrist_topology=True,
        )
