"""Tests for minimal multi-object HumanDemo contracts."""

import hashlib
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from leanretarget.contracts import (
    HAND_KEYPOINT_NAMES,
    MANO_CLOSED_HAND_SURFACE_SCHEMA,
    HandSurface,
    HandTrajectory,
    HumanDemo,
    HumanDemoSource,
    ObjectAsset,
    ObjectMesh,
    ObjectMeshVariant,
    ObjectTrajectory,
    PreprocessingProvenance,
    object_asset_fingerprint,
)


def _pose(frame_count: int) -> np.ndarray:
    pose = np.zeros((frame_count, 7), dtype=np.float32)
    pose[:, 3] = 1.0
    return pose


def _hand(frame_count: int) -> HandTrajectory:
    keypoints = np.zeros((frame_count, 21, 3), dtype=np.float32)
    return HandTrajectory(wrist_pose=_pose(frame_count), keypoints=keypoints)


def _demo(timestamps: np.ndarray) -> HumanDemo:
    frame_count = len(timestamps)
    return HumanDemo(
        schema_version="3",
        dataset_id="dataset",
        demo_id="dataset/sequence",
        timestamps=timestamps,
        source=HumanDemoSource(dataset="dataset", sequence_id="sequence"),
        provenance=PreprocessingProvenance(
            preprocessor="dataset", preprocessor_version="1"
        ),
        hands={"right": _hand(frame_count)},
        objects={
            "left_object": ObjectTrajectory(
                asset_id="cup",
                root_pose=_pose(frame_count),
                joint_names=(),
                q=np.empty((frame_count, 0), dtype=np.float32),
            ),
            "right_object": ObjectTrajectory(
                asset_id="box",
                root_pose=_pose(frame_count),
                joint_names=("lid",),
                q=np.zeros((frame_count, 1), dtype=np.float32),
            ),
        },
    )


@pytest.mark.parametrize(
    ("timestamps", "message"),
    [
        (np.asarray([]), "non-empty"),
        (np.asarray([0.0, 0.0]), "strictly increasing"),
        (np.asarray([0.0, np.nan]), "finite"),
    ],
)
def test_human_demo_rejects_invalid_timestamps(
    timestamps: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _demo(timestamps)


def test_hand_rejects_wrist_translation_that_differs_from_keypoint_zero() -> None:
    hand = _hand(2)
    hand.wrist_pose[:, 0] = 1.0

    with pytest.raises(ValueError, match="keypoint 0"):
        replace(_demo(np.asarray([0.0, 0.1])), hands={"right": hand})


@pytest.mark.parametrize(
    ("orientations", "schema", "message"),
    [
        (np.zeros((2, 21, 4)), None, "require orientation_schema"),
        (np.zeros((2, 21, 4)), "unknown", "must be 'mano21_anatomical'"),
        (np.zeros((2, 21, 4)), "mano21_anatomical", "unit wxyz"),
    ],
)
def test_hand_rejects_invalid_orientation_capability(
    orientations: np.ndarray, schema: str | None, message: str
) -> None:
    hand = replace(
        _hand(2), orientations=orientations, orientation_schema=schema
    )

    with pytest.raises(ValueError, match=message):
        replace(_demo(np.asarray([0.0, 0.1])), hands={"right": hand})


def _verified_surface() -> HandSurface:
    vertices = np.zeros((2, 4, 3), dtype=np.float32)
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    topology = hashlib.sha256(faces.tobytes()).hexdigest()
    return HandSurface(
        vertices=vertices,
        faces=faces,
        surface_schema=MANO_CLOSED_HAND_SURFACE_SCHEMA,
        topology_fingerprint=topology,
        frame="benchmark_world",
        unit="m",
        source_fingerprint="a" * 64,
        provenance={
            "producer": "test",
            "producer_version": "1",
            "vertex_order": "mano_778_native",
            "face_winding": "source_native",
            "source_model_sha256": "a" * 64,
        },
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"surface_schema": None}, "partial descriptor"),
        ({"frame": "mano_local"}, "frame"),
        ({"topology_fingerprint": "b" * 64}, "topology fingerprint mismatch"),
        (
            {"provenance": {**_verified_surface().provenance, "source_model_sha256": "b" * 64}},
            "does not match provenance",
        ),
    ],
)
def test_hand_surface_rejects_incomplete_or_unverified_descriptors(
    changes: dict[str, object], message: str
) -> None:
    surface = replace(_verified_surface(), **cast(Any, changes))

    with pytest.raises((TypeError, ValueError), match=message):
        replace(
            _demo(np.asarray([0.0, 0.1])),
            hand_surfaces={"right": surface},
        )


def test_object_rejects_q_that_does_not_match_joint_names() -> None:
    demo = _demo(np.asarray([0.0, 0.1]))
    lid = replace(demo.objects["right_object"], q=np.empty((2, 0)))
    with pytest.raises(ValueError, match="q must have shape"):
        replace(demo, objects={"right_object": lid})


def test_fingertips_keep_their_mano21_indices() -> None:
    """Saved keypoints and robot landmark mappings use these positions."""
    assert HAND_KEYPOINT_NAMES[0] == "wrist"
    assert [HAND_KEYPOINT_NAMES[index] for index in (4, 8, 12, 16, 20)] == [
        "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip",
    ]


def test_object_mesh_variant_is_optional_but_part_of_asset_identity() -> None:
    mesh = ObjectMesh(
        vertices=np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]),
        faces=np.asarray([[0, 1, 2]], dtype=np.int64),
    )
    plain = ObjectAsset(asset_id="box", root_part="body", parts={"body": mesh})
    variant = ObjectAsset(
        asset_id="box",
        root_part="body",
        parts={"body": mesh},
        mesh_variants={
            "watertight": {
                "body": ObjectMeshVariant(
                    mesh=mesh,
                    frame="object_part_local",
                    unit="m",
                    scale=1.0,
                    provenance={"source": "fixture"},
                )
            }
        },
    )

    assert plain.mesh_variants == {}
    assert object_asset_fingerprint(plain) != object_asset_fingerprint(variant)
