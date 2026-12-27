"""Tests for the minimal multi-object HumanDemo artifact layout."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from leanretarget.artifacts import HumanDemoArtifactWriter, load_human_demo_artifact
from leanretarget.contracts import (
    HAND_ORIENTATION_SCHEMA,
    MANO_CLOSED_HAND_SURFACE_SCHEMA,
    CanonicalSupportGeometry,
    HandSurface,
    HandTrajectory,
    HumanDemo,
    HumanDemoSource,
    ObjectAsset,
    ObjectJoint,
    ObjectMesh,
    ObjectTrajectory,
    PreprocessingProvenance,
)


def _pose(frame_count: int, x: float = 0.0) -> np.ndarray:
    pose = np.zeros((frame_count, 7), dtype=np.float32)
    pose[:, 0] = x
    pose[:, 3] = 1.0
    return pose


def _mesh(z: float = 0.0) -> ObjectMesh:
    return ObjectMesh(
        vertices=np.asarray([[0.0, 0.0, z], [0.1, 0.0, z], [0.0, 0.1, z]]),
        faces=np.asarray([[0, 1, 2]], dtype=np.int64),
    )


def _assets() -> dict[str, ObjectAsset]:
    return {
        "box": ObjectAsset(
            asset_id="box",
            root_part="bottom",
            parts={"bottom": _mesh(), "top": _mesh(0.05)},
            joints=(
                ObjectJoint(
                    name="lid",
                    parent="bottom",
                    child="top",
                    joint_type="revolute",
                    axis=(0.0, 0.0, 1.0),
                    origin_pose=(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                ),
            ),
        ),
        "cup": ObjectAsset(asset_id="cup", root_part="body", parts={"body": _mesh()}),
    }


def _make_demo(sequence: str = "two_objects", *, include_orientations: bool = False) -> HumanDemo:
    frame_count = 3
    keypoints = np.zeros((frame_count, 21, 3), dtype=np.float32)
    surface_vertices = np.zeros((frame_count, 4, 3), dtype=np.float32)
    surface_faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    orientations = np.zeros((frame_count, 21, 4), dtype=np.float32)
    orientations[..., 0] = 1.0
    return HumanDemo(
        schema_version="4",
        dataset_id="test_dataset",
        demo_id=f"test_dataset/s01/{sequence}",
        timestamps=np.asarray([0.0, 0.1, 0.2]),
        source=HumanDemoSource(dataset="test", sequence_id=sequence, subject_id="s01"),
        provenance=PreprocessingProvenance(
            preprocessor="test",
            preprocessor_version="2",
            configuration={"crop": [2, 5]},
            operations=("canonicalize",),
        ),
        hands={
            "left": HandTrajectory(
                wrist_pose=_pose(frame_count),
                keypoints=keypoints.copy(),
                validity=np.ones(frame_count, dtype=np.bool_),
                orientations=(orientations.copy() if include_orientations else None),
                orientation_schema=(HAND_ORIENTATION_SCHEMA if include_orientations else None),
            ),
            "right": HandTrajectory(
                wrist_pose=_pose(frame_count),
                keypoints=keypoints,
                validity=np.ones(frame_count, dtype=np.bool_),
                orientations=(orientations.copy() if include_orientations else None),
                orientation_schema=(HAND_ORIENTATION_SCHEMA if include_orientations else None),
            ),
        },
        objects={
            "left_box": ObjectTrajectory(
                asset_id="box",
                root_pose=_pose(frame_count, -0.1),
                joint_names=("lid",),
                q=np.asarray([[0.0], [0.1], [0.2]], dtype=np.float32),
            ),
            "right_cup": ObjectTrajectory(
                asset_id="cup",
                root_pose=_pose(frame_count, 0.1),
                joint_names=(),
                q=np.empty((frame_count, 0), dtype=np.float32),
                validity=np.asarray([True, False, True]),
            ),
        },
        hand_surfaces={"right": HandSurface(vertices=surface_vertices, faces=surface_faces)},
        hand_object_assignments={"left": "left_box", "right": "right_cup"},
    )


def test_writer_creates_minimal_multi_object_layout_and_round_trips(tmp_path: Path) -> None:
    demo = replace(
        _make_demo(),
        hand_object_assignments={},
        support_geometries=(
            CanonicalSupportGeometry(
                "table",
                "box",
                (1.2, 0.8, 0.02),
                (0.1, -0.2, -0.01, 1.0, 0.0, 0.0, 0.0),
            ),
        ),
    )
    sequence_dir = HumanDemoArtifactWriter(tmp_path / "data").write(demo, _assets())

    assert (
        sequence_dir.parent
        == (tmp_path / "data/canonical_human_demos/test_dataset/s01-two_objects").resolve()
    )
    assert (sequence_dir / "trajectory.npz").is_file()
    assert (sequence_dir / "hand_surfaces.npz").is_file()
    asset_root = tmp_path / "data/object_assets/test_dataset"
    assert len(list((asset_root / "box").glob("*/asset.json"))) == 1
    assert len(list((asset_root / "cup").glob("*/asset.json"))) == 1

    manifest = json.loads((sequence_dir / "manifest.json").read_text(encoding="utf-8"))
    assert sequence_dir.name.endswith(manifest["artifact_fingerprint"][:8])
    assert len(manifest["parents"]) == 2
    assert "validity" not in manifest["hands"]["right"]
    assert "validity" in manifest["objects"]["right_cup"]
    with np.load(sequence_dir / "trajectory.npz", allow_pickle=False) as archive:
        assert "object_left_box_root_pose" in archive.files
        assert "object_left_box_q" in archive.files
        assert all(archive[name].dtype != object for name in archive.files)

    loaded = load_human_demo_artifact(sequence_dir)
    assert loaded.demo.demo_id == demo.demo_id
    assert set(loaded.demo.objects) == {"left_box", "right_cup"}
    assert loaded.demo.hand_object_assignments == {}
    assert loaded.demo.hands["right"].validity is None
    np.testing.assert_array_equal(loaded.demo.objects["right_cup"].validity, [True, False, True])
    assert loaded.object_assets["box"].joint_names == ("lid",)
    assert loaded.demo.support_geometries == demo.support_geometries
    table = loaded.demo.support_geometries[0]
    assert table.size_m == (1.2, 0.8, 0.02)
    assert table.pose[:3] == (0.1, -0.2, -0.01)
    # Geometry itself participates in identity, even with unchanged provenance.
    variant = replace(demo, support_geometries=(replace(table, size_m=(0.2, 0.3, 0.02)),))
    other_path = HumanDemoArtifactWriter(tmp_path / "data").write(variant, _assets())
    assert other_path != sequence_dir


def test_verified_hand_surface_descriptor_round_trips_and_changes_identity(
    tmp_path: Path,
) -> None:
    demo = _make_demo()
    original = demo.hand_surfaces["right"]
    topology_fingerprint = hashlib.sha256(
        np.ascontiguousarray(original.faces, dtype=np.int64).tobytes()
    ).hexdigest()
    verified = replace(
        original,
        surface_schema=MANO_CLOSED_HAND_SURFACE_SCHEMA,
        topology_fingerprint=topology_fingerprint,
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
    verified_demo = replace(demo, hand_surfaces={"right": verified})
    writer = HumanDemoArtifactWriter(tmp_path / "data")

    unverified_path = writer.write(demo, _assets())
    verified_path = writer.write(verified_demo, _assets())

    assert verified_path != unverified_path
    loaded = load_human_demo_artifact(verified_path).demo.hand_surfaces["right"]
    assert loaded.verified
    assert loaded.topology_fingerprint == topology_fingerprint
    assert loaded.provenance == verified.provenance


def test_optional_orientations_round_trip_and_change_fingerprint(tmp_path: Path) -> None:
    writer = HumanDemoArtifactWriter(tmp_path / "data")
    orientation_free = writer.write(_make_demo(), _assets())
    oriented_demo = _make_demo(include_orientations=True)
    oriented = writer.write(oriented_demo, _assets())

    assert oriented != orientation_free
    assert writer.write(oriented_demo, _assets()) == oriented
    loaded = load_human_demo_artifact(oriented)
    assert loaded.demo.hands["right"].orientation_schema == HAND_ORIENTATION_SCHEMA
    np.testing.assert_array_equal(
        loaded.demo.hands["right"].orientations,
        oriented_demo.hands["right"].orientations,
    )

    changed_orientations = np.asarray(oriented_demo.hands["right"].orientations).copy()
    changed_orientations[:, :, 0] = 0.0
    changed_orientations[:, :, 1] = 1.0
    changed = replace(
        oriented_demo,
        hands={
            **oriented_demo.hands,
            "right": replace(oriented_demo.hands["right"], orientations=changed_orientations),
        },
    )
    assert writer.write(changed, _assets()) != oriented


def test_multiple_instances_can_reference_one_shared_asset(tmp_path: Path) -> None:
    demo = _make_demo()
    duplicate = replace(
        demo,
        objects={
            "left_box": demo.objects["left_box"],
            "right_box": replace(demo.objects["left_box"], root_pose=_pose(3, 0.2)),
        },
        hand_object_assignments={"left": "left_box", "right": "right_box"},
    )

    sequence_dir = HumanDemoArtifactWriter(tmp_path / "data").write(
        duplicate, {"box": _assets()["box"]}
    )
    loaded = load_human_demo_artifact(sequence_dir)

    assert set(loaded.demo.objects) == {"left_box", "right_box"}
    asset_root = tmp_path / "data/object_assets/test_dataset"
    assert list(asset_root.iterdir()) == [asset_root / "box"]
    assert len(list((asset_root / "box").iterdir())) == 1


def test_same_asset_id_is_scoped_to_each_human_demo_dataset(tmp_path: Path) -> None:
    writer = HumanDemoArtifactWriter(tmp_path / "data")
    first = _make_demo()
    writer.write(first, _assets())
    second = replace(
        first,
        dataset_id="other_dataset",
        demo_id="other_dataset/s01/two_objects",
    )
    second_assets = _assets()
    second_assets["box"] = replace(
        second_assets["box"], parts={"bottom": _mesh(), "top": _mesh(0.2)}
    )

    writer.write(second, second_assets)

    assert (tmp_path / "data/object_assets/test_dataset/box").is_dir()
    assert (tmp_path / "data/object_assets/other_dataset/box").is_dir()


def test_loader_rejects_cross_dataset_asset_reference(tmp_path: Path) -> None:
    writer = HumanDemoArtifactWriter(tmp_path / "data")
    sequence_dir = writer.write(_make_demo(), _assets())
    other = replace(
        _make_demo(),
        dataset_id="other_dataset",
        demo_id="other_dataset/s01/two_objects",
    )
    writer.write(other, _assets())
    manifest_path = sequence_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["objects"]["left_box"]["asset"]["path"] = "../escape"
    fingerprint_core = dict(manifest)
    fingerprint_core.pop("artifact_fingerprint")
    payload = json.dumps(
        fingerprint_core, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    manifest["artifact_fingerprint"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="scoped and relative"):
        load_human_demo_artifact(sequence_dir)


def test_changed_canonical_variants_coexist_immutably(tmp_path: Path) -> None:
    writer = HumanDemoArtifactWriter(tmp_path / "data")
    demo = _make_demo()
    sequence_dir = writer.write(demo, _assets())

    assert writer.write(demo, _assets()) == sequence_dir
    changed = replace(
        demo,
        provenance=replace(demo.provenance, configuration={"crop": [1, 5]}),
    )
    changed_dir = writer.write(changed, _assets())
    assert changed_dir != sequence_dir
    assert changed_dir.parent == sequence_dir.parent
    assert load_human_demo_artifact(sequence_dir).demo.provenance.configuration == {"crop": [2, 5]}
    assert load_human_demo_artifact(changed_dir).demo.provenance.configuration == {"crop": [1, 5]}


def test_changed_object_asset_variants_coexist(tmp_path: Path) -> None:
    writer = HumanDemoArtifactWriter(tmp_path / "data")
    writer.write(_make_demo(), _assets())
    assets = _assets()
    assets["box"] = replace(
        assets["box"],
        parts={"bottom": _mesh(), "top": _mesh(0.1)},
    )

    writer.write(_make_demo("second"), assets)
    assert len(list((tmp_path / "data/object_assets/test_dataset/box").iterdir())) == 2


def test_loader_rejects_corruption_and_legacy_layout(tmp_path: Path) -> None:
    sequence_dir = HumanDemoArtifactWriter(tmp_path / "data").write(_make_demo(), _assets())
    trajectory_path = sequence_dir / "trajectory.npz"
    trajectory_path.write_bytes(trajectory_path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_human_demo_artifact(sequence_dir)

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "manifest.json").write_text(
        json.dumps({"artifact_type": "leanretarget.human_demo", "artifact_schema_version": "4"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="regenerate"):
        load_human_demo_artifact(legacy)
