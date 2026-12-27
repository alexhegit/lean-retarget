"""Fixed object points: the sampler, their contract and their artifact."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from leanretarget.artifacts import (
    HumanDemoArtifactWriter,
    PostprocessedHumanDemoArtifactWriter,
    load_postprocessed_human_demo_artifact,
)
from leanretarget.contracts import (
    CanonicalSupportGeometry,
    HandSurface,
    HandTrajectory,
    HumanDemo,
    HumanDemoSource,
    ObjectAsset,
    ObjectJoint,
    ObjectMesh,
    ObjectPointProfilePart,
    ObjectTrajectory,
    PostprocessingProvenance,
    PreprocessingProvenance,
)
from leanretarget.contracts.object_physics import PartPhysics
from leanretarget.object_kinematics import object_part_world_poses
from leanretarget.postprocess_human_demo import (
    FixedObjectPointProfile,
    HumanFeatureConfig,
    HumanFeaturePostprocessor,
    fixed_object_point_profile_fingerprint,
)
from leanretarget.postprocess_human_demo.processor import (
    _fps,
    _surface_candidates,
)
from tests.fixtures.collision import imported


def _pose(frames: int) -> np.ndarray:
    value = np.zeros((frames, 7), dtype=np.float64)
    value[:, 3] = 1.0
    return value


def _demo() -> tuple[HumanDemo, dict[str, ObjectAsset]]:
    frames = 4
    pose = _pose(frames)
    hand = HandTrajectory(pose, np.zeros((frames, 21, 3), dtype=np.float64))
    faces = np.asarray([[0, 1, 2]], dtype=np.int64)
    surface_vertices = np.asarray([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]] * frames)
    source_fingerprint = "a" * 64
    surface = HandSurface(
        surface_vertices,
        faces,
        surface_schema="verified",
        frame="benchmark_world",
        unit="m",
        topology_fingerprint=hashlib.sha256(faces.tobytes()).hexdigest(),
        source_fingerprint=source_fingerprint,
        provenance={
            "producer": "test",
            "producer_version": "1",
            "vertex_order": "stable",
            "face_winding": "stable",
            "source_model_sha256": source_fingerprint,
        },
    )
    mesh_a = ObjectMesh(
        np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]),
        faces,
    )
    mesh_b = ObjectMesh(
        np.asarray([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]]),
        faces,
    )
    assets = {
        "asset_a": ObjectAsset("asset_a", "root", {"root": mesh_a}),
        "asset_b": ObjectAsset("asset_b", "root", {"root": mesh_b}),
    }
    demo = HumanDemo(
        "3",
        "test",
        "test/sequence",
        np.arange(frames, dtype=np.float64),
        HumanDemoSource("source", "sequence"),
        PreprocessingProvenance("test", "1"),
        {"right": hand},
        {
            "first": ObjectTrajectory("asset_a", pose, (), np.empty((frames, 0))),
            "second": ObjectTrajectory("asset_b", pose, (), np.empty((frames, 0))),
        },
        hand_surfaces={"right": surface},
    )
    # Open surface fixtures need explicit inertias; they have no material volume.
    properties = PartPhysics(
        500.0, 0.1, (0.0, 0.0, 0.0), ((0.001, 0, 0), (0, 0.001, 0), (0, 0, 0.001))
    )
    demo = replace(
        demo,
        objects={
            key: replace(value, physical_properties={"root": properties})
            for key, value in demo.objects.items()
        },
    )
    return replace(
        demo,
        support_geometries=(
            CanonicalSupportGeometry(
                "table",
                "box",
                (1.0, 1.0, 0.02),
                (0.0, 0.0, -0.01, 1.0, 0.0, 0.0, 0.0),
            ),
        ),
    ), assets


def test_fixed_points_need_no_hand_surface_and_no_table() -> None:
    demo, assets = _demo()
    config = HumanFeatureConfig(
        candidate_count_per_part=8,
        tracking_count=1,
    )
    result = HumanFeaturePostprocessor(config).postprocess(
        demo, assets, **imported(demo, assets, "b" * 64)
    )
    # Tracking points come from the object mesh alone.
    bare = replace(demo, hand_surfaces={})
    without_surface = HumanFeaturePostprocessor(config).postprocess(
        bare, assets, **imported(bare, assets, "b" * 64)
    )
    np.testing.assert_array_equal(
        without_surface.fixed_object_point_profiles["first"].tracking_parts["root"].positions,
        result.fixed_object_point_profiles["first"].tracking_parts["root"].positions,
    )
    bare = replace(demo, support_geometries=None)
    without_support = HumanFeaturePostprocessor(config).postprocess(
        bare, assets, **imported(bare, assets, "b" * 64)
    )
    assert without_support.table is None
    assert without_support.demo.support_geometries is None


def test_surface_candidates_and_fps_have_stable_geometry_and_ties() -> None:
    mesh = ObjectMesh(
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.asarray([[0, 1, 2]], dtype=np.int64),
    )
    first, centroid = _surface_candidates(mesh, 12)
    second, _ = _surface_candidates(mesh, 12)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (12, 3)
    assert np.all(first[:, 0] >= 0.0)
    assert np.all(first[:, 1] >= 0.0)
    assert np.all(first[:, 0] + first[:, 1] <= 1.0)
    np.testing.assert_array_equal(first[:, 2], np.zeros(12))
    tied = np.asarray([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    np.testing.assert_array_equal(_fps(tied, 3, np.zeros(3)), tied[[0, 1, 2]])
    np.testing.assert_allclose(centroid, [1.0 / 3.0, 1.0 / 3.0, 0.0])


def test_articulated_part_poses_follow_the_joint() -> None:
    _, assets = _demo()
    mesh = next(iter(assets["asset_a"].parts.values()))
    articulated = ObjectAsset(
        "articulated",
        "root",
        {"root": mesh, "child": mesh},
        joints=(
            ObjectJoint(
                "slide",
                "root",
                "child",
                "prismatic",
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            ),
        ),
    )
    trajectory = ObjectTrajectory("articulated", _pose(1), ("slide",), np.asarray([[0.25]]))
    poses = object_part_world_poses(articulated, trajectory)
    assert tuple(poses) == ("root", "child")
    np.testing.assert_allclose(poses["child"][0, :3], [0.25, 1.0, 0.0])


def test_fixed_points_profile_fingerprint_covers_points_and_provenance() -> None:
    part = ObjectPointProfilePart("root", ("p",), np.zeros((1, 3)))
    profile = FixedObjectPointProfile(
        "object",
        {"root": part},
        source_fingerprints={"root": "a" * 64},
        provenance={"source": "one"},
    )
    variants = (
        replace(profile, provenance={"source": "two"}),
        replace(profile, configuration={"count": 2}),
        replace(profile, source_fingerprints={"root": "b" * 64}),
        replace(
            profile,
            tracking_parts={"root": replace(part, positions=np.ones((1, 3), dtype=np.float64))},
        ),
    )
    fingerprint = fixed_object_point_profile_fingerprint(profile)
    assert all(
        fingerprint != fixed_object_point_profile_fingerprint(changed) for changed in variants
    )
    profile.validate_object_parts({"root"})
    with pytest.raises(ValueError, match="all canonical parts"):
        profile.validate_object_parts({"root", "child"})
    with pytest.raises(ValueError, match="mapping key"):
        from leanretarget.contracts import PostprocessedHumanDemo

        PostprocessedHumanDemo(
            "1",
            "post",
            _demo()[0],
            "source",
            PostprocessingProvenance("test", "1"),
            fixed_object_point_profiles={"wrong": profile},
        )


@pytest.mark.parametrize(("names", "positions", "message"), [
    (("p", "p"), np.zeros((2, 3)), "unique"),
    (("p", "q"), np.zeros((2, 2)), "shape"),
    (("p",), np.full((1, 3), np.nan), "finite"),
])
def test_object_points_reject_bad_names_shapes_and_values(names, positions, message) -> None:
    with pytest.raises(ValueError, match=message):
        ObjectPointProfilePart("root", names, positions)


def test_fixed_points_artifact_round_trip(
    tmp_path: Path,
) -> None:
    demo, assets = _demo()
    source = HumanDemoArtifactWriter(tmp_path / "artifacts").write(demo, assets)
    source_fingerprint = json.loads((source / "manifest.json").read_text())["artifact_fingerprint"]
    result = HumanFeaturePostprocessor(
        HumanFeatureConfig(
            candidate_count_per_part=20,
            tracking_count=3,
        )
    ).postprocess(demo, assets, **imported(demo, assets, source_fingerprint))
    output = PostprocessedHumanDemoArtifactWriter(tmp_path / "artifacts").write(result, source)
    loaded = load_postprocessed_human_demo_artifact(output)
    assert loaded.postprocessed.table == result.table
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["capabilities"]["fixed_object_points"]["path"] == (
        "arrays/fixed_object_points.npz"
    )
    assert tuple(loaded.postprocessed.fixed_object_point_profiles) == (
        "first",
        "second",
    )
    first = loaded.postprocessed.fixed_object_point_profiles["first"]
    second = loaded.postprocessed.fixed_object_point_profiles["second"]
    for object_id, profile in loaded.postprocessed.fixed_object_point_profiles.items():
        expected_fingerprint = fixed_object_point_profile_fingerprint(
            result.fixed_object_point_profiles[object_id]
        )
        assert fixed_object_point_profile_fingerprint(profile) == expected_fingerprint
        assert profile.tracking_parts["root"].positions.shape == (3, 3)
    assert not np.array_equal(
        first.tracking_parts["root"].positions,
        second.tracking_parts["root"].positions,
    )


@pytest.mark.parametrize("saved", ["points", "none"])
def test_artifacts_with_interaction_points_load_without_them(tmp_path: Path, saved: str) -> None:
    from leanretarget.artifacts import postprocessed_human_demo as artifact

    part = ObjectPointProfilePart("root", ("t0",), np.zeros((1, 3)))
    near = ObjectPointProfilePart("root", ("i0",), np.ones((1, 3))) if saved == "points" else None
    profile = FixedObjectPointProfile(
        "object", {"root": part}, configuration={"generate_interaction_points": near is not None},
        source_fingerprints={"root": "a" * 64},
    )
    arrays, records = artifact._fixed_object_point_profile_payload({"object": profile})
    # The record as it was written before the interaction points were removed.
    record = records["object"]
    record["parts"]["root"]["interaction"] = near and {
        "object_part": "root", "point_names": ["i0"], "positions": "near",
    }
    if near is not None:
        arrays["near"] = near.positions
    record["profile_fingerprint"] = fixed_object_point_profile_fingerprint(
        profile, saved_interaction_parts={"root": near},
    )
    path = tmp_path / "points.npz"
    np.savez(path, **arrays)
    files = {"points.npz": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
    descriptors = {name: artifact._array_descriptor(value) for name, value in arrays.items()}

    def load():
        return artifact._load_fixed_object_point_profiles(
            tmp_path, records, "points.npz", descriptors, files,
        )["object"]

    np.testing.assert_array_equal(load().tracking_parts["root"].positions, part.positions)
    record["parts"]["root"]["interaction"] = {
        "object_part": "root", "point_names": ["changed"], "positions": "near" if near else "x",
    }
    with pytest.raises(ValueError, match="fingerprint mismatch|absent array"):
        load()
