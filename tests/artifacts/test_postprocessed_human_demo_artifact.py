"""Tests for immutable additive postprocessed HumanDemo artifacts."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from leanretarget.artifacts import (
    HumanDemoArtifactWriter,
    PostprocessedHumanDemoArtifactWriter,
    load_human_demo_artifact,
    load_postprocessed_human_demo_artifact,
)
from leanretarget.contracts import (
    HAND_ORIENTATION_SCHEMA,
    POSTPROCESSED_HUMAN_DEMO_SCHEMA_VERSION,
    HandTrajectory,
    HumanDemo,
    HumanDemoSource,
    ObjectAsset,
    ObjectMesh,
    ObjectTrajectory,
    PostprocessedHumanDemo,
    PostprocessingProvenance,
    PreprocessingProvenance,
)


def _pose(frame_count: int) -> np.ndarray:
    """Create an identity pose track."""
    pose = np.zeros((frame_count, 7), dtype=np.float64)
    pose[:, 3] = 1.0
    return pose


def _mesh() -> ObjectMesh:
    """Create one tetrahedral mesh."""
    return ObjectMesh(
        vertices=np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]]),
        faces=np.asarray([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]),
    )


def _canonical() -> tuple[HumanDemo, dict[str, ObjectAsset]]:
    """Create one canonical source product."""
    frame_count = 3
    demo = HumanDemo(
        schema_version="3",
        dataset_id="arctic_test",
        demo_id="arctic_test/s01/box_use_01",
        timestamps=np.asarray([0.0, 0.1, 0.2]),
        source=HumanDemoSource(dataset="arctic", sequence_id="box_use_01", subject_id="s01"),
        provenance=PreprocessingProvenance(preprocessor="arctic_test", preprocessor_version="1"),
        hands={
            "right": HandTrajectory(
                wrist_pose=_pose(frame_count),
                keypoints=np.zeros((frame_count, 21, 3)),
            )
        },
        objects={
            "box": ObjectTrajectory(
                asset_id="box",
                root_pose=_pose(frame_count),
                joint_names=(),
                q=np.empty((frame_count, 0)),
            )
        },
        hand_object_assignments={"right": "box"},
    )
    return demo, {"box": ObjectAsset(asset_id="box", root_part="bottom", parts={"bottom": _mesh()})}


def _source_fingerprint(source_dir: Path) -> str:
    """Read the immutable source fingerprint."""
    manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    return str(manifest["artifact_fingerprint"])


def _postprocessed(
    demo: HumanDemo, source_fingerprint: str, threshold: float = 0.05
) -> PostprocessedHumanDemo:
    """Create one overlay; ``threshold`` is a configuration value that tells variants apart."""
    return PostprocessedHumanDemo(
        schema_version=POSTPROCESSED_HUMAN_DEMO_SCHEMA_VERSION,
        postprocessed_demo_id=f"{demo.demo_id}::test::{threshold}",
        demo=demo,
        source_artifact_fingerprint=source_fingerprint,
        provenance=PostprocessingProvenance(
            postprocessor="test",
            postprocessor_version="1",
            configuration={"active_distance_threshold_m": threshold},
            operations=("contact", "collision"),
        ),
    )


def _write_overlay(root: Path) -> tuple[Path, Path]:
    """Write one canonical demo and its overlay; return both artifact directories."""
    demo, assets = _canonical()
    source_dir = HumanDemoArtifactWriter(root).write(demo, assets)
    overlay = _postprocessed(
        load_human_demo_artifact(source_dir).demo, _source_fingerprint(source_dir)
    )
    return source_dir, PostprocessedHumanDemoArtifactWriter(root).write(overlay, source_dir)


def _change_manifest(artifact: Path, **changes: object) -> None:
    """Change manifest fields and keep the artifact fingerprint consistent."""
    path = artifact / "manifest.json"
    manifest = {**json.loads(path.read_text(encoding="utf-8")), **changes}
    manifest.pop("artifact_fingerprint")
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["artifact_fingerprint"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_overlay_layout_round_trips_without_copying_canonical_arrays(tmp_path: Path) -> None:
    """The overlay stores its additions and references the canonical source."""
    root = tmp_path / "data"
    source_dir, output = _write_overlay(root)
    source = load_human_demo_artifact(source_dir)
    loaded = load_postprocessed_human_demo_artifact(output)

    assert (
        output.parent == (root / "postprocessed_human_demos/arctic_test/s01-box_use_01").resolve()
    )
    assert output.name.split("-", 1)[1].startswith("test--")
    assert loaded.source_path == source_dir
    assert loaded.postprocessed.demo.demo_id == source.demo.demo_id
    np.testing.assert_array_equal(loaded.postprocessed.demo.timestamps, source.demo.timestamps)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"]["path"] == source_dir.relative_to(root).as_posix()
    assert manifest["parents"] == [
        {
            "artifact_type": "leanretarget.human_demo",
            "schema_version": manifest["source"]["artifact_schema_version"],
            "fingerprint": manifest["source"]["artifact_fingerprint"],
            "path": source_dir.relative_to(root).as_posix(),
        }
    ]


def test_version_16_loads_unless_it_uses_a_removed_capability(tmp_path: Path) -> None:
    """Version 16 always listed the removed capabilities, and nothing filled them."""
    _, output = _write_overlay(tmp_path / "data")
    empty = {
        "interactions": [], "dense_contacts": [], "paired_contacts": [],
        "object_point_profiles": {}, "collision_profiles": {},
        "articulated_collision_profiles": {}, "canonical_scene": None,
        "initial_state_validation": None, "articulated_initial_state_validation": None,
    }
    _change_manifest(output, artifact_schema_version="16", **empty)
    assert load_postprocessed_human_demo_artifact(output).postprocessed.demo.hands

    for name in empty:
        _change_manifest(output, **{**empty, name: {"some": "record"}})
        with pytest.raises(ValueError, match=f"removed capabilities: {name}$"):
            load_postprocessed_human_demo_artifact(output)


def test_overlay_variants_coexist_and_remain_bound_to_immutable_sources(
    tmp_path: Path,
) -> None:
    """Verify one method/sequence path is explicit-overwrite and source-bound."""
    root = tmp_path / "data"
    demo, assets = _canonical()
    source_dir = HumanDemoArtifactWriter(root).write(demo, assets)
    loaded_source = load_human_demo_artifact(source_dir)
    fingerprint = _source_fingerprint(source_dir)
    writer = PostprocessedHumanDemoArtifactWriter(root)
    first_overlay = _postprocessed(loaded_source.demo, fingerprint, 0.05)
    first = writer.write(first_overlay, source_dir)
    repeated = writer.write(first_overlay, source_dir)

    assert repeated == first
    second_overlay = _postprocessed(loaded_source.demo, fingerprint, 0.06)
    second = writer.write(second_overlay, source_dir)
    assert second != first
    loaded_replacement = load_postprocessed_human_demo_artifact(second)
    assert (
        loaded_replacement.postprocessed.provenance.configuration["active_distance_threshold_m"]
        == 0.06
    )
    changed_demo = replace(
        loaded_source.demo,
        provenance=replace(
            loaded_source.demo.provenance,
            configuration={"changed": True},
        ),
    )
    changed_source = HumanDemoArtifactWriter(root).write(changed_demo, assets)
    assert changed_source != source_dir
    assert load_postprocessed_human_demo_artifact(first).source_path == source_dir


def test_overlay_keeps_the_demo_of_its_source(tmp_path: Path) -> None:
    """Hand orientations survive, and an overlay cannot replace canonical variables."""
    root = tmp_path / "data"
    demo, assets = _canonical()
    orientations = np.zeros((3, 21, 4))
    orientations[..., 0] = 1.0

    def with_orientations(demo: HumanDemo, values: np.ndarray) -> HumanDemo:
        return replace(demo, hands={"right": replace(
            demo.hands["right"], orientations=values, orientation_schema=HAND_ORIENTATION_SCHEMA,
        )})

    source_dir = HumanDemoArtifactWriter(root).write(with_orientations(demo, orientations), assets)
    source = load_human_demo_artifact(source_dir).demo
    fingerprint = _source_fingerprint(source_dir)
    writer = PostprocessedHumanDemoArtifactWriter(root)
    loaded = load_postprocessed_human_demo_artifact(
        writer.write(_postprocessed(source, fingerprint), source_dir)
    )
    np.testing.assert_array_equal(
        loaded.postprocessed.demo.hands["right"].orientations, orientations
    )
    for altered in (
        with_orientations(source, np.roll(orientations, 1, axis=-1)),
        replace(source, timestamps=np.asarray([0.0, 0.11, 0.2])),
    ):
        with pytest.raises(ValueError, match="content differs"):
            writer.write(_postprocessed(altered, fingerprint), source_dir)


def test_loader_rejects_obsolete_versions_with_regeneration_guidance(tmp_path: Path) -> None:
    _, output = _write_overlay(tmp_path / "data")
    _change_manifest(output, artifact_schema_version="1")
    with pytest.raises(ValueError, match="regenerate it"):
        load_postprocessed_human_demo_artifact(output)
