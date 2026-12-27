"""Shared outputs, independent capabilities and contact clocks."""

import hashlib
import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import trimesh
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from leanretarget.artifacts import (
    HumanDemoArtifactWriter,
    PostprocessedHumanDemoArtifactWriter,
    load_postprocessed_human_demo_artifact,
)
from leanretarget.commands.kinematic import _resolve_input_window, _slice_postprocessed_demo
from leanretarget.contracts import (
    HUMAN_DEMO_SCHEMA_VERSION,
    ObjectAsset,
    ObjectJoint,
    ObjectMesh,
    PartPhysics,
)
from leanretarget.contracts.postprocessed_demo import select_demo_hands
from leanretarget.postprocess_human_demo.contacts import HumanContactConfig
from leanretarget.postprocess_human_demo.processor import (
    HumanFeatureConfig,
    HumanFeaturePostprocessor,
)
from tests.fixtures.collision import imported
from tests.postprocess_human_demo.test_object_points import _demo


def _multipart_demo():
    demo, assets = _demo()
    parts = {}
    for index, name in enumerate(("rigid_a", "rigid_b", "rigid_c"), start=1):
        solid = trimesh.creation.box(extents=(0.02 * index, 0.02, 0.01))
        solid.apply_translation((0.1, 0.1, 0.01))
        parts[name] = ObjectMesh(solid.vertices, solid.faces)
    asset = ObjectAsset(
        "asset_a",
        "rigid_a",
        parts,
        joints=tuple(
            ObjectJoint(
                f"joint_{part}",
                "rigid_a",
                part,
                "revolute",
                (0, 0, 1),
                (0, 0, 0, 1, 0, 0, 0),
                limits=(-1, 1),
                damping=0.1,
                friction=0.0,
            )
            for part in ("rigid_b", "rigid_c")
        ),
    )
    trajectory = replace(
        demo.objects["first"],
        joint_names=asset.joint_names,
        q=np.zeros((len(demo.timestamps), len(asset.joints))),
        physical_properties={
            name: PartPhysics(mass_kg=0.3, com_m=(0.2, 0.3, 0.4), inertia_kg_m2=np.eye(3) * 0.01)
            for name in parts
        },
    )
    return replace(demo, objects={**demo.objects, "first": trajectory}), {
        **assets,
        "asset_a": asset,
    }


def test_human_features_samples_every_rigid_part_with_uniform_counts():
    demo, assets = _multipart_demo()
    # Hands and their object annotations do not affect the points.
    demo = replace(
        demo,
        schema_version=HUMAN_DEMO_SCHEMA_VERSION,
        hands={"left": demo.hands["right"], **demo.hands},
        hand_surfaces={
            "left": replace(
                demo.hand_surfaces["right"], vertices=demo.hand_surfaces["right"].vertices + 10
            ),
            **demo.hand_surfaces,
        },
        hand_object_assignments={"left": "first", "right": "second"},
    )
    assert set(select_demo_hands(demo, ("right",)).objects) == set(demo.objects)
    config = HumanFeatureConfig()
    method = HumanFeaturePostprocessor(config)
    output = method.postprocess(demo, assets, **imported(demo, assets, "b" * 64))
    for object_id, trajectory in demo.objects.items():
        profile = output.fixed_object_point_profiles[object_id]
        parts = assets[trajectory.asset_id].parts
        assert set(profile.tracking_parts) == set(parts)
        for part in parts:
            assert profile.tracking_parts[part].positions.shape == (config.tracking_count, 3)
    far = replace(
        demo,
        hand_surfaces={
            side: replace(surface, vertices=surface.vertices + 10)
            for side, surface in demo.hand_surfaces.items()
        },
    )
    distant = method.postprocess(far, assets, **imported(far, assets, "b" * 64))
    for object_id, profile in distant.fixed_object_point_profiles.items():
        for name, tracking in profile.tracking_parts.items():
            np.testing.assert_array_equal(
                tracking.positions,
                output.fixed_object_point_profiles[object_id].tracking_parts[name].positions,
            )


def _segment_demo(tmp_path):
    """Synthetic MANO-shaped topology; no licensed model is needed by this test."""
    demo, assets = _demo()
    triangles = np.arange(48).reshape(16, 3)
    faces = np.resize(triangles, (1538, 3))
    weights = np.eye(16)[(np.arange(778) // 3) % 16]
    payload = pickle.dumps({"f": faces, "weights": weights})
    for side in ("LEFT", "RIGHT"):
        (tmp_path / f"MANO_{side}.pkl").write_bytes(payload)
    fingerprint = hashlib.sha256(payload).hexdigest()
    vertices = np.resize([[0.01, 0.01, 0.002], [0.02, 0.01, 0.002], [0.01, 0.02, 0.002]], (778, 3))
    surface = replace(
        demo.hand_surfaces["right"],
        vertices=np.broadcast_to(vertices, (4, 778, 3)).copy(),
        faces=faces,
        source_fingerprint=fingerprint,
        topology_fingerprint=hashlib.sha256(faces.tobytes()).hexdigest(),
        provenance={
            "producer": "test",
            "producer_version": "1",
            "vertex_order": "licensed_mano_778_native",
            "face_winding": "stable",
            "source_model_sha256": fingerprint,
        },
    )
    return replace(demo, hand_surfaces={"right": surface}), assets


def test_human_features_preserves_points_contacts_physics_and_round_trip(tmp_path):
    demo, assets = _segment_demo(tmp_path)
    demo = replace(
        demo,
        hand_surfaces={
            "right": replace(
                demo.hand_surfaces["right"], validity=np.array([True, True, True, False])
            ),
        },
    )
    root = tmp_path / "artifacts"
    source = HumanDemoArtifactWriter(root).write(demo, assets)
    fingerprint = json.loads((source / "manifest.json").read_text())["artifact_fingerprint"]
    config = HumanFeatureConfig(
        candidate_count_per_part=8,
        tracking_count=3,
    )
    contact_config = HumanContactConfig(str(tmp_path), sample_spacing_m=0.02)
    method = HumanFeaturePostprocessor(config, contact_config)
    actual = method.postprocess(demo, assets, **imported(demo, assets, fingerprint))
    assert actual.provenance.postprocessor == "human_features"
    assert actual.fixed_object_point_profiles["first"].tracking_parts["root"].positions.shape == (
        3,
        3,
    )
    assert actual.contact_reference is not None
    assert actual.object_collision_resources
    path = PostprocessedHumanDemoArtifactWriter(root).write(actual, source)
    loaded = load_postprocessed_human_demo_artifact(path).postprocessed
    with pytest.raises(ValueError, match="requires human contact data"):
        PostprocessedHumanDemoArtifactWriter(root).write(
            replace(actual, contact_reference=None),
            source,
        )
    np.testing.assert_array_equal(
        loaded.contact_reference.objects["first"].point_local,
        actual.contact_reference.objects["first"].point_local,
    )
    # Repeated IK slicing preserves the canonical source indices and fixed points.
    for start, end in ((1, 4), (1, 3)):
        window = _resolve_input_window(OmegaConf.create({"start": start, "end": end}), loaded)
        loaded = _slice_postprocessed_demo(loaded, window)
    assert loaded.source_frame_window == (2, 4)
    np.testing.assert_array_equal(loaded.contact_reference.source_frame_indices, [2, 3])
    np.testing.assert_array_equal(loaded.contact_reference.timestamps, demo.timestamps[2:4])
    loaded.contact_reference.validate_source(loaded.demo, assets)
    np.testing.assert_array_equal(
        loaded.contact_reference.objects["first"].is_contact,
        actual.contact_reference.objects["first"].is_contact[2:4],
    )
    np.testing.assert_array_equal(
        loaded.fixed_object_point_profiles["first"].tracking_parts["root"].positions,
        actual.fixed_object_point_profiles["first"].tracking_parts["root"].positions,
    )
    changed = HumanFeaturePostprocessor(config, replace(contact_config, contact_threshold_m=0.001))
    other = changed.postprocess(demo, assets, **imported(demo, assets, fingerprint))
    assert other.postprocessed_demo_id != actual.postprocessed_demo_id
    assert not other.contact_reference.objects["first"].is_contact.any()


def test_distant_hand_has_valid_contact_labels_without_contact(tmp_path):
    demo, assets = _segment_demo(tmp_path)
    # A distant hand has valid no-contact labels.
    demo = replace(
        demo,
        hand_surfaces={
            "right": replace(
                demo.hand_surfaces["right"], vertices=demo.hand_surfaces["right"].vertices + 10
            ),
        },
    )
    contacts = HumanContactConfig(str(tmp_path), sample_spacing_m=0.02)
    method = HumanFeaturePostprocessor(HumanFeatureConfig(tracking_count=3), contacts)
    output = method.postprocess(demo, assets, **imported(demo, assets, "b" * 64))
    assert output.object_physics and output.object_collision_resources
    assert tuple(output.contact_reference.objects) == ("first", "second")
    for contact in output.contact_reference.objects.values():
        assert contact.valid.all() and not contact.is_contact.any()


def test_disabled_contacts_need_no_mano(monkeypatch):
    monkeypatch.delenv("LEANRETARGET_MANO_ASSETS_ROOT", raising=False)
    conf = Path(__file__).resolve().parents[2] / "conf"
    with initialize_config_dir(config_dir=str(conf), version_base="1.3"):
        config = compose(
            config_name="base",
            overrides=[
                "+stage=postprocess",
                "postprocess.contacts.enabled=false",
            ],
        )
    options = OmegaConf.to_container(config.postprocess, resolve=True)
    method = HumanFeaturePostprocessor.from_options(options)
    demo, assets = _demo()
    bare = replace(demo, hand_surfaces={})
    output = method.postprocess(bare, assets, **imported(bare, assets, "b" * 64))
    assert output.object_physics and output.contact_reference is None
    options["contacts"]["enabled"] = True
    with pytest.raises(ValueError, match="mano_assets_root"):
        HumanFeaturePostprocessor.from_options(options)


def test_contact_workers_preserve_threshold_masks_points_and_identity(tmp_path):
    demo, assets = _segment_demo(tmp_path)
    vertices = demo.hand_surfaces["right"].vertices.copy()
    vertices[:, :, 2] = np.array([0.002, 0.005, 0.006, 0.002])[:, None]
    demo = replace(
        demo,
        hand_surfaces={
            "right": replace(
                demo.hand_surfaces["right"],
                vertices=vertices,
                validity=np.array([True, True, True, False]),
            )
        },
    )
    config = HumanFeatureConfig(tracking_count=3)
    # The expected per-frame contact masks below are defined against this threshold.
    contact_config = HumanContactConfig(
        str(tmp_path), sample_spacing_m=0.02, contact_threshold_m=0.005
    )
    serial = HumanFeaturePostprocessor(config, contact_config).postprocess(
        demo, assets, **imported(demo, assets, "b" * 64)
    )
    parallel = HumanFeaturePostprocessor(config, replace(contact_config, workers=2)).postprocess(
        demo, assets, **imported(demo, assets, "b" * 64)
    )
    assert serial.postprocessed_demo_id == parallel.postprocessed_demo_id
    assert serial.provenance == parallel.provenance
    expected = serial.contact_reference.objects["first"]
    assert expected.is_contact[0].all() and not expected.is_contact[1:].any()
    assert expected.valid[:3].all() and not expected.valid[3].any()
    for field in ("is_contact", "point_local", "valid"):
        np.testing.assert_array_equal(
            getattr(parallel.contact_reference.objects["first"], field),
            getattr(expected, field),
        )


@pytest.mark.parametrize("workers", [0, 1.5])
def test_contact_workers_must_be_positive_integers(workers):
    with pytest.raises(ValueError, match="workers"):
        HumanContactConfig("unused", workers=workers)
