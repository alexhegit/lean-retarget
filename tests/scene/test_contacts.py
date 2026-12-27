"""Focused checks for the contact geometry, clock and persisted method payload."""

from types import SimpleNamespace

import numpy as np
import pytest

from leanretarget.artifacts.contact_reference import contact_payload, load_contacts
from leanretarget.contracts.contact_reference import (
    CONTACT_LINK_NAMES,
    SEGMENT_NAMES,
    ContactReference,
    ObjectContacts,
    SurfacePartition,
)
from leanretarget.scene.contacts.reference import (
    group_contacts,
    nearest_source_indices,
)
from leanretarget.scene.triangle_surface import TriangleSurface


def _human(names=SEGMENT_NAMES):
    events = np.zeros((3, 1, 1, len(names)), dtype=bool)
    events[0, 0, 0, :2] = True
    events[1, 0, 0, 1] = True
    points = np.zeros((*events.shape, 3))
    points[0, 0, 0, 0] = [0.01, 0, 0]
    points[0, 0, 0, 1] = [0.03, 0, 0]
    points[1, 0, 0, 1] = [0.05, 0, 0]
    valid = np.ones(events.shape, bool)
    valid[-1] = False
    partition = SurfacePartition(
        "a" * 64,
        "b" * 64,
        np.arange(778) % 16,
        np.arange(16),
        np.tile([1 / 3] * 3, (16, 1)),
        np.arange(16),
    )
    return ContactReference(
        "human_segments",
        np.array([1.5, 1.5 + 1 / 30, 1.5 + 2 / 30]),
        np.arange(45, 48),
        ("right",),
        names,
        {"box": ObjectContacts("c" * 64, ("bottom",), events, points, valid)},
        {"contact_threshold_m": 0.005},
        {"right": partition},
    )


def test_exact_triangle_query_without_rtree():
    surface = TriangleSurface(np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]]), [[0, 1, 2]])
    points, distance = surface.closest([[0.2, 0.2, 0.004], [0.2, 0.2, 0.1], [1.1, 0, 0]])
    np.testing.assert_allclose(points, [[0.2, 0.2, 0], [0.2, 0.2, 0], [1.0, 0, 0]])
    np.testing.assert_allclose(distance, [0.004, 0.1, 0.1])
    _, limited = surface.closest([[0.2, 0.2, 0.004], [3, 3, 3]], 0.005)
    assert limited[0] < 0.005 and np.isinf(limited[1])


def test_triangle_radius_groups_preserve_nearest_points_and_face_ties():
    from trimesh.triangles import closest_point

    # Different radii, with two equidistant planes whose closest points differ.
    triangles = np.array([
        [[-1., -1., -.004], [1., -1., -.004], [0., 1., -.004]],
        [[-10., -10., .004], [10., -10., .004], [0., 10., .004]],
        [[20., 0., 0.], [20.001, 0., 0.], [20., .001, 0.]],
    ])
    surface = TriangleSurface(triangles.reshape(-1, 3), np.arange(9).reshape(3, 3))
    queries = np.array([[0., 0., 0.], [20.0002, .0002, .001], [3., 2., 1.]])
    projected = closest_point(
        np.tile(triangles, (len(queries), 1, 1)), np.repeat(queries, 3, axis=0)
    ).reshape(len(queries), 3, 3)
    distances = np.linalg.norm(projected - queries[:, None], axis=2)
    winners = distances.argmin(axis=1)
    expected = projected[np.arange(len(queries)), winners]
    nearest, distance = surface.closest(queries)
    np.testing.assert_array_equal(nearest, expected)
    np.testing.assert_array_equal(distance, distances[np.arange(len(queries)), winners])
    # Cross the chunk boundary with exact-threshold and distant queries.
    tiled = np.tile([[0., 0., 0.], [20., 0., .005], [40., 40., 40.]], (400, 1))
    nearest, distance = surface.closest(tiled, .005)
    np.testing.assert_array_equal(nearest[::3], np.tile([0., 0., -.004], (400, 1)))
    assert np.all(distance[1::3] == .005)
    assert np.isinf(distance[2::3]).all()


def test_group_clock_union_and_mask_survive_npz_roundtrip(tmp_path):
    human = _human()
    groups = {
        name: {"human_segments": [name], "robot_links": [f"right_link{i}"]}
        for i, name in enumerate(SEGMENT_NAMES)
    }
    groups[SEGMENT_NAMES[0]]["human_segments"].append(SEGMENT_NAMES[1])
    groups[SEGMENT_NAMES[0]]["robot_links"].extend(groups.pop(SEGMENT_NAMES[1])["robot_links"])
    mapping = {
        "robot": "test",
        "components": {
            "right_hand": {
                "hand_side": "right",
                "groups": groups,
                "excluded_collision_links": {"right_palm": "palm"},
            }
        },
    }
    robot = SimpleNamespace(
        robot_id="test",
        asset_fingerprint="d" * 64,
        components={"right_hand": SimpleNamespace(hand_side="right")},
    )
    target = np.array([1.5, 1.5 + 1 / 60, 1.5 + 1 / 30, 1.5 + 2 / 30])
    np.testing.assert_array_equal(nearest_source_indices(human.timestamps, target), [0, 0, 1, 2])
    grouped = group_contacts(
        human, target, mapping, robot, {f"right_link{i}" for i in range(15)} | {"right_palm"}
    )
    np.testing.assert_allclose(
        grouped.objects["box"].point_local[:, 0, 0, 0, 0], [0.02, 0.02, 0.05, 0]
    )
    assert not grouped.objects["box"].valid[-1].any()
    for expected in (human, grouped):
        record, arrays = contact_payload(expected)
        path = tmp_path / f"{expected.kind}.npz"
        np.savez_compressed(path, **arrays)
        with np.load(path, allow_pickle=False) as payload:
            restored = load_contacts(record, payload)
        assert restored.names == expected.names
        assert restored.mapping_snapshot == expected.mapping_snapshot
        np.testing.assert_array_equal(restored.source_frame_indices, expected.source_frame_indices)
        np.testing.assert_array_equal(restored.objects["box"].valid, expected.objects["box"].valid)
        np.testing.assert_array_equal(
            restored.objects["box"].point_local, expected.objects["box"].point_local
        )
    assert load_contacts(None, {}) is None
    with pytest.raises(ValueError, match="unsupported"):
        load_contacts({**record, "version": 99}, arrays)
    with pytest.raises(ValueError, match="outside"):
        nearest_source_indices(human.timestamps, np.array([0.0]))


def test_shared_links_empty_targets_and_palm():
    human = _human(CONTACT_LINK_NAMES)
    human.objects["box"].is_contact[0, 0, 0, -1] = True
    groups = {
        name: {"human_segments": [name], "robot_links": []} for name in CONTACT_LINK_NAMES
    }
    for name in (CONTACT_LINK_NAMES[0], "palm"):
        groups[name]["robot_links"] = ["right_palm"]
    mapping = {"robot": "test", "components": {
        "right_hand": {"hand_side": "right", "groups": groups},
    }}
    robot = SimpleNamespace(
        robot_id="test", asset_fingerprint="d" * 64,
        components={"right_hand": SimpleNamespace(hand_side="right")},
    )
    grouped = group_contacts(human, human.timestamps, mapping, robot, {"right_palm"})
    contact = grouped.objects["box"]
    assert contact.is_contact[0, 0, 0, 0] and contact.is_contact[0, 0, 0, -1]
    assert not contact.is_contact[..., 1:-1].any()
    assert not contact.valid[..., 1:-1].any()
    with pytest.raises(ValueError, match="regenerate human contact features"):
        group_contacts(_human(), human.timestamps, mapping, robot, {"right_palm"})


def test_palm_samples_contribute_to_extracted_contacts():
    from leanretarget.postprocess_human_demo.contacts import HumanContactConfig, _extract_hand_chunk

    triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    faces = np.array([[0, 1, 2]])
    surface = SimpleNamespace(vertices=(triangle + [0., 0., .001])[None], faces=faces)
    partition = SimpleNamespace(
        face_indices=np.array([0]), barycentric=np.array([[1/3, 1/3, 1/3]]),
        sample_segment_ids=np.array([15]),
    )
    events, points, valid = _extract_hand_chunk(
        surface, partition, {"box": SimpleNamespace(vertices=triangle, faces=faces)},
        {"box": np.array([[0., 0., 0., 1., 0., 0., 0.]])},
        np.array([True]), [0], HumanContactConfig(mano_assets_root="unused"), "test",
    )
    assert events.shape == (1, 1, 16)
    assert events[0, 0, -1] and valid[0, 0, -1]
    assert not valid[..., :-1].any()
    np.testing.assert_allclose(points[0, 0, -1], [1/3, 1/3, 0.])


def test_shared_robot_link_authors_one_sensor_and_feeds_multiple_human_links():
    import xml.etree.ElementTree as ET

    import mujoco
    import torch
    from tests.reference.contact_events import read_contact_events

    from leanretarget.physics_retarget.tracking.terms.contacts import append_contact_sensors

    root = ET.fromstring('''<mujoco><worldbody>
      <body name="robot" pos="0 0 .05"><freejoint/><geom size=".1"/></body>
      <body name="object"><geom type="plane" size="1 1 .1"/></body>
    </worldbody></mujoco>''')
    groups = {"finger": {"robot_links": ["robot"]}, "palm": {"robot_links": ["robot"]},
              "unused": {"robot_links": []}}
    bindings = append_contact_sensors(
        root, mapping={"components": {"right_hand": {"hand_side": "right", "groups": groups}}},
        part_bodies={"box": "object"}, part_names=("box",),
        hand_sides=("right",), group_names=tuple(groups),
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.nsensor == 1 and len(bindings) == 2
    packet = torch.from_numpy(data.sensordata[None])
    values = {binding.name: packet for binding in bindings}
    actual = read_contact_events(values, bindings, (1, 1, 1, 3))
    np.testing.assert_array_equal(actual["contact"], [[[[True, True, False]]]])
