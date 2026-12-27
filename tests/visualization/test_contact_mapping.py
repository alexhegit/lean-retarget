"""Mapping transactions, targeted config writes, and exact MANO partition geometry."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from leanretarget.visualization.contact_mapping import ContactMappingDraft, MappingFile
from leanretarget.visualization.robot_asset_contacts import ray_hits_mesh, segment_surfaces

CONFIG = Path(__file__).resolve().parents[2] / "conf/robot/vw_free_sharpa_wave.yaml"


@pytest.fixture
def draft(tmp_path, monkeypatch):
    raw = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    mapping = raw["contact_mapping"]
    links = set()
    for component in mapping["components"].values():
        for group in component["groups"].values():
            links.update(group["robot_links"])
    monkeypatch.setattr(
        "leanretarget.visualization.contact_mapping.collision_link_names", lambda _: links
    )
    robot = SimpleNamespace(
        robot_id=raw["name"],
        configuration={"contact_mapping": mapping},
        components={
            name: SimpleNamespace(hand_side=c["hand_side"])
            for name, c in mapping["components"].items()
        },
    )
    path = tmp_path / "robot.yaml"
    path.write_text(CONFIG.read_text())
    return ContactMappingDraft(robot, path)


def test_link_assignments_are_independent_and_undoable(draft):
    original = deepcopy(draft.mapping)
    draft.set_link("right_hand", "index_distal", "right_thumb_elastomer", assigned=True)
    assert draft.owners("right_hand", "right_thumb_elastomer") == ["thumb_distal", "index_distal"]
    assert not draft.errors()
    draft.undo()
    assert draft.mapping == original
    draft.redo()
    assert draft.owners("right_hand", "right_thumb_elastomer") == ["thumb_distal", "index_distal"]
    draft.set_link("right_hand", "index_distal", "right_thumb_elastomer", assigned=False)
    assert draft.mapping == original
    draft.set_link("left_hand", "palm", "right_thumb_elastomer", assigned=True)
    assert draft.owners("left_hand", "right_thumb_elastomer") == ["palm"]
    assert draft.owners("right_hand", "right_thumb_elastomer") == ["thumb_distal"]
    assert not draft.errors()
    with pytest.raises(ValueError, match="Unknown robot collision link"):
        draft.set_link("left_hand", "palm", "nonexistent", assigned=True)


def test_empty_mapping_including_palm_can_be_saved(draft):
    for segment in ("thumb_metacarpal", "palm"):
        for link in list(draft.groups("right_hand")[segment]["robot_links"]):
            draft.set_link("right_hand", segment, link, assigned=False)
    assert not draft.errors()
    draft.save()
    saved = OmegaConf.load(draft.file.path).contact_mapping.components.right_hand.groups
    assert saved.thumb_metacarpal.robot_links == []
    assert saved.palm.robot_links == []
    draft.set_link("right_hand", "palm", "right_hand_C_MC", assigned=True)
    draft.restore()
    assert not draft.dirty
    assert not draft.errors()


def test_save_preserves_other_config_and_hydra_interpolation(draft):
    before = draft.file.path.read_text()
    draft.set_link("right_hand", "index_distal", "right_thumb_elastomer", assigned=True)
    assert "right_thumb_elastomer" in draft.diff()
    draft.save()
    saved = draft.file.path.read_text()
    assert saved.split("contact_mapping:")[0] == before.split("contact_mapping:")[0]
    assert "robot: ${..name}" in saved
    reread = OmegaConf.to_container(OmegaConf.load(draft.file.path).contact_mapping, resolve=True)
    assert reread == draft.mapping
    assert not draft.dirty
    draft.file.path.write_text(saved + "# changed outside the viewer\n")
    with pytest.raises(ValueError, match="changed on disk"):
        draft.save()
    assert draft.file.path.read_text().endswith("# changed outside the viewer\n")


@pytest.mark.parametrize("side,other", [("right", "left"), ("left", "right")])
def test_single_hand_edit_preserves_other_hand_on_disk(draft, side, other):
    name = f"{side}_hand"
    original = deepcopy(draft.mapping["components"])
    robot = draft.robot
    robot.components = {name: robot.components[name]}
    robot.configuration["contact_mapping"]["components"] = {name: original[name]}
    editor = ContactMappingDraft(robot, draft.file.path)
    editor.set_link(name, "palm", f"{side}_ring_MCP_VL", assigned=False)
    editor.save()
    saved = OmegaConf.to_container(OmegaConf.load(draft.file.path).contact_mapping, resolve=True)
    assert saved["components"][name] == editor.mapping["components"][name]
    assert saved["components"][f"{other}_hand"] == original[f"{other}_hand"]


@pytest.mark.parametrize(
    "original",
    [
        "name: robot\n# unrelated comment\ncomponents: {}\n",
        "name: robot\ncontact_mapping: null\n# unrelated comment\ncomponents: {}\n",
        "name: robot\ncontact_mapping: {} # old mapping\n# unrelated comment\ncomponents: {}\n",
    ],
)
def test_save_can_initialize_mapping_without_losing_neighboring_comments(tmp_path, original):
    path = tmp_path / "robot.yaml"
    path.write_text(original)
    file = MappingFile(path)
    file.save({"robot": "robot", "components": {}})
    text = path.read_text()
    assert "# unrelated comment\ncomponents: {}\n" in text
    result = OmegaConf.load(path)
    assert result.contact_mapping.robot == "robot"
    assert result.components == {}


def test_background_ray_ignores_misses_and_hits_both_mesh_sides():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    faces = np.array([[0, 1, 2]])
    for z in (-1., 1.):
        assert ray_hits_mesh(np.array([.2, .2, z]), [0., 0., -z], vertices, faces)
        assert not ray_hits_mesh(np.array([2., 2., z]), [0., 0., -z], vertices, faces)
        assert not ray_hits_mesh(np.array([.2, .2, z]), [0., 0., z], vertices, faces)


@pytest.mark.parametrize("ids", ([0, 0, 0], [0, 1, 1], [0, 1, 2]))
def test_partition_triangles_match_contact_votes_and_preserve_area(ids):
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    pieces = segment_surfaces(vertices, np.array([[0, 1, 2]]), np.array(ids))
    area = 0.0
    for segment, (points, faces) in pieces.items():
        triangles = points[faces]
        area += (
            np.linalg.norm(
                np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
                axis=1,
            ).sum()
            / 2
        )
        centroids = triangles.mean(axis=1)
        bary = np.c_[1 - centroids[:, 0] - centroids[:, 1], centroids[:, 0], centroids[:, 1]]
        votes = (bary[:, :, None] * (np.array(ids)[None, :, None] == np.arange(16))).sum(axis=1)
        assert np.all(votes.argmax(axis=1) == segment)
    assert area == pytest.approx(0.5)
