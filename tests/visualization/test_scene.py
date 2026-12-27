"""Scenes of demonstrations and of recorded MuJoCo states."""

from dataclasses import replace

import numpy as np

from leanretarget.contracts import (
    HAND_KEYPOINT_NAMES,
    HandSurface,
    HandTrajectory,
    HumanDemo,
    HumanDemoSource,
    ObjectAsset,
    ObjectJoint,
    ObjectMesh,
    ObjectPointProfilePart,
    ObjectTrajectory,
    PostprocessedHumanDemo,
    PostprocessingProvenance,
    PreprocessingProvenance,
)
from leanretarget.postprocess_human_demo import FixedObjectPointProfile
from leanretarget.visualization.demo import (
    COLLISION,
    OBJECTS,
    SKELETON_EDGES,
    demo_scene,
    invalid_ranges,
    postprocessed_scene,
)
from leanretarget.visualization.rollout import rollout_scene
from tests.fixtures.collision import collision_resource


def _pose(frame_count: int) -> np.ndarray:
    pose = np.zeros((frame_count, 7), dtype=np.float64)
    pose[:, 3] = 1.0
    return pose


def _fixture() -> tuple[HumanDemo, dict[str, ObjectAsset]]:
    frame_count = 3
    pose = _pose(frame_count)
    keypoints = np.zeros((frame_count, 21, 3))
    vertices = np.zeros((frame_count, 4, 3))
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    mesh = ObjectMesh(vertices=vertices[0], faces=faces)
    asset = ObjectAsset(
        asset_id="box",
        root_part="bottom",
        parts={"bottom": mesh, "top": mesh},
        joints=(
            ObjectJoint(
                name="lid",
                parent="bottom",
                child="top",
                joint_type="revolute",
                axis=(0.0, 0.0, -1.0),
                origin_pose=(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            ),
        ),
    )
    demo = HumanDemo(
        schema_version="3",
        dataset_id="test",
        demo_id="test/demo",
        timestamps=np.asarray([0.0, 0.1, 0.35]),
        source=HumanDemoSource(dataset="test", sequence_id="demo"),
        provenance=PreprocessingProvenance(preprocessor="test", preprocessor_version="1"),
        hands={"right": HandTrajectory(wrist_pose=pose, keypoints=keypoints)},
        objects={
            "left_box": ObjectTrajectory(
                asset_id="box",
                root_pose=pose,
                joint_names=("lid",),
                q=np.asarray([[0.0], [0.1], [0.2]]),
            ),
            "right_box": ObjectTrajectory(
                asset_id="box",
                root_pose=pose.copy(),
                joint_names=("lid",),
                q=np.zeros((frame_count, 1)),
            ),
        },
        hand_surfaces={"right": HandSurface(vertices=vertices, faces=faces)},
    )
    return demo, {"box": asset}


def _tracks(scene):
    return {track.name: track for track in scene.tracks}


def test_object_parts_follow_their_joints() -> None:
    demo, assets = _fixture()
    tracks = _tracks(demo_scene(demo, assets, {}))
    assert {name for name, track in tracks.items() if track.layers == (OBJECTS,)} == {
        f"/objects/{side}_box/{part}" for side in ("left", "right") for part in ("bottom", "top")
    }
    top, angle = tracks["/objects/left_box/top"], np.array([0.0, 0.1, 0.2])
    np.testing.assert_allclose(top.poses[:, 3], np.cos(angle / 2))
    np.testing.assert_allclose(top.poses[:, 6], -np.sin(angle / 2))


def test_the_page_names_the_frames_that_are_not_valid() -> None:
    demo, assets = _fixture()
    valid = np.array([True, False, True])
    demo = replace(demo, hands={"right": replace(demo.hands["right"], validity=valid)})
    scene = demo_scene(demo, assets, {})
    assert "Invalid frames of right hand: 1" in scene.description
    assert "left_box" not in scene.description
    assert _tracks(scene)["/skeletons/right"].valid is valid
    assert invalid_ranges(np.array([True, False, False, True, False])) == "1-2, 4"


def test_skeletons_join_every_finger_to_the_wrist() -> None:
    names = [(HAND_KEYPOINT_NAMES[a], HAND_KEYPOINT_NAMES[b]) for a, b in SKELETON_EDGES]
    assert len(names) == 20
    assert names[:4] == [
        ("wrist", "thumb_cmc"), ("thumb_cmc", "thumb_mcp"), ("thumb_mcp", "thumb_ip"),
        ("thumb_ip", "thumb_tip"),
    ]
    assert ("wrist", "pinky_mcp") in names and ("thumb_tip", "index_mcp") not in names


def test_tracking_points_and_collision_shapes_follow_their_parts() -> None:
    demo, assets = _fixture()
    profile = FixedObjectPointProfile(
        object_instance_id="left_box",
        tracking_parts={
            part: ObjectPointProfilePart(
                object_part=part, point_names=(f"{part}_0", f"{part}_1"),
                positions=np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]]),
            )
            for part in assets["box"].parts
        },
        provenance={"source": "test"},
        source_fingerprints=dict.fromkeys(assets["box"].parts, "a" * 64),
    )
    postprocessed = PostprocessedHumanDemo(
        schema_version="1", postprocessed_demo_id="test/demo::postprocessed", demo=demo,
        source_artifact_fingerprint="fingerprint",
        provenance=PostprocessingProvenance(postprocessor="test", postprocessor_version="1"),
        fixed_object_point_profiles={"left_box": profile},
    )
    resource = collision_resource(assets["box"])
    tracks = _tracks(postprocessed_scene(postprocessed, assets, {"left_box": resource}))
    top = tracks["/tracking_points/left_box/top"].positions
    np.testing.assert_allclose(top[2, 1], [0.01 * np.cos(0.2), -0.01 * np.sin(0.2), 0.0])
    shapes = [track for track in tracks.values() if track.layers == (COLLISION,)]
    assert len(shapes) == 2 and len({track.color for track in shapes}) == 2
    shape = next(track for track in shapes if "/top/" in track.name)
    np.testing.assert_array_equal(shape.poses, tracks["/objects/left_box/top"].poses)


def test_recorded_states_are_shown_with_their_reference(tmp_path) -> None:
    path = tmp_path / "scene.xml"
    path.write_text('''<mujoco><asset><material name="blue" rgba="0 0 1 1"/></asset><worldbody>
      <geom name="floor" type="plane" size="1 1 .1"/>
      <geom name="table" type="box" size=".1 .1 .1"/>
      <body><joint type="slide" axis="1 0 0"/><geom name="ball" size=".1" material="blue"/>
        <geom name="hull" size=".1" group="3"/></body>
    </worldbody></mujoco>''')
    qpos = np.array([[0.0], [1.0]])
    scene = rollout_scene(path, np.array([0.0, 0.1]), qpos, qpos + 5, title="t", description="")
    tracks = _tracks(scene)
    assert set(tracks) == {"/rollout/table", "/rollout/ball", "/reference/ball"}
    assert tracks["/rollout/ball"].color == (0, 0, 255)
    np.testing.assert_allclose(tracks["/rollout/ball"].poses[:, 0], [0, 1])
    np.testing.assert_allclose(tracks["/reference/ball"].poses[:, 0], [5, 6])
