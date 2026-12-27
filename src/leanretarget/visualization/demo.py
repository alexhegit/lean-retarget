"""Scenes of an imported or postprocessed human demonstration."""

from __future__ import annotations

import colorsys
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import trimesh

from leanretarget.contracts import (
    HAND_KEYPOINT_NAMES,
    HumanDemo,
    ObjectAsset,
    ObjectConvexDecomposition,
    ObjectTrajectory,
    PostprocessedHumanDemo,
)
from leanretarget.contracts.demo import CanonicalSupportGeometry
from leanretarget.contracts.object_collision import CapsuleCollisionPiece
from leanretarget.object_kinematics import object_part_world_poses
from leanretarget.scene.poses import transform_points
from leanretarget.visualization.scene import (
    SIDE_COLORS,
    Color,
    DeformingMesh,
    Frame,
    Lines,
    Points,
    RigidMesh,
    Scene,
    Track,
)

OBJECTS, COLLISION, SUPPORTS = "Objects", "Collision shapes", "Table and supports"
SURFACES, KEYPOINTS = "Hand surfaces", "Hand keypoints"
SKELETONS, WRISTS = "Hand skeletons", "Wrist frames"
TRACKING_POINTS = "Object tracking points"
OBJECT_COLORS: tuple[Color, ...] = (
    (245, 180, 60), (90, 200, 130), (180, 120, 235), (230, 105, 70),
)
SUPPORT_COLOR: Color = (140, 89, 51)
# Each finger is a chain of four keypoints that starts at the wrist.
SKELETON_EDGES = np.array([
    (0 if index % 4 == 1 else index - 1, index) for index in range(1, len(HAND_KEYPOINT_NAMES))
])


def load_scene(path: Path) -> Scene:
    from leanretarget.artifacts import (
        load_human_demo_artifact,
        load_postprocessed_human_demo_artifact,
    )

    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["artifact_type"] == "leanretarget.human_demo":
        loaded = load_human_demo_artifact(path)
        return demo_scene(loaded.demo, loaded.object_assets, loaded.object_collision_resources)
    loaded = load_postprocessed_human_demo_artifact(path)
    return postprocessed_scene(
        loaded.postprocessed, loaded.object_assets, loaded.object_collision_resources
    )


def demo_scene(
    demo: HumanDemo,
    assets: Mapping[str, ObjectAsset],
    collision: Mapping[str, ObjectConvexDecomposition],
) -> Scene:
    return Scene(
        title="Human demonstration",
        description=_description(demo, demo.demo_id),
        timestamps=demo.timestamps,
        tracks=_demo_tracks(demo, assets, collision, demo.support_geometries or ()),
        hidden=frozenset({KEYPOINTS, SKELETONS, WRISTS}),
    )


def postprocessed_scene(
    postprocessed: PostprocessedHumanDemo,
    assets: Mapping[str, ObjectAsset],
    collision: Mapping[str, ObjectConvexDecomposition],
) -> Scene:
    """The demonstration with the points that are tracked and, if extracted, the contacts."""
    demo = postprocessed.demo
    supports = demo.support_geometries or ()
    if postprocessed.table is not None:
        # The postprocessing may have moved the table.
        table = postprocessed.table
        supports = (table, *(s for s in supports if s.geometry_id != table.geometry_id))
    parts = {
        name: object_part_world_poses(assets[trajectory.asset_id], trajectory)
        for name, trajectory in demo.objects.items()
    }
    points = tuple(
        Points(
            name=f"/tracking_points/{name}/{part}", layers=(TRACKING_POINTS,),
            color=(60, 205, 235), size=0.005, valid=demo.objects[name].validity,
            positions=transform_points(parts[name][part][:, None], point_set.positions),
        )
        for name, profile in postprocessed.fixed_object_point_profiles.items()
        for part, point_set in profile.tracking_parts.items()
    )
    hidden = {KEYPOINTS, SKELETONS, WRISTS}
    contacts = None
    if postprocessed.contact_reference is not None:
        from leanretarget.visualization.human_contacts import human_contact_scene

        contacts = human_contact_scene(postprocessed.contact_reference, demo, parts)
        hidden.add(TRACKING_POINTS)
    return Scene(
        title="Postprocessed demonstration",
        description=_description(demo, postprocessed.postprocessed_demo_id),
        timestamps=demo.timestamps,
        tracks=(*_demo_tracks(demo, assets, collision, supports), *points),
        hidden=frozenset(hidden),
        contacts=contacts,
    )


def side_layer(side: str) -> str:
    return f"{side.capitalize()} hand"


def surface_tracks(
    demo: HumanDemo, layers: Mapping[str, tuple[str, ...]]
) -> tuple[DeformingMesh, ...]:
    """The surface of every hand of the demonstration, in the ``layers`` of its side."""
    return tuple(
        DeformingMesh(
            name=f"/hands/{side}", layers=layers[side], color=SIDE_COLORS[side], opacity=0.35,
            valid=surface.validity, vertices=surface.vertices, faces=surface.faces,
        )
        for side, surface in demo.hand_surfaces.items()
    )


def object_tracks(
    trajectories: Mapping[str, ObjectTrajectory],
    assets: Mapping[str, ObjectAsset],
    collision: Mapping[str, ObjectConvexDecomposition],
) -> tuple[RigidMesh, ...]:
    """The meshes of every object part, and its collision shapes as a layer of their own."""
    visual, shapes = [], []
    for name, trajectory in trajectories.items():
        poses = object_part_world_poses(assets[trajectory.asset_id], trajectory)
        for part, mesh in assets[trajectory.asset_id].parts.items():
            visual.append(RigidMesh(
                name=f"/objects/{name}/{part}", layers=(OBJECTS,), valid=trajectory.validity,
                color=OBJECT_COLORS[len(visual) % len(OBJECT_COLORS)],
                vertices=mesh.vertices, faces=mesh.faces, poses=poses[part],
            ))
        for index, piece in enumerate(collision[name].pieces if name in collision else ()):
            vertices, faces = _piece_mesh(piece)
            shapes.append(RigidMesh(
                name=f"/collision/{name}/{piece.object_part}/{piece.name}", layers=(COLLISION,),
                valid=trajectory.validity, color=_distinct_color(index), opacity=0.65,
                vertices=vertices, faces=faces, poses=poses[piece.object_part],
            ))
    return (*visual, *shapes)


def support_tracks(
    supports: Iterable[CanonicalSupportGeometry], frames: int
) -> tuple[RigidMesh, ...]:
    """The table and the other fixed boxes or meshes."""
    tracks = []
    for support in supports:
        if support.shape == "mesh":
            mesh = support.visual_mesh
        elif support.shape == "box":
            mesh = trimesh.creation.box(extents=support.size_m)
        else:
            continue
        tracks.append(RigidMesh(
            name=f"/supports/{support.geometry_id}", layers=(SUPPORTS,), color=SUPPORT_COLOR,
            opacity=0.5, vertices=mesh.vertices, faces=mesh.faces,
            poses=np.tile(support.pose, (frames, 1)),
        ))
    return tuple(tracks)


def _demo_tracks(demo, assets, collision, supports) -> tuple[Track, ...]:
    hands: list[Track] = [*surface_tracks(
        demo, {side: (side_layer(side), SURFACES) for side in demo.hand_surfaces}
    )]
    for side, hand in demo.hands.items():
        common = {"color": SIDE_COLORS[side], "valid": hand.validity}
        hands += [
            Points(
                name=f"/keypoints/{side}", layers=(side_layer(side), KEYPOINTS), size=0.006,
                positions=hand.keypoints, **common,
            ),
            Lines(
                name=f"/skeletons/{side}", layers=(side_layer(side), SKELETONS),
                positions=hand.keypoints, edges=SKELETON_EDGES, **common,
            ),
            Frame(
                name=f"/wrists/{side}", layers=(side_layer(side), WRISTS),
                poses=hand.wrist_pose, valid=hand.validity,
            ),
        ]
    return (
        *hands,
        *object_tracks(demo.objects, assets, collision),
        *support_tracks(supports, len(demo.timestamps)),
    )


def _description(demo: HumanDemo, name: str) -> str:
    """The identity of the demonstration and the frames that are not valid."""
    lines = [f"`{name}`"]
    masks = {
        **{f"{side} hand": hand.validity for side, hand in demo.hands.items()},
        **{f"{side} hand surface": s.validity for side, s in demo.hand_surfaces.items()},
        **{name: trajectory.validity for name, trajectory in demo.objects.items()},
    }
    lines += [
        f"Invalid frames of {name}: {invalid_ranges(valid)}"
        for name, valid in masks.items() if valid is not None and not np.all(valid)
    ]
    return "\n\n".join(lines)


def invalid_ranges(valid: np.ndarray) -> str:
    """The frames that are not valid, as ``3-5, 9``."""
    frames = np.flatnonzero(~np.asarray(valid, dtype=bool))
    runs = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)
    return ", ".join(f"{r[0]}" if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in runs)


def _piece_mesh(piece) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(piece, CapsuleCollisionPiece):
        return piece.mesh.vertices, piece.mesh.faces
    mesh = trimesh.creation.capsule(radius=piece.radius_m, height=2 * piece.half_length_m)
    pose = np.r_[piece.pos_m, piece.quat_wxyz]
    return transform_points(pose, mesh.vertices), mesh.faces


def _distinct_color(index: int) -> Color:
    """Neighboring collision pieces differ clearly in hue."""
    hue = (0.07 + index * 0.618033988749895) % 1.0
    value = 0.95 if (index // 12) % 2 == 0 else 0.78
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.70, value)
    return round(red * 255), round(green * 255), round(blue * 255)
