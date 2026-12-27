"""The scene of a robot reference from the kinematic retargeting."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from leanretarget.contracts import HAND_KEYPOINT_NAMES, RobotAssetSpec, RobotKinematicReference
from leanretarget.scene.poses import transform_points
from leanretarget.tabletop import table_from_mapping
from leanretarget.visualization.demo import (
    COLLISION,
    object_tracks,
    support_tracks,
    surface_tracks,
)
from leanretarget.visualization.mjcf import component_qpos, robot_meshes
from leanretarget.visualization.scene import (
    DeformingMesh,
    Points,
    Scene,
    resample,
    resample_valid,
)

HUMAN_HANDS = "Human hands"
ROBOT_KEYPOINTS, HUMAN_KEYPOINTS = "Robot keypoints (orange)", "Human keypoints (green)"


def load_scene(path: Path) -> Scene:
    from leanretarget.artifacts import load_robot_kinematic_reference_artifact
    from leanretarget.kinematic_retarget.registry import bootstrap_robot_registry

    loaded = load_robot_kinematic_reference_artifact(path)
    reference = loaded.reference
    configuration = reference.provenance.configuration["robot_configuration"]
    robot = bootstrap_robot_registry().create(configuration["name"], configuration)
    if robot.asset_fingerprint != reference.robot_asset_fingerprint:
        raise ValueError("the robot of the h2r task changed since this reference was made")
    demo, times = loaded.source.postprocessed.demo, reference.timestamps
    meshes = tuple(
        replace(
            mesh, layers=(robot_layer(robot, mesh.component_name),),
            valid=reference.component_validity(mesh.component_name),
        )
        for mesh in robot_meshes(robot, reference.components)
    )
    keypoints = tuple(
        Points(
            name=f"/human_keypoints/{side}", layers=(HUMAN_KEYPOINTS,), color=(70, 215, 155),
            size=0.006, positions=resample(demo.timestamps, hand.keypoints, times),
            valid=resample_valid(demo.timestamps, hand.validity, times),
        )
        for side, hand in demo.hands.items()
    )
    # The table that the solver kept the robot off, and the other supports of the task.
    table = reference.provenance.configuration.get("table") or {}
    supports = demo.support_geometries or ()
    if table.get("enabled", False):
        table = table_from_mapping(table)
        supports = (table, *(s for s in supports if s.geometry_id != table.geometry_id))
    return Scene(
        title="Kinematic reference",
        description=(
            f"`{reference.reference_id}`\n\nRobot: `{reference.robot_id}` · "
            f"method: `{reference.provenance.retargeter}`"
        ),
        timestamps=times,
        tracks=(
            *meshes,
            *object_tracks(
                reference.objects, loaded.source.object_assets,
                loaded.source.object_collision_resources,
            ),
            *support_tracks(supports, len(times)),
            *human_hands(demo, times),
            *_robot_keypoints(reference, robot),
            *keypoints,
        ),
        hidden=frozenset({COLLISION, HUMAN_HANDS, ROBOT_KEYPOINTS, HUMAN_KEYPOINTS}),
    )


def robot_layer(robot: RobotAssetSpec, component: str) -> str:
    return f"{robot.components[component].hand_side.capitalize()} robot hand"


def human_hands(demo, times: np.ndarray) -> tuple[DeformingMesh, ...]:
    """The hands of the demonstration at the timestamps of the robot, for comparison."""
    return tuple(
        replace(
            track, vertices=resample(demo.timestamps, track.vertices, times).astype(np.float32),
            valid=resample_valid(demo.timestamps, track.valid, times),
        )
        for track in surface_tracks(demo, dict.fromkeys(demo.hand_surfaces, (HUMAN_HANDS,)))
    )


def _robot_keypoints(
    reference: RobotKinematicReference, robot: RobotAssetSpec
) -> tuple[Points, ...]:
    """The points of the robot that follow the hand keypoints."""
    representation = robot.resolve_representation("mjcf")
    frames = representation.semantics.get("mano21_tracking_frames", {})
    model = mujoco.MjModel.from_xml_path(str(representation.model_path))
    data = mujoco.MjData(model)
    points = {
        name: [frames[name][keypoint] for keypoint in HAND_KEYPOINT_NAMES]
        for name in reference.components if name in frames
    }
    bodies = {name: [model.body(p["body"]).id for p in value] for name, value in points.items()}
    offsets = {name: np.array([p["xyz"] for p in value]) for name, value in points.items()}
    positions = {name: [] for name in points}
    for state in component_qpos(model, reference.components, len(reference.timestamps)):
        data.qpos[:] = state
        mujoco.mj_kinematics(model, data)
        for name, body in bodies.items():
            poses = np.concatenate((data.xpos[body], data.xquat[body]), axis=-1)
            positions[name].append(transform_points(poses, offsets[name]))
    return tuple(
        Points(
            name=f"/robot_keypoints/{name}", layers=(ROBOT_KEYPOINTS,), color=(255, 145, 55),
            size=0.006, positions=np.array(track), valid=reference.component_validity(name),
        )
        for name, track in positions.items()
    )
