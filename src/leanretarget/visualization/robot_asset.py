"""A robot at rest next to open MANO hands, to check its calibration and tracking points."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from leanretarget.contracts import HAND_KEYPOINT_NAMES, RobotAssetSpec, RobotComponentTrajectory
from leanretarget.scene.poses import compose_poses, invert_pose, transform_points
from leanretarget.visualization.mjcf import RobotMesh, component_qpos, robot_meshes
from leanretarget.visualization.robot_asset_mano import OpenManoOverlay, build_open_mano_overlays

SUPPORTED_ROBOTS = ("vw_free_sharpa_wave", "vw_free_wuji_hand2_2")
FINGERS = ("index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class Wrist:
    """The calibrated wrist of a robot hand and the MANO wrist that belongs to it."""

    component_name: str
    hand_side: str
    body: str
    mano_pose: np.ndarray
    robot_pose: np.ndarray


@dataclass(frozen=True)
class RobotAssetScene:
    robot_id: str
    model_path: Path
    meshes: tuple[RobotMesh, ...]  # Collision geometry.
    wrists: tuple[Wrist, ...]
    keypoints: dict[str, np.ndarray]  # The tracked points (21, 3) of every component.
    joint_positions: dict[str, float]  # Without the wrist poses.
    mano_overlays: tuple[OpenManoOverlay, ...] = ()
    mano_error: str | None = None


def scene_from_robot_asset(
    robot: RobotAssetSpec,
    *,
    mano_assets_root: Path | None,
    mano_shape_betas: tuple[float, ...],
    mano_fingers_together: bool,
) -> RobotAssetScene:
    """Place the robot in its open pose; without MANO models the human hands are left out."""
    if robot.robot_id not in SUPPORTED_ROBOTS:
        raise ValueError(
            f"the robot viewer supports only {', '.join(SUPPORTED_ROBOTS)}; "
            f"received {robot.robot_id!r}"
        )
    representation = robot.resolve_representation("mjcf")
    model = mujoco.MjModel.from_xml_path(str(representation.model_path))
    data = mujoco.MjData(model)
    components = _open_pose(model, robot)
    data.qpos[:] = component_qpos(model, components, 1)[0]
    mujoco.mj_kinematics(model, data)

    def body_pose(name: str) -> np.ndarray:
        return np.r_[data.body(name).xpos, data.body(name).xquat]

    wrists, keypoints = [], {}
    for name, component in robot.components.items():
        tracking = representation.semantics["wrist_tracking"][name]["tracking_pose"]
        robot_pose = compose_poses(
            body_pose(component.wrist_site), np.r_[tracking["xyz"], tracking["wxyz"]]
        )
        offset = np.r_[component.wrist_position_offset_xyz, component.wrist_orientation_offset_wxyz]
        wrists.append(Wrist(
            component_name=name, hand_side=component.hand_side, body=component.wrist_site,
            mano_pose=compose_poses(robot_pose, invert_pose(offset)), robot_pose=robot_pose,
        ))
        points = representation.semantics["mano21_tracking_frames"][name]
        keypoints[name] = np.array([
            transform_points(body_pose(point["body"]), point["xyz"])
            for point in (points[keypoint] for keypoint in HAND_KEYPOINT_NAMES)
        ])
    overlays, error = (), None
    if mano_assets_root is not None:
        try:
            overlays = build_open_mano_overlays(
                mano_assets_root,
                {wrist.component_name: (wrist.hand_side, wrist.mano_pose) for wrist in wrists},
                mano_shape_betas,
                fingers_together=mano_fingers_together,
                fingertip_keypoints=representation.semantics.get(
                    "human_fingertip_keypoints", "native"
                ),
            )
        except (FileNotFoundError, RuntimeError) as failure:
            error = str(failure)
    return RobotAssetScene(
        robot_id=robot.robot_id,
        model_path=representation.model_path,
        meshes=robot_meshes(robot, components, collision=True),
        wrists=tuple(wrists),
        keypoints=keypoints,
        joint_positions={
            joint: float(data.joint(joint).qpos[0])
            for component in components.values() for joint in component.joint_names
            if data.joint(joint).qpos.size == 1
        },
        mano_overlays=overlays,
        mano_error=error,
    )


def mapping_display_poses(scene: RobotAssetScene) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The robot and the human hand of every component with their fingers along +Z.

    Both receive the same rotation, which keeps the calibrated orientation between the wrists.
    """
    overlays = {overlay.component_name: overlay for overlay in scene.mano_overlays}
    bases = [HAND_KEYPOINT_NAMES.index(f"{finger}_mcp") for finger in FINGERS]
    tips = [HAND_KEYPOINT_NAMES.index(f"{finger}_tip") for finger in FINGERS]
    result = {}
    for wrist in scene.wrists:
        points = scene.keypoints[wrist.component_name]
        z = np.mean(points[tips] - points[bases], axis=0)
        z /= np.linalg.norm(z)
        x = (points[bases[0]] - points[bases[-1]]) * (1 if wrist.hand_side == "right" else -1)
        x -= z * np.dot(x, z)
        x /= np.linalg.norm(x)
        rotation = np.stack([x, np.cross(z, x), z])
        robot_pose = np.r_[
            -rotation @ wrist.robot_pose[:3],
            Rotation.from_matrix(rotation).as_quat(scalar_first=True),
        ]
        human_pose = robot_pose.copy()
        overlay = overlays.get(wrist.component_name)
        if scene.robot_id == "vw_free_sharpa_wave" and overlay is not None:
            # Sharpa: let the index fingertips coincide. Wuji keeps its calibrated wrist.
            human_tip = transform_points(overlay.pose, overlay.keypoints[tips[0]])
            human_pose[:3] += (
                transform_points(robot_pose, points[tips[0]])
                - transform_points(robot_pose, human_tip)
            )
        result[wrist.component_name] = (robot_pose, human_pose)
    return result


def _open_pose(model, robot: RobotAssetSpec) -> dict[str, RobotComponentTrajectory]:
    """The rest pose of the model with the open finger joints of the robot configuration."""
    result = {}
    for name, component in robot.components.items():
        values = []
        opened = component.open_joint_positions or (None,) * len(component.joint_names)
        for joint, position in zip(component.joint_names, opened, strict=True):
            start = model.joint(joint).qposadr[0]
            free = model.joint(joint).type[0] == int(mujoco.mjtJoint.mjJNT_FREE)
            rest = model.qpos0[start : start + (7 if free else 1)]
            values.extend(rest if position is None else [position])
        result[name] = RobotComponentTrajectory(
            joint_names=component.joint_names, joint_units=component.joint_units,
            q=np.array([values]),
        )
    return result
