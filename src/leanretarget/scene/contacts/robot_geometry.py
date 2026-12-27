"""The links of a robot's URDF, which name the regions of the contact mapping."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from leanretarget.kinematic_retarget.robot_assets import (
    robot_asset_root,
    urdf_representation_id,
)
from leanretarget.scene.poses import compose_poses
from leanretarget.scene.urdf import (
    axis_angle_pose,
    link_geometry,
    origin_pose,
    parse_urdf,
    translation_pose,
)


def collision_link_names(robot) -> set[str]:
    """Read the mapping's URDF collision inventory without loading mesh geometry."""
    representation = robot.resolve_representation(urdf_representation_id(robot))
    entry_id = "bimanual" if len(robot.components) > 1 else next(iter(robot.components))
    root = ET.parse(representation.resolve_entry(entry_id).model_path).getroot()
    return {
        link.attrib["name"] for link in root.findall("link") if link.find("collision") is not None
    }


@dataclass(frozen=True)
class LinkMesh:
    link: str
    layer: str
    vertices: np.ndarray
    faces: np.ndarray
    origin: np.ndarray


class RobotGeometry:
    def __init__(self, robot):
        self.representation = robot.resolve_representation(urdf_representation_id(robot))
        entry_id = "bimanual" if len(robot.components) > 1 else next(iter(robot.components))
        entry = self.representation.resolve_entry(entry_id)
        self.model = parse_urdf(entry.model_path)
        root = robot_asset_root(robot, self.representation).resolve()
        self.meshes = []
        for name, link in self.model.links.items():
            for layer in ("collision", "visual"):
                for element in link.findall(layer):
                    vertices, faces = link_geometry(element, entry.model_path, root, name)
                    self.meshes.append(
                        LinkMesh(
                            name,
                            layer,
                            vertices,
                            faces,
                            origin_pose(element.find("origin"), name),
                        )
                    )

    def poses(self, joint_values: dict[str, float]) -> dict[str, np.ndarray]:
        poses = {self.model.root_link: np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])}
        for joint in self.model.ordered_joints:
            local = joint.origin
            if joint.joint_type != "fixed":
                q = joint_values[joint.name]
                motion = (
                    axis_angle_pose(joint.axis, np.array([q]))[0]
                    if joint.joint_type == "revolute"
                    else translation_pose((joint.axis * q)[None])[0]
                )
                local = compose_poses(local, motion)
            poses[joint.child] = compose_poses(poses[joint.parent], local)
        return poses
