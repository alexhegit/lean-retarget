"""The links, joints and meshes that the contact mapping reads from a URDF."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from leanretarget.contracts import (
    RobotAssetEntry,
    RobotAssetRepresentation,
    RobotAssetSpec,
    RobotComponentSpec,
)
from leanretarget.scene.contacts.robot_geometry import RobotGeometry
from leanretarget.scene.poses import compose_poses, transform_points

URDF = """<?xml version="1.0"?>
<robot name="fixture">
  <link name="base">
    <visual><geometry><sphere radius="0.05" /></geometry></visual>
  </link>
  <joint name="hinge" type="revolute">
    <parent link="base" /><child link="tip" />
    <origin xyz="0 1 0" rpy="0 0 1.5707963267948966" />
    <axis xyz="0 0 1" />
  </joint>
  <link name="tip">
    <visual>
      <origin xyz="1 0 0" rpy="0 0 0" />
      <geometry><mesh filename="triangle.obj" /></geometry>
    </visual>
  </link>
</robot>
"""


def _robot(tmp_path: Path, urdf: str) -> RobotAssetSpec:
    (tmp_path / "triangle.obj").write_text("v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n")
    path = tmp_path / "robot.urdf"
    path.write_text(urdf)
    representation = RobotAssetRepresentation(
        representation_id="urdf", version="1", format_family="urdf", package="test",
        package_entry_path=Path("robot.urdf"), model_path=path,
        dependency_closure_fingerprint="closure", representation_fingerprint="representation",
        consumers=("visualization",), semantics={
            "frame": "robot_base", "length_unit": "m", "angle_unit": "rad",
            "quaternion_convention": "wxyz", "joint_names": ["hinge"],
            "link_names": ["base", "tip"],
        },
        entries={"right_hand": RobotAssetEntry("right_hand", Path("robot.urdf"), path)},
        default_entry="right_hand",
    )
    return RobotAssetSpec(
        robot_id="fixture", embodiment="right_hand", model_format="urdf", model_path=path,
        asset_fingerprint="asset",
        components={"right_hand": RobotComponentSpec(
            hand_side="right", joint_names=("hinge",), joint_units=("rad",), wrist_site="base",
            landmark_sites={"thumb_tip": "tip"}, finger_joint_groups={"finger": ("hinge",)},
        )},
        configuration={"name": "fixture", "representations": {"urdf": {"asset_directory": "."}}},
        representations={"urdf": representation}, legacy_representation_id="urdf",
    )


def test_links_follow_joint_origins_and_motion(tmp_path: Path) -> None:
    geometry = RobotGeometry(_robot(tmp_path, URDF))
    mesh = next(mesh for mesh in geometry.meshes if mesh.link == "tip")
    for angle, position in ((0.0, [0, 2, 0]), (np.pi / 2, [-1, 1, 0])):
        pose = compose_poses(geometry.poses({"hinge": angle})["tip"], mesh.origin)
        np.testing.assert_allclose(pose[:3], position, atol=1e-12)
        # The mesh turns with the origin of the joint (90 degrees) and its angle.
        turned = [np.cos(np.pi / 2 + angle), np.sin(np.pi / 2 + angle), 0]
        np.testing.assert_allclose(
            transform_points(pose, [1.0, 0, 0]) - pose[:3], turned, atol=1e-12
        )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda text: text.replace(
                'name="hinge" type="revolute"',
                'name="hinge" type="continuous"',
            ),
            "does not support.*continuous",
        ),
        (
            lambda text: text.replace(
                "</robot>",
                """  <link name="orphan_a" />
  <link name="orphan_b" />
  <joint name="orphan_ab" type="fixed">
    <parent link="orphan_a" /><child link="orphan_b" />
  </joint>
  <joint name="orphan_ba" type="fixed">
    <parent link="orphan_b" /><child link="orphan_a" />
  </joint>
</robot>""",
            ),
            "disconnected",
        ),
        (
            lambda text: text.replace(
                "</robot>",
                """  <link name="duplicate_child" />
  <joint name="hinge" type="fixed">
    <parent link="base" /><child link="duplicate_child" />
  </joint>
</robot>""",
            ),
            "duplicate joint",
        ),
        (
            lambda text: text.replace('filename="triangle.obj"', 'filename="../triangle.obj"'),
            "escapes the URDF asset",
        ),
        (
            lambda text: text.replace(
                '<mesh filename="triangle.obj" />', '<box size="1 1 1" />'
            ),
            "unsupported geometry.*box",
        ),
    ],
    ids=(
        "unknown-joint-type",
        "disconnected-cycle",
        "duplicate-joint",
        "escaping-mesh",
        "unsupported-geometry",
    ),
)
def test_invalid_urdf_inputs_fail_closed(
    tmp_path: Path, mutate: Callable[[str], str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        RobotGeometry(_robot(tmp_path, mutate(URDF)))
