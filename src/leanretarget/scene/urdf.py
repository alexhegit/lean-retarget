"""Read the links, joints and meshes of a URDF."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from unisim.utils.math import np_quat_mul


@dataclass(frozen=True, slots=True)
class UrdfJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray


@dataclass(frozen=True, slots=True)
class UrdfModel:
    links: dict[str, ET.Element]
    root_link: str
    ordered_joints: tuple[UrdfJoint, ...]  # Parents before their children.


def parse_urdf(path: Path) -> UrdfModel:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as error:
        raise ValueError(f"robot URDF is not valid XML: {path}") from error
    if root.tag != "robot":
        raise ValueError("URDF root element must be <robot>")
    links: dict[str, ET.Element] = {}
    for link in root.findall("link"):
        name = _required_name(link.get("name"), "URDF link")
        if name in links:
            raise ValueError(f"URDF contains duplicate link {name!r}")
        links[name] = link
    if not links:
        raise ValueError("URDF must contain at least one link")

    joints: list[UrdfJoint] = []
    joint_names: set[str] = set()
    child_links: set[str] = set()
    for element in root.findall("joint"):
        name = _required_name(element.get("name"), "URDF joint")
        if name in joint_names:
            raise ValueError(f"URDF contains duplicate joint {name!r}")
        joint_names.add(name)
        joint_type = _required_name(element.get("type"), f"URDF joint {name!r} type")
        if joint_type not in {"fixed", "revolute", "prismatic"}:
            raise ValueError(
                f"URDF does not support joint {name!r} type {joint_type!r}"
            )
        parent = _joint_link(element, "parent", name)
        child = _joint_link(element, "child", name)
        if parent not in links or child not in links:
            raise ValueError(f"URDF joint {name!r} references an unknown link")
        if parent == child or child in child_links:
            raise ValueError(f"URDF joint {name!r} creates duplicate or cyclic ownership")
        child_links.add(child)
        axis = (
            np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
            if element.find("axis") is None
            else _xyz(
                element.find("axis").get("xyz"),  # type: ignore[union-attr]
                f"URDF joint {name!r} axis",
            )
        )
        norm = float(np.linalg.norm(axis))
        if joint_type != "fixed":
            if norm <= 0.0:
                raise ValueError(f"URDF joint {name!r} axis must be non-zero")
            axis = axis / norm
        joints.append(
            UrdfJoint(
                name=name,
                joint_type=joint_type,
                parent=parent,
                child=child,
                origin=origin_pose(element.find("origin"), f"URDF joint {name!r}"),
                axis=axis,
            )
        )

    roots = set(links) - child_links
    if len(roots) != 1:
        raise ValueError(f"URDF must have exactly one root link, found {sorted(roots)}")
    root_link = next(iter(roots))
    by_parent: dict[str, list[UrdfJoint]] = {}
    for joint in joints:
        by_parent.setdefault(joint.parent, []).append(joint)
    ordered: list[UrdfJoint] = []
    visited = {root_link}
    queue = deque([root_link])
    while queue:
        parent = queue.popleft()
        for joint in by_parent.get(parent, []):
            if joint.child in visited:
                raise ValueError(f"URDF joint tree contains a cycle at {joint.child!r}")
            visited.add(joint.child)
            queue.append(joint.child)
            ordered.append(joint)
    if visited != set(links):
        raise ValueError(
            f"URDF joint tree is disconnected; unreachable links={sorted(set(links) - visited)}"
        )
    return UrdfModel(
        links=links,
        root_link=root_link,
        ordered_joints=tuple(ordered),
    )


def _joint_link(element: ET.Element, tag: str, joint_name: str) -> str:
    child = element.find(tag)
    if child is None:
        raise ValueError(f"URDF joint {joint_name!r} lacks <{tag}>")
    return _required_name(child.get("link"), f"URDF joint {joint_name!r} {tag}")


def origin_pose(element: ET.Element | None, label: str) -> np.ndarray:
    if element is None:
        return np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    xyz = _xyz(element.get("xyz"), f"{label} origin xyz")
    rpy = _xyz(element.get("rpy"), f"{label} origin rpy")
    roll, pitch, yaw = rpy
    qx = np.asarray([math.cos(roll / 2.0), math.sin(roll / 2.0), 0.0, 0.0])
    qy = np.asarray([math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0])
    qz = np.asarray([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
    quaternion = np_quat_mul(qz, np_quat_mul(qy, qx))
    return np.concatenate((xyz, quaternion))


def _xyz(value: str | None, label: str) -> np.ndarray:
    text = "0 0 0" if value is None else value
    try:
        result = np.asarray([float(part) for part in text.split()], dtype=np.float64)
    except ValueError as error:
        raise ValueError(f"{label} must contain three numeric values") from error
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain three finite values")
    return result


def _required_name(value: str | None, label: str) -> str:
    result = str(value or "").strip()
    if not result or "/" in result:
        raise ValueError(f"{label} must be a non-empty scene-safe name")
    return result


def link_geometry(
    visual: ET.Element,
    model_path: Path,
    asset_root: Path,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    geometry = visual.find("geometry")
    if geometry is None or len(geometry) != 1:
        raise ValueError(f"{label} must contain exactly one geometry")
    shape = geometry[0]
    if shape.tag == "mesh":
        filename = str(shape.get("filename", "")).strip()
        relative = Path(filename)
        if (
            not filename
            or relative.is_absolute()
            or "://" in filename
        ):
            raise ValueError(f"{label} mesh path must be package-relative")
        mesh_path = (model_path.parent / relative).resolve()
        outside_asset = mesh_path != asset_root and asset_root not in mesh_path.parents
        if outside_asset or not mesh_path.is_file():
            raise ValueError(f"{label} mesh path is missing or escapes the URDF asset")
        vertices, faces = _load_triangle_mesh(mesh_path)
        scale = (
            np.ones(3, dtype=np.float64)
            if shape.get("scale") is None
            else _xyz(shape.get("scale"), f"{label} mesh scale")
        )
        if not np.isfinite(scale).all() or np.any(np.isclose(scale, 0.0)):
            raise ValueError(f"{label} mesh scale must contain finite non-zero values")
        scaled_faces = faces
        if float(np.prod(scale)) < 0.0:
            scaled_faces = np.ascontiguousarray(faces[:, [0, 2, 1]])
        return np.ascontiguousarray(vertices * scale), scaled_faces
    if shape.tag == "sphere":
        try:
            radius = float(str(shape.get("radius", "")))
        except ValueError as error:
            raise ValueError(f"{label} sphere radius must be numeric") from error
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"{label} sphere radius must be positive and finite")
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
        return (
            np.ascontiguousarray(np.asarray(mesh.vertices, dtype=np.float64)),
            np.ascontiguousarray(np.asarray(mesh.faces, dtype=np.int64)),
        )
    raise ValueError(f"{label} uses unsupported geometry {shape.tag!r}")


def _load_triangle_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"URDF mesh must resolve to one triangle mesh: {path}")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not np.isfinite(vertices).all()
    ):
        raise ValueError(f"URDF mesh is not finite triangle geometry: {path}")
    return np.ascontiguousarray(vertices), np.ascontiguousarray(faces)


def axis_angle_pose(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    result = np.zeros((angle.shape[0], 7), dtype=np.float64)
    half_angle = angle / 2.0
    result[:, 3] = np.cos(half_angle)
    result[:, 4:] = np.sin(half_angle)[:, np.newaxis] * axis[np.newaxis, :]
    return result


def translation_pose(xyz: np.ndarray) -> np.ndarray:
    result = np.zeros((xyz.shape[0], 7), dtype=np.float64)
    result[:, :3] = xyz
    result[:, 3] = 1.0
    return result
