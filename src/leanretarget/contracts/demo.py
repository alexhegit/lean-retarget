"""Minimal canonical human-demonstration contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from leanretarget.fields import non_empty

from .object_physics import JointPhysics, PartPhysics

BENCHMARK_WORLD_FRAME = "benchmark_world"
HAND_KEYPOINT_SCHEMA = "mano21"
HAND_ORIENTATION_SCHEMA = "mano21_anatomical"
HAND_KEYPOINT_NAMES = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)
HUMAN_DEMO_SCHEMA_VERSION = "7"
MANO_CLOSED_HAND_SURFACE_SCHEMA = "mano_closed_778_v1"


def _sha256(value: str | None, label: str) -> str:
    if value is None or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{label} must be lowercase SHA-256 hex")
    return value


def _numeric_array(value: object, label: str) -> np.ndarray:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{label} must be a numeric array")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite values")
    return array


def _pose_track(value: object, frame_count: int, label: str) -> np.ndarray:
    array = _numeric_array(value, label)
    if array.shape != (frame_count, 7):
        raise ValueError(f"{label} must have shape {(frame_count, 7)}, got {array.shape}")
    if not np.allclose(np.linalg.norm(array[:, 3:], axis=1), 1.0, atol=1.0e-5):
        raise ValueError(f"{label} quaternions must be unit wxyz values")
    return array


def _validity_track(value: object | None, frame_count: int, label: str) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value)
    if array.dtype != np.bool_ or array.shape != (frame_count,):
        raise ValueError(f"{label} must be a bool array with shape {(frame_count,)}")
    return array


@dataclass(frozen=True, slots=True)
class HumanDemoSource:
    """Identify the dataset-native sequence behind one canonical demo."""

    dataset: str
    sequence_id: str
    subject_id: str | None = None

    def __post_init__(self) -> None:
        non_empty(self.dataset, "dataset")
        non_empty(self.sequence_id, "sequence_id")
        if self.subject_id is not None:
            non_empty(self.subject_id, "subject_id")


@dataclass(frozen=True, slots=True)
class PreprocessingProvenance:
    """Record how dataset-native inputs became benchmark-world trajectories."""

    preprocessor: str
    preprocessor_version: str
    configuration: Mapping[str, object] = field(default_factory=dict)
    operations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        non_empty(self.preprocessor, "preprocessor")
        non_empty(self.preprocessor_version, "preprocessor_version")
        if any(not operation.strip() for operation in self.operations):
            raise ValueError("preprocessing operations must be non-empty strings")


@dataclass(frozen=True, slots=True)
class HandTrajectory:
    """Canonical wrist pose, MANO21 positions, and optional anatomical frames."""

    wrist_pose: np.ndarray
    keypoints: np.ndarray
    validity: np.ndarray | None = None
    orientations: np.ndarray | None = None
    orientation_schema: str | None = None

    def validate(self, frame_count: int, side: str) -> None:
        wrist_pose = _pose_track(self.wrist_pose, frame_count, f"{side} wrist_pose")
        keypoints = _numeric_array(self.keypoints, f"{side} keypoints")
        expected_shape = (frame_count, len(HAND_KEYPOINT_NAMES), 3)
        if keypoints.shape != expected_shape:
            raise ValueError(
                f"{side} keypoints must have shape {expected_shape}, "
                f"got {keypoints.shape}"
            )
        if not np.allclose(wrist_pose[:, :3], keypoints[:, 0, :], atol=1.0e-6):
            raise ValueError(f"{side} wrist translation must equal MANO21 keypoint 0")
        _validity_track(self.validity, frame_count, f"{side} validity")
        if self.orientations is None:
            if self.orientation_schema is not None:
                raise ValueError(
                    f"{side} orientation_schema must be absent without orientations"
                )
            return
        if self.orientation_schema is None:
            raise ValueError(f"{side} orientations require orientation_schema")
        if self.orientation_schema != HAND_ORIENTATION_SCHEMA:
            raise ValueError(
                f"{side} orientation_schema must be {HAND_ORIENTATION_SCHEMA!r}"
            )
        orientations = _numeric_array(self.orientations, f"{side} orientations")
        expected_orientation_shape = (frame_count, len(HAND_KEYPOINT_NAMES), 4)
        if orientations.shape != expected_orientation_shape:
            raise ValueError(
                f"{side} orientations must have shape {expected_orientation_shape}, "
                f"got {orientations.shape}"
            )
        if not np.allclose(
            np.linalg.norm(orientations, axis=-1), 1.0, atol=1.0e-5
        ):
            raise ValueError(f"{side} orientations must contain unit wxyz values")


@dataclass(frozen=True, slots=True)
class ObjectTrajectory:
    """Canonical root motion and articulated joint positions for one object instance."""

    asset_id: str
    root_pose: np.ndarray
    joint_names: tuple[str, ...]
    q: np.ndarray
    validity: np.ndarray | None = None
    physical_properties: Mapping[str, PartPhysics] = field(default_factory=dict)

    def validate(self, frame_count: int, instance_id: str) -> None:
        non_empty(self.asset_id, f"object '{instance_id}' asset_id")
        _pose_track(self.root_pose, frame_count, f"object '{instance_id}' root_pose")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError(f"object '{instance_id}' joint_names must be unique")
        if any(not name.strip() for name in self.joint_names):
            raise ValueError(f"object '{instance_id}' joint_names must be non-empty")
        q = _numeric_array(self.q, f"object '{instance_id}' q")
        expected = (frame_count, len(self.joint_names))
        if q.shape != expected:
            raise ValueError(f"object '{instance_id}' q must have shape {expected}, got {q.shape}")
        _validity_track(self.validity, frame_count, f"object '{instance_id}' validity")
        if not isinstance(self.physical_properties, Mapping):
            raise TypeError(f"object '{instance_id}' physical_properties must be a mapping")
        for part, value in self.physical_properties.items():
            non_empty(part, "physical part name")
            if not isinstance(value, PartPhysics):
                raise TypeError("physical_properties values must be PartPhysics")


@dataclass(frozen=True, slots=True)
class HandSurface:
    """Optional deformable hand mesh with opt-in verified geometry semantics."""

    vertices: np.ndarray
    faces: np.ndarray
    validity: np.ndarray | None = None
    surface_schema: str | None = None
    topology_fingerprint: str | None = None
    frame: str | None = None
    unit: str | None = None
    source_fingerprint: str | None = None
    provenance: Mapping[str, object] = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        """Return whether this surface carries the complete verified descriptor."""
        return self.surface_schema is not None

    def validate(self, frame_count: int, side: str) -> None:
        vertices = _numeric_array(self.vertices, f"{side} hand surface vertices")
        faces = np.asarray(self.faces)
        if vertices.ndim != 3 or vertices.shape[0] != frame_count or vertices.shape[2] != 3:
            raise ValueError(
                f"{side} hand surface vertices must have shape (T,V,3) with T={frame_count}"
            )
        if not np.issubdtype(faces.dtype, np.integer) or faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"{side} hand surface faces must have integer shape (F,3)")
        if faces.size == 0 or faces.min() < 0 or faces.max() >= vertices.shape[1]:
            raise ValueError(f"{side} hand surface faces contain invalid vertex indices")
        _validity_track(self.validity, frame_count, f"{side} hand surface validity")
        if not isinstance(self.provenance, Mapping):
            raise TypeError(f"{side} hand surface provenance must be a mapping")

        descriptor = (
            self.topology_fingerprint,
            self.frame,
            self.unit,
            self.source_fingerprint,
        )
        if self.surface_schema is None:
            if any(value is not None for value in descriptor) or self.provenance:
                raise ValueError(
                    f"{side} unverified hand surface must not carry a partial descriptor"
                )
            return

        non_empty(self.surface_schema, f"{side} hand surface schema")
        if self.frame != BENCHMARK_WORLD_FRAME:
            raise ValueError(
                f"{side} verified hand surface frame must be {BENCHMARK_WORLD_FRAME!r}"
            )
        if self.unit != "m":
            raise ValueError(f"{side} verified hand surface unit must be 'm'")
        _sha256(self.topology_fingerprint, f"{side} hand surface topology_fingerprint")
        _sha256(self.source_fingerprint, f"{side} hand surface source_fingerprint")
        expected_topology = hashlib.sha256(
            np.ascontiguousarray(faces, dtype=np.int64).tobytes()
        ).hexdigest()
        if self.topology_fingerprint != expected_topology:
            raise ValueError(f"{side} hand surface topology fingerprint mismatch")
        for key in ("producer", "producer_version", "vertex_order", "face_winding"):
            value = self.provenance.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{side} verified hand surface provenance requires non-empty {key!r}"
                )
        if self.provenance.get("source_model_sha256") != self.source_fingerprint:
            raise ValueError(
                f"{side} verified hand surface source fingerprint does not match provenance"
            )


@dataclass(frozen=True, slots=True)
class ObjectMesh:
    """Static triangle mesh in one object-part local frame."""

    vertices: np.ndarray
    faces: np.ndarray

    def validate(self, label: str) -> None:
        vertices = _numeric_array(self.vertices, f"{label} vertices")
        faces = np.asarray(self.faces)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 3:
            raise ValueError(f"{label} vertices must have shape (V,3)")
        if not np.issubdtype(faces.dtype, np.integer) or faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"{label} faces must have integer shape (F,3)")
        if faces.size == 0 or faces.min() < 0 or faces.max() >= vertices.shape[0]:
            raise ValueError(f"{label} faces contain invalid vertex indices")


@dataclass(frozen=True, slots=True)
class ObjectMeshVariant:
    """Optional geometry for one object-part variant.

    Variant geometry is additive to the canonical ``ObjectAsset.parts`` and
    remains method-independent.  The stored mesh is always in the declared
    ``unit`` and ``frame``; ``scale`` records the source-to-stored scale used
    while materializing the payload.
    """

    mesh: ObjectMesh
    frame: str
    unit: str
    scale: float
    provenance: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        non_empty(self.frame, "object mesh variant frame")
        non_empty(self.unit, "object mesh variant unit")
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("object mesh variant scale must be finite and positive")
        self.mesh.validate("object mesh variant")
        if not isinstance(self.provenance, Mapping):
            raise TypeError("object mesh variant provenance must be a mapping")
        json.dumps(self.provenance, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class ObjectJoint:
    """One single-DoF joint in a static object asset."""

    name: str
    parent: str
    child: str
    joint_type: str
    axis: tuple[float, float, float]
    origin_pose: tuple[float, float, float, float, float, float, float]
    limits: tuple[float, float] | None = None
    damping: float | None = None
    friction: float | None = None
    effort: float | None = None
    velocity: float | None = None
    # T_parent_child(q) = origin_pose * motion(q) * child_pose.
    child_pose: tuple[float, float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
    )

    def __post_init__(self) -> None:
        non_empty(self.name, "object joint name")
        JointPhysics(self.limits, self.damping, self.friction, self.effort, self.velocity)
        non_empty(self.parent, f"joint '{self.name}' parent")
        non_empty(self.child, f"joint '{self.name}' child")
        if self.joint_type not in {"revolute", "prismatic"}:
            raise ValueError("object joint_type must be 'revolute' or 'prismatic'")
        axis = np.asarray(self.axis, dtype=np.float64)
        if axis.shape != (3,) or not np.isfinite(axis).all():
            raise ValueError(f"joint '{self.name}' axis must contain three finite values")
        if not np.isclose(np.linalg.norm(axis), 1.0, atol=1.0e-6):
            raise ValueError(f"joint '{self.name}' axis must be unit length")
        pose = np.asarray(self.origin_pose, dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError(f"joint '{self.name}' origin_pose must contain seven finite values")
        if not np.isclose(np.linalg.norm(pose[3:]), 1.0, atol=1.0e-6):
            raise ValueError(f"joint '{self.name}' origin quaternion must be unit wxyz")
        child = np.asarray(self.child_pose, dtype=np.float64)
        if child.shape != (7,) or not np.isfinite(child).all() or not np.isclose(
            np.linalg.norm(child[3:]), 1.0, atol=1e-6
        ):
            raise ValueError(f"joint '{self.name}' child_pose must be finite xyz-wxyz")


@dataclass(frozen=True, slots=True)
class ObjectAsset:
    """Static geometry and kinematic tree referenced by object trajectories."""

    asset_id: str
    root_part: str
    parts: Mapping[str, ObjectMesh]
    joints: tuple[ObjectJoint, ...] = ()
    mesh_variants: Mapping[str, Mapping[str, ObjectMeshVariant]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        non_empty(self.asset_id, "object asset_id")
        non_empty(self.root_part, "object root_part")
        if not self.parts or self.root_part not in self.parts:
            raise ValueError("object asset must contain its root_part")
        for part_name, mesh in self.parts.items():
            non_empty(part_name, "object part name")
            mesh.validate(f"object part '{part_name}'")
        if not isinstance(self.mesh_variants, Mapping):
            raise TypeError("object mesh_variants must be a mapping")
        for variant_name, variant_parts in self.mesh_variants.items():
            non_empty(str(variant_name), "object mesh variant name")
            if not isinstance(variant_parts, Mapping) or not variant_parts:
                raise ValueError(
                    f"object mesh variant '{variant_name}' must contain at least one part"
                )
            for part_name, variant in variant_parts.items():
                if part_name not in self.parts:
                    raise ValueError(
                        f"object mesh variant '{variant_name}' references unknown "
                        f"part '{part_name}'"
                    )
                if not isinstance(variant, ObjectMeshVariant):
                    raise TypeError(
                        f"object mesh variant '{variant_name}/{part_name}' must be "
                        "ObjectMeshVariant"
                    )
        names = tuple(joint.name for joint in self.joints)
        if len(set(names)) != len(names):
            raise ValueError("object asset joint names must be unique")
        children: set[str] = set()
        for joint in self.joints:
            if joint.parent not in self.parts or joint.child not in self.parts:
                raise ValueError(f"joint '{joint.name}' references an unknown object part")
            if joint.child == self.root_part or joint.child in children:
                raise ValueError(f"joint '{joint.name}' creates an invalid kinematic tree")
            children.add(joint.child)
        reachable = {self.root_part}
        unresolved = list(self.joints)
        while unresolved:
            remaining = [joint for joint in unresolved if joint.parent not in reachable]
            for joint in unresolved:
                if joint.parent in reachable:
                    reachable.add(joint.child)
            if len(remaining) == len(unresolved):
                raise ValueError("object asset joints must form a tree rooted at root_part")
            unresolved = remaining
        if reachable != set(self.parts):
            raise ValueError("every object part must be connected to root_part")

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(joint.name for joint in self.joints)


def object_kinematic_tree_fingerprint(asset: ObjectAsset) -> str:
    """Fingerprint one object part tree independently from mesh bytes."""
    payload = {
        "asset_id": asset.asset_id,
        "root_part": asset.root_part,
        "part_names": list(asset.parts),
        "joints": [
            {
                "name": joint.name,
                "parent": joint.parent,
                "child": joint.child,
                "joint_type": joint.joint_type,
                "axis": list(joint.axis),
                "origin_pose": list(joint.origin_pose),
                **({"child_pose": list(joint.child_pose)}
                   if tuple(joint.child_pose) != (0., 0., 0., 1., 0., 0., 0.) else {}),
                "limits": list(joint.limits) if joint.limits is not None else [None, None],
                **{name: getattr(joint, name) for name in
                   ("damping", "friction", "effort", "velocity")
                   if getattr(joint, name) is not None},
            }
            for joint in asset.joints
        ],
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def object_asset_fingerprint(asset: ObjectAsset) -> str:
    """Fingerprint canonical object geometry together with its kinematic tree."""
    payload = {
        "kinematic_tree_fingerprint": object_kinematic_tree_fingerprint(asset),
        "parts": {
            part_name: {
                "vertices_sha256": hashlib.sha256(
                    np.ascontiguousarray(mesh.vertices, dtype=np.float64).tobytes()
                ).hexdigest(),
                "faces_sha256": hashlib.sha256(
                    np.ascontiguousarray(mesh.faces, dtype=np.int64).tobytes()
                ).hexdigest(),
            }
            for part_name, mesh in sorted(asset.parts.items())
        },
        "mesh_variants": {
            variant_name: {
                part_name: {
                    "vertices_sha256": hashlib.sha256(
                        np.ascontiguousarray(
                            variant.mesh.vertices, dtype=np.float64
                        ).tobytes()
                    ).hexdigest(),
                    "faces_sha256": hashlib.sha256(
                        np.ascontiguousarray(
                            variant.mesh.faces, dtype=np.int64
                        ).tobytes()
                    ).hexdigest(),
                    "frame": variant.frame,
                    "unit": variant.unit,
                    "scale": variant.scale,
                    "provenance": dict(variant.provenance),
                }
                for part_name, variant in sorted(variant_parts.items())
            }
            for variant_name, variant_parts in sorted(asset.mesh_variants.items())
        },
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CanonicalSupportGeometry:
    """One simulator-independent support element in a canonical fixture."""

    geometry_id: str
    shape: str
    size_m: tuple[float, float, float]
    pose: tuple[float, float, float, float, float, float, float]
    fixed_to_world: bool = True
    collision_role: str = "support_geometry"
    # Inline canonical meshes keep support assets portable through existing artifacts.
    visual_mesh: ObjectMesh | None = None
    collision_meshes: tuple[ObjectMesh, ...] = ()

    def __post_init__(self) -> None:
        non_empty(self.geometry_id, "canonical support geometry_id")
        if self.shape not in {"box", "plane", "mesh"}:
            raise ValueError("canonical support shape must be box, plane or mesh")
        if self.shape == "mesh" and (self.visual_mesh is None or not self.collision_meshes):
            raise ValueError("mesh environment requires visual and collision meshes")
        size = _numeric_array(self.size_m, "canonical support size_m")
        if size.shape != (3,) or np.any(size < 0.0):
            raise ValueError("canonical support size_m must be three non-negative values")
        if self.shape == "box" and np.any(size <= 0.0):
            raise ValueError("canonical box support size_m must be positive")
        pose = _numeric_array(self.pose, "canonical support pose")
        if pose.shape != (7,) or not np.isclose(np.linalg.norm(pose[3:]), 1.0, atol=1.0e-6):
            raise ValueError("canonical support pose must be xyz-wxyz with a unit quaternion")
        if not self.fixed_to_world:
            raise ValueError("canonical support geometry must be fixed to world")
        if self.collision_role != "support_geometry":
            raise ValueError("canonical support collision_role must be support_geometry")

    def to_mapping(self) -> dict[str, object]:
        return {
            "geometry_id": self.geometry_id,
            "shape": self.shape,
            "size_m": list(self.size_m),
            "pose": list(self.pose),
            "fixed_to_world": self.fixed_to_world,
            "collision_role": self.collision_role,
            **({"visual_mesh": {"vertices": self.visual_mesh.vertices.tolist(),
                                 "faces": self.visual_mesh.faces.tolist()},
                "collision_meshes": [{"vertices": m.vertices.tolist(), "faces": m.faces.tolist()}
                                     for m in self.collision_meshes]}
               if self.visual_mesh is not None else {}),
        }

    @classmethod
    def from_mapping(cls, record):
        value = dict(record)
        value.update(size_m=tuple(value["size_m"]), pose=tuple(value["pose"]))
        if value.get("visual_mesh") is not None:
            value["visual_mesh"] = ObjectMesh(
                **{k: np.asarray(v) for k, v in value["visual_mesh"].items()}
            )
            value["collision_meshes"] = tuple(
                ObjectMesh(**{k: np.asarray(v) for k, v in m.items()})
                for m in value["collision_meshes"]
            )
        return cls(**value)

    def __eq__(self, other):
        if not isinstance(other, CanonicalSupportGeometry):
            return NotImplemented
        # Dataclass equality on mesh arrays otherwise produces ambiguous booleans.
        return self.to_mapping() == other.to_mapping()


@dataclass(frozen=True, slots=True)
class HumanDemo:
    """Minimal method-independent physical-retargeting demonstration."""

    schema_version: str
    dataset_id: str
    demo_id: str
    timestamps: np.ndarray
    source: HumanDemoSource
    provenance: PreprocessingProvenance
    hands: Mapping[str, HandTrajectory]
    objects: Mapping[str, ObjectTrajectory]
    # Optional annotation retained when reading older artifacts; algorithms use geometry.
    hand_object_assignments: Mapping[str, str] = field(default_factory=dict)
    hand_surfaces: Mapping[str, HandSurface] = field(default_factory=dict)
    frame: str = BENCHMARK_WORLD_FRAME
    keypoint_schema: str = HAND_KEYPOINT_SCHEMA
    # Dataset-provided supports; None means the source supplies no support information.
    support_geometries: tuple[CanonicalSupportGeometry, ...] | None = None

    def __post_init__(self) -> None:
        non_empty(self.schema_version, "schema_version")
        dataset_id = non_empty(self.dataset_id, "dataset_id")
        non_empty(self.demo_id, "demo_id")
        if not self.demo_id.startswith(f"{dataset_id}/"):
            raise ValueError("demo_id must start with '<dataset_id>/'")
        if self.frame != BENCHMARK_WORLD_FRAME:
            raise ValueError(f"HumanDemo frame must be {BENCHMARK_WORLD_FRAME!r}")
        if self.keypoint_schema != HAND_KEYPOINT_SCHEMA:
            raise ValueError(f"HumanDemo keypoint_schema must be {HAND_KEYPOINT_SCHEMA!r}")
        if self.support_geometries is not None:
            if any(
                not isinstance(item, CanonicalSupportGeometry) for item in self.support_geometries
            ):
                raise TypeError("support_geometries must contain CanonicalSupportGeometry values")
            ids = [item.geometry_id for item in self.support_geometries]
            if len(ids) != len(set(ids)):
                raise ValueError("support geometry identities must be unique")
        timestamps = _numeric_array(self.timestamps, "timestamps")
        if timestamps.ndim != 1 or timestamps.size < 1:
            raise ValueError("timestamps must be a non-empty vector")
        if np.any(np.diff(timestamps) <= 0.0):
            raise ValueError("timestamps must be strictly increasing")
        if not self.hands or not set(self.hands).issubset({"left", "right"}):
            raise ValueError("hands must contain at least one of 'left' or 'right'")
        if not self.objects:
            raise ValueError("objects must contain at least one manipulated object")
        frame_count = int(timestamps.shape[0])
        for side, hand in self.hands.items():
            hand.validate(frame_count, side)
        for instance_id, trajectory in self.objects.items():
            non_empty(instance_id, "object instance_id")
            trajectory.validate(frame_count, instance_id)
        if not set(self.hand_object_assignments).issubset(self.hands):
            raise ValueError("hand_object_assignments references an absent hand")
        if not set(self.hand_object_assignments.values()).issubset(self.objects):
            raise ValueError("hand_object_assignments references an absent object")
        if not set(self.hand_surfaces).issubset(self.hands):
            raise ValueError("hand_surfaces may only describe hands present in hands")
        for side, surface in self.hand_surfaces.items():
            surface.validate(frame_count, side)
