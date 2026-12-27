"""Map one h2r task package to leanretarget's internal representations.

h2r owns the reference clock, geometry and nominal scene; the ``h2r_io`` loader (package
``h2r-io``) is the only reader and verifier of the sealed packages. Every dataset has the same
layout, so this adapter has no per-dataset branch.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h2r_io
import numpy as np
from scipy.spatial.transform import Rotation

from leanretarget.contracts import (
    HUMAN_DEMO_SCHEMA_VERSION,
    CanonicalSupportGeometry,
    HandSurface,
    HandTrajectory,
    HumanDemo,
    HumanDemoSource,
    ObjectAsset,
    ObjectJoint,
    ObjectMesh,
    ObjectTrajectory,
    PreprocessingProvenance,
    object_asset_fingerprint,
)
from leanretarget.contracts.object_collision import (
    CapsuleCollisionPiece,
    ConvexCollisionPiece,
    ObjectCollisionResourceBinding,
    ObjectConvexDecomposition,
    collision_piece_sort_key,
)
from leanretarget.contracts.object_physics import PartPhysics
from leanretarget.object_kinematics import object_part_world_poses
from leanretarget.postprocess_human_demo.mano_surface import (
    build_mano_surface_topology,
    verified_surface_descriptor,
)
from leanretarget.scene.mano_keypoints import select_mano_fingertips

# h2r joints_m (16 MANO joints, then thumb..little tips) -> MANO21 (wrist, then finger by finger).
MANO21_ORDER = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
BINDING_FORMAT = "leanretarget-h2r-task-v1"


def load_task(path) -> h2r_io.Task:
    """Load and verify one task directory (standalone or inside a suite)."""
    path = Path(path).expanduser()
    if not (path / "task.json").is_file():
        raise ValueError(f"{path} is not an h2r task directory (no task.json)")
    return h2r_io.load_task(path)


def _mesh(demo: h2r_io.Demo, name: str) -> ObjectMesh:
    import trimesh

    mesh = trimesh.load_mesh(demo.path / name, process=False, skip_materials=True)
    return ObjectMesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces))


def _part_physics(demo: h2r_io.Demo, part: str) -> PartPhysics:
    return PartPhysics(
        **{key: demo.scene["parts"][part][key] for key in ("mass_kg", "com_m", "inertia_kg_m2")}
    )


def _import_objects(demo: h2r_io.Demo):
    """Import every interaction object as a tree with its source mesh frames and passive hinges."""
    objects, assets = {}, {}
    for object_id, item in demo.objects.items():
        joints = []
        for joint in item.joints:
            spec = joint.spec
            if spec["type"] != "hinge" or spec.get("actuated", False):
                raise ValueError("Expected a passive interaction hinge")
            pivot = np.asarray(spec["origin_m"], dtype=float)
            rest_quat = np.asarray(spec["rest_quat_wxyz"], dtype=float)
            origin = np.asarray(spec["rest_pos_m"], dtype=float) + Rotation.from_quat(
                rest_quat, scalar_first=True
            ).apply(pivot)
            joints.append(
                ObjectJoint(
                    name=joint.name,
                    parent=joint.parent,
                    child=joint.child,
                    joint_type="revolute",
                    axis=tuple(float(x) for x in spec["axis"]),
                    origin_pose=(*origin, *rest_quat),
                    child_pose=(*(-pivot), 1.0, 0.0, 0.0, 0.0),
                    limits=tuple(float(x) for x in spec["limits_rad"]),
                    damping=spec["damping"],
                    friction=spec["friction"],
                )
            )
        asset = ObjectAsset(
            asset_id=object_id,
            root_part=item.root_part,
            # By name, as in the saved asset: its fingerprint depends on the order.
            parts={
                part: _mesh(demo, demo.scene["resources"][part]["visual"])
                for part in sorted(item.parts)
            },
            joints=tuple(joints),
        )
        root_pose = np.concatenate(demo.part_pose(item.root_part), axis=1)
        if not item.root_joint and not np.allclose(root_pose, root_pose[0], rtol=0, atol=1e-9):
            raise ValueError(f"Fixed root of {object_id} moves in the reference")
        by_name = {joint.name: joint.position_rad for joint in item.joints}
        trajectory = ObjectTrajectory(
            asset_id=object_id,
            root_pose=root_pose,
            joint_names=asset.joint_names,
            q=np.column_stack([by_name[name] for name in asset.joint_names])
            if joints
            else np.empty((len(demo.time_s), 0)),
            physical_properties={part: _part_physics(demo, part) for part in asset.parts},
        )
        for part, actual in object_part_world_poses(asset, trajectory).items():
            position, rotation = demo.part_pose(part)
            distance = np.linalg.norm(actual[:, :3] - position, axis=-1)
            dot = np.abs(np.sum(actual[:, 3:] * rotation, axis=-1))
            angle = 2 * np.arccos(np.clip(dot, 0, 1))
            if np.any(distance > 0.01) or np.any(angle > np.deg2rad(1)):
                raise ValueError(f"h2r hinge FK disagrees with source part {part}")
        objects[object_id], assets[object_id] = trajectory, asset
    return objects, assets


def import_human_demo(
    task: h2r_io.Task, *, fingertip_keypoints: str = "native", task_path: str | None = None
) -> tuple[HumanDemo, dict[str, ObjectAsset]]:
    """Map the task's hands, objects and environment; add the method's wrist cap.

    ``task_path`` records the task location as given (e.g. relative); defaults to the
    resolved path.
    """
    demo = task.demo
    objects, assets = _import_objects(demo)
    models = {entry["name"]: entry["sha256"] for entry in demo.reference["mano"]["assets"]}
    hands, surfaces = {}, {}
    for side, hand in demo.hands.items():
        points = select_mano_fingertips(
            hand.joints_m[:, MANO21_ORDER], hand.vertices_m, side, fingertip_keypoints
        )
        # h2r-mano-v1: mano_quat[:, 0] is the wrist rotation in the benchmark world frame.
        hands[side] = HandTrajectory(
            wrist_pose=np.concatenate((points[:, 0], hand.mano_quat[:, 0]), axis=1),
            keypoints=points,
        )
        topology = build_mano_surface_topology(hand.faces, side, close_wrist_topology=True)
        surfaces[side] = HandSurface(
            vertices=hand.vertices_m,
            faces=topology.faces,
            **verified_surface_descriptor(
                topology,
                producer="h2r_input_wrist_cap",
                producer_version="1",
                source_model_sha256=models[f"MANO_{side.upper()}.pkl"],
            ),
        )
    supports = tuple(
        CanonicalSupportGeometry(
            geometry_id=f"h2r_{name}",
            shape=value["shape"],
            size_m=tuple(value.get("size_m", (0.0, 0.0, 0.0))),
            pose=(*value["pos_m"], *value["quat_wxyz"]),
            **(
                {
                    "visual_mesh": _mesh(demo, value["resources"]["visual"]),
                    "collision_meshes": tuple(
                        _mesh(demo, f) for f in value["resources"]["collision"]
                    ),
                }
                if value["shape"] == "mesh"
                else {}
            ),
        )
        # The table comes first; the remaining fixed supports keep their sealed order.
        for name, value in sorted(demo.environment.items(), key=lambda item: item[0] != "table")
    )
    binding = {
        "format": BINDING_FORMAT,
        "task_path": task_path or str(task.path),
        "task_id": task.task_id,
        "demo_id": demo.demo_id,
        "robot_id": task.robot.robot_id,
        "robot_name": task.robot.name,
        "hand_sides": list(task.hand_sides),
        "reference_hz": demo.reference_hz,
        "scoring_parts": list(demo.scoring_parts),
    }
    human = HumanDemo(
        schema_version=HUMAN_DEMO_SCHEMA_VERSION,
        dataset_id=demo.dataset,
        demo_id=f"{demo.dataset}/{demo.profile}/h2r-{demo.demo_id}",
        timestamps=demo.time_s,
        source=HumanDemoSource(dataset=demo.dataset, sequence_id=demo.profile),
        provenance=PreprocessingProvenance(
            preprocessor="h2r_task_import",
            preprocessor_version="2",
            configuration={"h2r": binding, "fingertip_keypoints": fingertip_keypoints},
            operations=("import_h2r_task", "reorder_mano21", "append_wrist_cap"),
        ),
        hands=hands,
        objects=objects,
        hand_surfaces=surfaces,
        support_geometries=supports,
    )
    return human, assets


def h2r_binding(demo: HumanDemo) -> dict:
    """The task binding saved at import."""
    binding = demo.provenance.configuration.get("h2r")
    if not isinstance(binding, dict) or binding.get("format") != BINDING_FORMAT:
        raise ValueError(
            "Input was not imported from an h2r task; run "
            "leanretarget import --task <task directory> and regenerate the downstream artifacts"
        )
    return binding


def load_bound_task(demo: HumanDemo) -> h2r_io.Task:
    """Load the task an imported demo came from; it must still be the task that was imported."""
    binding = h2r_binding(demo)
    task = load_task(binding["task_path"])
    if task.task_id != binding["task_id"]:
        raise ValueError(f"The h2r task at {binding['task_path']} changed since it was imported")
    return task


def validate_task_robot(demo, robot_asset, reference=None):
    """Require the robot to carry the task hands, the features to cover exactly them, and the
    reference to cover the whole robot (a hand the task does not use stays in it, parked)."""
    sides = set(h2r_binding(demo)["hand_sides"])
    actual = {component.hand_side for component in robot_asset.components.values()}
    if not sides <= actual:
        raise ValueError(
            f"Robot hands {sorted(actual)} must include the task hands {sorted(sides)}"
        )
    if set(demo.hands) != sides:
        raise ValueError("Human features must cover exactly the task hands")
    if reference is not None and set(reference.components) != set(robot_asset.components):
        raise ValueError("Kinematic reference must cover the complete task robot")


def import_object_resources(
    demo: h2r_io.Demo, assets: dict[str, ObjectAsset]
) -> dict[str, ObjectCollisionResourceBinding]:
    """Map the sealed collision pieces of every object without regenerating geometry."""
    return {name: _import_object_resource(demo, name, asset) for name, asset in assets.items()}


def _import_object_resource(demo, object_id, asset):
    scene = demo.scene
    pieces = []
    primitives = {}
    for part in asset.parts:
        source = scene["resources"][part]
        if "collision_primitive" in source:
            primitive = source["collision_primitive"]
            if primitive["type"] != "capsule" or source["collision"]:
                raise ValueError("h2r capsule must replace the part's collision meshes")
            pieces.append(
                CapsuleCollisionPiece(
                    name=f"h2r_{part}_capsule",
                    object_part=part,
                    radius_m=primitive["radius_m"],
                    half_length_m=primitive["half_length_m"],
                    pos_m=primitive["pos_m"],
                    quat_wxyz=primitive["quat_wxyz"],
                )
            )
            primitives[part] = primitive
        else:
            pieces.extend(
                ConvexCollisionPiece(
                    name=f"h2r_{part}_{i}", object_part=part, mesh=_mesh(demo, name)
                )
                for i, name in enumerate(source["collision"])
            )
    pieces = tuple(sorted(pieces, key=collision_piece_sort_key))
    provenance = dict(
        object_asset_id=asset.asset_id,
        object_asset_fingerprint=object_asset_fingerprint(asset),
        recipe_id=scene["settings"]["collision"]["recipe"],
        source_mesh_variant="canonical",
        generator="h2r_preprocess",
        generator_version="1",
        frame="object_part_local",
        unit="m",
        configuration={
            "demo_id": demo.demo_id,
            "collision": scene["settings"]["collision"],
            **({"collision_primitives": primitives} if primitives else {}),
        },
    )

    # Match the existing resource's JSON identity rules, without regenerating geometry.
    def digest(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()

    derivation = digest(provenance)
    fingerprint = digest(
        {
            "derivation_fingerprint": derivation,
            "pieces": [p.to_mapping() for p in pieces],
        }
    )
    resource = ObjectConvexDecomposition(
        **provenance,
        pieces=pieces,
        derivation_fingerprint=derivation,
        resource_fingerprint=fingerprint,
    )
    return ObjectCollisionResourceBinding(
        object_instance_id=object_id,
        object_asset_fingerprint=provenance["object_asset_fingerprint"],
        resource_fingerprint=fingerprint,
        resource=resource,
    )
