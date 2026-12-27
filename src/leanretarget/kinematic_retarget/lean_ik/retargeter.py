"""Lean IK with a shared GPU mesh objective and trajectory solver."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from leanretarget.contracts import (
    HAND_KEYPOINT_NAMES,
    KinematicComponentDiagnostics,
    KinematicRetargetingProvenance,
    RobotComponentTrajectory,
    RobotKinematicReference,
    object_asset_fingerprint,
)
from leanretarget.kinematic_retarget.base import (
    KinematicRetargeterRequirements,
    KinematicRetargetingRequest,
)
from leanretarget.runtime.temporal import build_temporal_resample_plan, linear_resample
from leanretarget.tabletop import resolve_table

from .config import LeanIkConfig
from .inputs import (
    ComponentInput,
    ObjectInput,
    apply_wrist_offset,
    component_array_key,
    parking_positions,
    quaternion_distance_rad,
    resample_object,
    resample_pose,
    scalar_joint_positions,
    select_components,
    timestamp_derivative,
    tracking_frames,
    validate_solver_output,
)


class LeanIkRetargeter:
    """Solve the hands of a task on the GPU in its robot's MJCF scene."""

    name = "lean_ik"
    version = "4"  # 4: every robot is solved in its task MJCF
    requirements = KinematicRetargeterRequirements(
        hand_keypoint_schema="mano21",
        minimum_landmark_count=21,
        requires_collision_geometry=True,
    )

    def __init__(self, config: LeanIkConfig) -> None:
        self.config = config

    def retarget(self, request: KinematicRetargetingRequest) -> RobotKinematicReference:
        """Solve the hands the task uses; the reference keeps every other hand at its parking
        pose, with no diagnostics (the task's ``hand_sides`` tells which hands take part)."""
        reference = self._solve_task_hands(request)
        idle = {
            name: component for name, component in request.robot_asset.components.items()
            if name not in reference.components
        }
        if not idle:
            return reference
        frames = len(reference.timestamps)
        components = dict(reference.components)
        for name, component in idle.items():
            q = np.tile(parking_positions(request.robot_asset, component), (frames, 1))
            components[name] = RobotComponentTrajectory(
                joint_names=component.joint_names,
                joint_units=component.joint_units,
                q=q,
                dq=timestamp_derivative(q, reference.timestamps, component.joint_units),
                validity=np.ones(frames, dtype=np.bool_),
            )
        return replace(reference, components=components)

    def _solve_task_hands(self, request: KinematicRetargetingRequest) -> RobotKinematicReference:
        """Retarget the provided source interval onto the configured target clock."""
        demo = request.demo.demo
        component_names = select_components(
            request.robot_asset.components, demo.hands, self.config.component_names
        )
        representation, entry = self._model_entry(request.robot_asset)
        entry_id = entry.entry_id
        fingertip_profile = representation.semantics.get("human_fingertip_keypoints")
        if fingertip_profile is not None and demo.provenance.configuration.get(
            "fingertip_keypoints", "native"
        ) != fingertip_profile:
            raise ValueError(
                "Human and robot fingertip definitions differ; reimport the h2r task with "
                f"import.fingertip_keypoints={fingertip_profile} and regenerate downstream inputs"
            )
        component_inputs: list[ComponentInput] = []
        for component_name in component_names:
            component = request.robot_asset.components[component_name]
            hand_side = component.hand_side
            if hand_side not in demo.hands:
                raise ValueError(
                    f"selected robot component {component_name!r} requires absent demo hand "
                    f"{hand_side!r}"
                )
        if not demo.objects:
            raise ValueError(f"{self.name} requires at least one object")
        object_ids = sorted(demo.objects)
        object_inputs: list[ObjectInput] = []
        for object_id in object_ids:
            asset = request.object_assets[demo.objects[object_id].asset_id]
            collision_resource = request.object_collision_resources.get(object_id)
            if collision_resource is None:
                raise ValueError(
                    f"lean_ik requires an object collision resource for {object_id!r}"
                )
            object_inputs.append(ObjectInput(
                object_id, asset, collision_resource, demo.objects[object_id],
            ))

        source_timestamps = np.asarray(demo.timestamps, dtype=np.float64)
        plan = (
            build_temporal_resample_plan(source_timestamps, self.config.target_fps)
            if self.config.interpolate_input else None
        )
        timestamps = plan.target_timestamps if plan is not None else source_timestamps.copy()
        objects = {
            instance_id: (
                resample_object(trajectory, plan) if plan is not None else trajectory
            )
            for instance_id, trajectory in demo.objects.items()
        }
        object_inputs = [
            replace(item, trajectory=objects[item.instance_id]) for item in object_inputs
        ]
        for component_name in component_names:
            component = request.robot_asset.components[component_name]
            frames, wrist_tracking = tracking_frames(representation.semantics, component_name)
            hand = demo.hands[component.hand_side]
            wrist_pose = np.asarray(hand.wrist_pose)
            hand_keypoints = np.asarray(hand.keypoints)
            if plan is not None:
                wrist_pose = resample_pose(wrist_pose, plan)
                hand_keypoints = linear_resample(hand_keypoints, plan)
            component_inputs.append(
                ComponentInput(
                    component_name=component_name,
                    hand_side=component.hand_side,
                    component=component,
                    tracking_frames=frames,
                    wrist_tracking=wrist_tracking,
                    hand_keypoints=hand_keypoints,
                    target_wrist_pose=apply_wrist_offset(wrist_pose, component),
                    validity=(
                        hand.validity[plan.lower_indices] & hand.validity[plan.upper_indices]
                        if plan is not None and hand.validity is not None else hand.validity
                    ),
                )
            )
        if self.config.table["table_height_m"] is not None:
            raise ValueError("Table height is owned by the h2r task")
        table = resolve_table(request.demo.table)
        resolved_table = {"enabled": self.config.table["enabled"], **table.to_mapping()}
        arrays, solver_metadata = self._solve_inputs(
            request, entry, tuple(component_inputs), tuple(object_inputs), resolved_table
        )
        validate_solver_output(
            arrays,
            frame_count=int(timestamps.size),
            component_inputs=tuple(component_inputs),
        )
        success = np.asarray(arrays["solver_success"], dtype=np.bool_)
        configuration = self._configuration(
            request=request,
            representation=representation,
            representation_entry=entry,
            entry_id=entry_id,
            component_inputs=tuple(component_inputs),
            object_inputs=tuple(object_inputs),
            source_timestamps=source_timestamps,
            target_timestamps=timestamps,
            solver_metadata=solver_metadata,
            arrays=arrays,
        )
        configuration["table"] = resolved_table
        digest = hashlib.sha256(
            json.dumps(
                {
                    "source": request.source_artifact_fingerprint,
                    "robot": request.robot_asset.asset_fingerprint,
                    "configuration": configuration,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return RobotKinematicReference(
            schema_version="2",
            reference_id=(
                f"{request.demo.postprocessed_demo_id}::{self.name}::"
                f"{request.robot_asset.robot_id}::{digest[:16]}"
            ),
            source_postprocessed_demo_id=request.demo.postprocessed_demo_id,
            source_artifact_fingerprint=request.source_artifact_fingerprint,
            timestamps=np.ascontiguousarray(timestamps),
            robot_id=request.robot_asset.robot_id,
            robot_asset_fingerprint=request.robot_asset.asset_fingerprint,
            robot_representation_id=representation.representation_id,
            robot_representation_fingerprint=(representation.representation_fingerprint),
            components={
                item.component_name: RobotComponentTrajectory(
                    joint_names=item.component.joint_names,
                    joint_units=item.component.joint_units,
                    q=np.ascontiguousarray(
                        arrays[component_array_key(item.component_name, "robot_joints")],
                        dtype=np.float64,
                    ),
                    dq=timestamp_derivative(
                        np.asarray(
                            arrays[component_array_key(item.component_name, "robot_joints")],
                            dtype=np.float64,
                        ),
                        timestamps,
                        item.component.joint_units,
                    ),
                    validity=success & arrays.get(
                        component_array_key(item.component_name, "validity"), True
                    ),
                )
                for item in component_inputs
            },
            objects=objects,
            diagnostics={
                item.component_name: KinematicComponentDiagnostics(
                    landmark_names=HAND_KEYPOINT_NAMES,
                    wrist_position_error_m=np.linalg.norm(
                        np.asarray(
                            arrays[component_array_key(item.component_name, "robot_wrist_pose")],
                            dtype=np.float64,
                        )[:, :3]
                        - item.target_wrist_pose[:, :3],
                        axis=1,
                    ),
                    wrist_orientation_error_rad=quaternion_distance_rad(
                        np.asarray(
                            arrays[component_array_key(item.component_name, "robot_wrist_pose")],
                            dtype=np.float64,
                        )[:, 3:],
                        item.target_wrist_pose[:, 3:],
                    ),
                    landmark_position_error_m=np.ascontiguousarray(
                        np.linalg.norm(
                            np.asarray(
                                arrays[
                                    component_array_key(item.component_name, "robot_keypoints")
                                ],
                                dtype=np.float64,
                            )
                            - item.hand_keypoints,
                            axis=2,
                        )
                    ),
                    joint_limit_margin=np.ascontiguousarray(
                        np.minimum(
                            scalar_joint_positions(
                                arrays[component_array_key(item.component_name, "robot_joints")],
                                item.component.joint_units,
                            )
                            - np.asarray(
                                arrays[
                                    component_array_key(item.component_name, "joint_lower_limits")
                                ],
                                dtype=np.float64,
                            ),
                            np.asarray(
                                arrays[
                                    component_array_key(item.component_name, "joint_upper_limits")
                                ],
                                dtype=np.float64,
                            )
                            - scalar_joint_positions(
                                arrays[component_array_key(item.component_name, "robot_joints")],
                                item.component.joint_units,
                            ),
                        )
                    ),
                    solver_success=success.copy(),
                )
                for item in component_inputs
            },
            provenance=KinematicRetargetingProvenance(
                retargeter=self.name,
                retargeter_version=self.version,
                configuration=configuration,
                operations=(
                    (
                        "complete_interval_endpoint_preserving_temporal_resample"
                        if self.config.interpolate_input else "preserve_source_temporal_samples"
                    ),
                    "gpu_mesh_scene_construction",
                    "normalized_geometry_node_budget",
                    "per_finger_normalized_geometry_terms",
                    "mano21_hand_difference_absolute_position_mesh_distance_sqp",
                    "robot_self_and_robot_object_non_penetration",
                    "cuda_mesh_sqp",
                ),
            ),
        )

    def _model_entry(self, asset):
        rep = asset.resolve_representation("mjcf", consumer="kinematic", format_family="mjcf")
        entry = (
            None
            if self.config.representation_entry == "auto"
            else self.config.representation_entry
        )
        return rep, rep.resolve_entry(entry)

    def _solve_inputs(self, request, entry, component_inputs, object_inputs, table):
        """Solve in the task MJCF: a placed whole body, or hands on virtual wrists."""
        from . import scene

        whole_body = request.robot_asset.robot_id == "sharpa_d01w"
        solve = scene.solve_whole_body if whole_body else scene.solve_virtual_wrists
        return solve(self.config, request, component_inputs, object_inputs, table)

    def _configuration(
        self,
        *,
        request: KinematicRetargetingRequest,
        representation: Any,
        representation_entry: Any,
        entry_id: str,
        component_inputs: tuple[ComponentInput, ...],
        object_inputs: tuple[ObjectInput, ...],
        source_timestamps: np.ndarray,
        target_timestamps: np.ndarray,
        solver_metadata: Mapping[str, object],
        arrays: Mapping[str, np.ndarray],
    ) -> dict[str, object]:
        """Build path-free method identity and compact solver diagnostics."""
        source_fps = (
            1.0 / float(np.diff(source_timestamps).mean())
            if source_timestamps.size > 1
            else (self.config.target_fps if self.config.interpolate_input else None)
        )
        configuration = {
            "options": asdict(self.config),
            "temporal": {
                "source_fps": source_fps,
                "target_fps": (
                    self.config.target_fps if self.config.interpolate_input else source_fps
                ),
                "source_frame_count": int(source_timestamps.size),
                "target_frame_count": int(target_timestamps.size),
                "timestamp_grid": (
                    "uniform_target_fps_with_exact_source_endpoint"
                    if self.config.interpolate_input else "source_timestamps"
                ),
                "resampling": (
                    "linear_euclidean_shortest_path_quaternion_slerp"
                    if self.config.interpolate_input else "none"
                ),
                "solver_input_clock": (
                    "target_fps" if self.config.interpolate_input else "source_timestamps"
                ),
            },
            "robot_configuration": dict(request.robot_asset.configuration),
            "robot_representation": representation.identity_mapping(),
            "robot_representation_entry": representation_entry.identity_mapping(),
            "robot_representation_entry_id": entry_id,
            "robot_components": {
                item.component_name: {
                    "hand_side": item.hand_side,
                    "joint_names": list(item.component.joint_names),
                }
                for item in component_inputs
            },
            "objects": {
                item.instance_id: {
                    "asset_fingerprint": object_asset_fingerprint(item.asset),
                    "collision_resource_fingerprint": item.collision_resource.resource_fingerprint,
                }
                for item in object_inputs
            },
            "object_order": [item.instance_id for item in object_inputs],
            "wrist_initialization": ("component_offset_then_representation_wrist_pose"),
            "arm_initialization": solver_metadata["arm_initialization"],
            "solver": {
                "name": self.config.solver,
                "algorithm": (
                    "cuda_mesh_geometry_joint_sqp"
                    if self.config.joint_optimization["enabled"]
                    else "cuda_mesh_geometry_sqp"
                ),
                "joint_limits": True,
                "robot_self_collision": True,
                "left_right_collision_coupling": len(component_inputs) == 2,
                "robot_object_collision": True,
                "non_penetration": True,
                "penetration_tolerance_m": self.config.penetration_tolerance_m,
                "collision_detection_threshold_m": (self.config.collision_detection_threshold_m),
                "first_frame_iterations": self.config.first_frame_iterations,
                "later_frame_iterations": self.config.later_frame_iterations,
                "warm_start": "sequential",
                "cost_weights": self.config.cost_weights,
                "joint_optimization": self.config.joint_optimization,
            },
            "geometry_tracking": solver_metadata["geometry_tracking"],
            "gpu": solver_metadata["gpu"],
            "runtime": solver_metadata["runtime"],
            "robot_model_adapter": solver_metadata["robot_model_adapter"],
            "seed": request.seed,
            "solver_diagnostics": {
                "frame_count": int(target_timestamps.size),
                "maximum_iterations": int(np.max(np.asarray(arrays["solver_iterations"]))),
                "minimum_signed_distance_m": float(
                    np.min(np.asarray(arrays["minimum_signed_distance_m"]))
                ),
                "maximum_constraint_violation": float(
                    np.max(np.asarray(arrays["maximum_constraint_violation"]))
                ),
            },
        }
        if "placement" in solver_metadata:
            configuration["solver"]["torso_posture_weight"] = (
                self.config.posture_weights.get("body", 0.0)
            )
            configuration["solver"]["lock_torso"] = self.config.lock_torso
            configuration["placement"] = solver_metadata["placement"]
        if "native_minimum" in solver_metadata:
            configuration["minimum_robot_contact_distance_m"] = solver_metadata["native_minimum"]
        return configuration
