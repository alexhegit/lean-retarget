"""Plan offline robot actions while object parts follow the kinematic reference."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

import leanretarget.action_retarget as action_retarget
from leanretarget.artifacts.action_retarget import ActionRetargetArtifactWriter
from leanretarget.artifacts.robot_kinematic_reference import load_robot_kinematic_reference_artifact
from leanretarget.commands.artifact_inputs import prepare_artifact_inputs
from leanretarget.commands.base import CommandResult
from leanretarget.contracts.action_retarget import ActionRetargetProduct
from leanretarget.fields import is_demo_velocity
from leanretarget.kinematic_retarget.robot_assets import bind_joint_scale, resolve_dof_scales
from leanretarget.scene.articulated_scene import materialize_articulated_scene


def action_normalization(config, reference, use="action_retarget_acceleration"):
    """The current robot config's scale ``use`` for the reference.

    ``action_retarget_acceleration`` pairs with ``control_acceleration_weight``,
    ``action_retarget_position`` with ``joint_position_weight`` and ``action_retarget_velocity``
    with ``joint_velocity_weight``; the weights are read at run time, so a scale saved in an
    older kinematic reference is ignored.
    """
    if OmegaConf.select(config, "robot") is None:
        raise ValueError(
            "leanretarget action requires a top-level robot selection; set robot=<robot ID>"
        )
    return bind_joint_scale(
        OmegaConf.to_container(config.robot, resolve=True),
        use,
        reference.robot_id,
        reference.components,
    )


def action_scales(config, normalization, reference, source):
    """Per-joint control-target scales the action stage smooths with.

    The planner validates the scales again. Without smoothing the normalization
    is still validated against the robot, but no scale is attached to the problem.
    """
    smoothing = (
        OmegaConf.select(config, "action.method.control_acceleration_weight", default=0)
        > 0
    )
    groups = source.bundle.scene_representation.semantics["joint_groups"]
    resolved = resolve_dof_scales(
        normalization,
        reference.components,
        source.action_joint_names if smoothing else (),
        source.action_units if smoothing else (),
        arm_joints={joint for group in groups.values() for joint in group["arm"]},
    )
    return np.asarray(resolved) if smoothing else None


def tracking_scales(normalization, reference, source):
    """Per-DOF tracking scales (``action_retarget_position`` or ``_velocity``), fingers = 1.0."""
    groups = source.bundle.scene_representation.semantics["joint_groups"]
    return np.asarray(resolve_dof_scales(
        normalization,
        reference.components,
        source.action_joint_names,
        source.action_units,
        arm_joints={joint for group in groups.values() for joint in group["arm"]},
    ))


class ActionCommand:
    name = "action"

    def run(self, config):
        root = Path(config.artifact.root)
        inputs = prepare_artifact_inputs(
            root,
            {"artifact_input.path": Path(config.artifact_input.path)},
            config.artifact_input.store_mismatch_policy,
        )
        loaded = load_robot_kinematic_reference_artifact(inputs["artifact_input.path"])
        normalization = action_normalization(config, loaded.reference)
        tracking = action_normalization(config, loaded.reference, "action_retarget_position")
        velocity = action_normalization(config, loaded.reference, "action_retarget_velocity")
        output = Path(HydraConfig.get().runtime.output_dir)
        settings = config.action
        source = materialize_articulated_scene(
            loaded.path,
            output / "action_scene/scene.xml",
            scene_physics=OmegaConf.to_container(config.scene_physics, resolve=True),
            simulator="mujoco",
            control_dt_s=settings.control_dt_s,
            sim_dt_s=settings.sim_dt_s,
            demo_initial_velocity=is_demo_velocity(config.initial_velocity),
            loaded_reference=loaded,
        )
        requested = len(source.control_steps)
        count = requested
        if settings.max_control_ticks is not None:
            limit = settings.max_control_ticks
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError("action.max_control_ticks must be a positive integer or null")
            count = min(count, limit)
        source = replace(
            source,
            qpos_ref=source.qpos_ref[: count + 1],
            qvel_ref=source.qvel_ref[: count + 1],
            ctrl_ref=source.ctrl_ref[: count + 1],
            control_steps=source.control_steps[:count],
        )
        problem = action_retarget.materialize_action_problem(
            source,
            joint_position_scales=action_scales(config, normalization, loaded.reference, source),
            tracking_scales=tracking_scales(tracking, loaded.reference, source),
            velocity_scales=tracking_scales(velocity, loaded.reference, source),
        )
        run = action_retarget.execute(problem, settings.method)
        result, nominal = run.result, run.nominal
        arrays = dict(
            state_timestamps=result.timestamps,
            control_timestamps=result.timestamps[:-1],
            controls=result.controls,
            # One entry per robot joint; a pose joint's control is its seven-column pose target.
            action_names=np.asarray(source.action_names),
            action_units=np.asarray(source.action_units),
            action_ranges=source.action_ranges,
            control_mode=problem.control_mode,
            control_interpolation=np.asarray("zero_order_hold"),
            control_dt_s=np.asarray(settings.control_dt_s),
            sim_dt_s=np.asarray(settings.sim_dt_s),
            qpos=result.qpos,
            qvel=result.qvel,
            nominal_controls=nominal.controls,
            nominal_qpos=nominal.qpos,
            nominal_qvel=nominal.qvel,
            robot_joint_names=np.asarray(
                [problem.model.joint(i).name for i in range(problem.model.njnt)]
            ),
            object_part_names=np.asarray(problem.part_names),
            object_part_pose=problem.part_pose,
            object_timestamps=problem.timestamps[0]
            + np.arange(len(problem.part_pose)) * settings.sim_dt_s,
        )
        diagnostics = {
            "normalization": normalization,
            "tracking_normalization": tracking,
            "velocity_normalization": velocity,
            "physical_parameters": source.scene_metadata["physical_parameters"],
            "method": settings.method.name,
            "options": run.options,
            "engine": "mujoco",
            "object_motion": "prescribed_mocap",
            "collision_enabled": False,
            "scene_robot_asset_fingerprint": source.bundle.robot_asset.asset_fingerprint,
            "requested_controls": requested,
            "completed_controls": count,
            "complete_reference": count == requested,
            "nominal": nominal.diagnostics,
            "optimized": result.diagnostics,
            "replay_qpos_max_abs_error": run.replay_qpos_max_abs_error,
            "replay_qvel_max_abs_error": run.replay_qvel_max_abs_error,
        }
        arrays.update(action_retarget.reference_arrays(source.bundle, count + 1))
        manifest = json.loads((loaded.path / "manifest.json").read_text())
        product = ActionRetargetProduct(
            source_reference_id=loaded.reference.reference_id,
            source_artifact_fingerprint=manifest["artifact_fingerprint"],
            robot_id=loaded.reference.robot_id,
            robot_asset_fingerprint=loaded.reference.robot_asset_fingerprint,
            arrays=arrays,
            configuration=_portable_configuration(config),
            diagnostics=diagnostics,
            schema_version="2",
        )
        path = ActionRetargetArtifactWriter(root).write(
            product,
            loaded.path,
            scene_directory=problem.scene_xml.parent,
            loaded_source=loaded,
        )
        return CommandResult(self.name, artifacts=(path,), metadata=diagnostics)


def _portable_configuration(config):
    """Drop machine-local I/O paths; the parent is identified by its fingerprint."""
    configuration = OmegaConf.to_container(config, resolve=True)
    configuration.pop("artifact", None)
    configuration.get("artifact_input", {}).pop("path", None)
    return configuration
