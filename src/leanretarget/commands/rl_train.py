"""Command for the RL training of a controller."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import cast

from omegaconf import DictConfig, OmegaConf

from leanretarget.artifacts import (
    PhysicsRetargetArtifactWriter,
    load_robot_kinematic_reference_artifact,
)
from leanretarget.commands.artifact_inputs import prepare_artifact_inputs
from leanretarget.commands.base import CommandResult, plain_mapping, section
from leanretarget.contracts import (
    PhysicsRetargetProduct,
    RobotAssetSpec,
)
from leanretarget.fields import integer, string_mapping, text
from leanretarget.kinematic_retarget import build_configured_robot_asset
from leanretarget.kinematic_retarget.robot_assets import bind_joint_scale
from leanretarget.physics_retarget import ManagedPhysicsRetargetRequest
from leanretarget.physics_retarget.rl_tracking import SUPPORTED_ROBOTS, RLTracking
from leanretarget.physics_retarget.tracking.method_options import options_from_settings


class RlTrainCommand:
    """Train a controller from an action artifact or a kinematic reference."""

    name = "rl_train"

    def run(self, config: DictConfig) -> CommandResult:
        """Train and keep the controller as a physics-retarget artifact."""
        robot_id = OmegaConf.select(config, "robot.name")
        if robot_id is not None and robot_id not in SUPPORTED_ROBOTS:
            raise ValueError(
                f"robot {robot_id!r} cannot be trained; choose one of {', '.join(SUPPORTED_ROBOTS)}"
            )
        artifact_input = section(config, "artifact_input")
        artifact_config = section(config, "artifact")
        artifact_root = Path(text(artifact_config.get("root"), "artifact.root")).expanduser()
        prepared_inputs = prepare_artifact_inputs(
            artifact_root,
            {
                "artifact_input.path": Path(
                    text(artifact_input.get("path"), "artifact_input.path")
                ).expanduser(),
            },
            artifact_input.get("store_mismatch_policy", "copy"),
            allow_unmarked_manifest=True,
        )
        source_path = prepared_inputs["artifact_input.path"]
        assert source_path is not None
        from leanretarget.artifacts.action_retarget import load_action_retarget_artifact

        input_dir = source_path.parent if source_path.is_file() else source_path
        input_manifest = json.loads((input_dir / "manifest.json").read_text())
        action = None
        if input_manifest.get("artifact_type") == "leanretarget.action_retarget":
            action = load_action_retarget_artifact(source_path)
            loaded = action.source
        else:
            loaded = load_robot_kinematic_reference_artifact(source_path)
        source_fingerprint = _manifest_fingerprint(loaded.path)
        robot_configuration = string_mapping(
            loaded.reference.provenance.configuration.get("robot_configuration"),
            "reference provenance robot_configuration",
        )
        robot_asset = build_configured_robot_asset(robot_configuration)
        robot_asset = _bind_rl_normalization(config, robot_asset, loaded.reference.robot_id)
        options, simulator = options_from_settings(
            plain_mapping(config.get("rl_train"), "rl_train")
        )
        method = RLTracking.from_mapping(options)
        seed = integer(config.get("seed"), "config.seed")
        composed = OmegaConf.to_container(config, resolve=True)
        if not isinstance(composed, Mapping):
            raise TypeError("composed Hydra configuration must be a mapping")
        product: PhysicsRetargetProduct = method.retarget_managed(
            ManagedPhysicsRetargetRequest(
                source=loaded,
                action_reference=action,
                source_artifact_fingerprint=source_fingerprint,
                robot_asset=robot_asset,
                seed=seed,
                configuration=cast(Mapping[str, object], composed),
                backend_configuration=simulator,
                prerequisite_validation_snapshot={
                    "method_owned": {
                        "method": method.name,
                        "status": "not_required",
                        "reason": "native_scene_recipe",
                    }
                },
            )
        )
        try:
            output_path = PhysicsRetargetArtifactWriter(artifact_root).write(
                product,
                loaded.path,
                action_artifact_path=None if action is None else action.path,
            )
        finally:
            method.release_execution_result()
        return CommandResult(
            self.name,
            artifacts=(output_path,),
            metadata={
                "reference_id": loaded.reference.reference_id,
                "physics_retarget": method.name,
                "simulator": simulator["sim_backend"],
                "controller_type": product.controller.controller_type,
                "robot": loaded.reference.robot_id,
                "source_artifact": str(loaded.path),
                "product_id": product.product_id,
            },
        )


def _bind_rl_normalization(
    config: DictConfig, robot_asset: RobotAssetSpec, robot_id: str
) -> RobotAssetSpec:
    """Copy the reference robot with today's RL target-acceleration scale.

    The physical asset still comes from the kinematic reference; the saved action
    scale of the reference or its action cache is not reused for RL training.
    """
    robot = OmegaConf.select(config, "robot")
    if not isinstance(robot, DictConfig):
        raise ValueError("RL training requires a top-level robot selection; set robot=<robot ID>")
    normalization = bind_joint_scale(
        cast(Mapping[str, object], OmegaConf.to_container(robot, resolve=True)),
        "rl_target_acceleration",
        robot_id,
        robot_asset.components,
    )
    return replace(
        robot_asset,
        configuration={**deepcopy(robot_asset.configuration), "normalization": normalization},
    )


def _manifest_fingerprint(path: Path) -> str:
    """Read the verified reference artifact fingerprint.

    Args:
        path: Verified robot-reference artifact directory.

    Returns:
        Artifact fingerprint from its manifest.
    """
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise TypeError("reference manifest must be a mapping")
    return text(manifest.get("artifact_fingerprint"), "reference fingerprint")
