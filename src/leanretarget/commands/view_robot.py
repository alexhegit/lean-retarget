"""Command that shows a robot of ``conf/robot``, its calibration and its contact mapping."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from leanretarget.commands.base import CommandResult
from leanretarget.kinematic_retarget.registry import bootstrap_robot_registry
from leanretarget.visualization.contact_mapping import ContactMappingDraft
from leanretarget.visualization.robot_asset import scene_from_robot_asset
from leanretarget.visualization.robot_asset_viser import ViserRobotAssetServer


class ViewRobotCommand:
    name = "view_robot"

    def run(self, config: DictConfig) -> CommandResult:
        settings = config.visualization
        robot = bootstrap_robot_registry().create(
            config.robot.name, OmegaConf.to_container(config.robot, resolve=True)
        )
        mano = settings.mano_assets_root
        scene = scene_from_robot_asset(
            robot,
            mano_assets_root=None if mano is None else Path(mano).expanduser(),
            mano_shape_betas=tuple(settings.mano_shape_betas),
            mano_fingers_together=settings.mano_fingers_together,
        )
        ViserRobotAssetServer(
            scene,
            mode=settings.mode,
            contact_editor_factory=lambda: ContactMappingDraft(
                robot, _robot_config_path(settings.contact_mapping_config_path)
            ),
        ).serve(settings.host, settings.port)
        return CommandResult(
            self.name,
            metadata={"robot": scene.robot_id, "open_mano_hands": len(scene.mano_overlays)},
        )


def _robot_config_path(explicit_path: str | None) -> Path | None:
    """The file of the robot that Hydra selected; ``None`` if it cannot be found."""
    from hydra.core.hydra_config import HydraConfig

    if explicit_path:
        return Path(explicit_path).expanduser().resolve()
    if not HydraConfig.initialized():
        return None
    runtime = HydraConfig.get().runtime
    for source in runtime.config_sources:
        candidate = Path(source.path) / "robot" / f"{runtime.choices['robot']}.yaml"
        if source.schema == "file" and candidate.is_file():
            return candidate.resolve()
    return None
