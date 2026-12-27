"""Command that replays a trained policy in its training simulator."""

from __future__ import annotations

from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from leanretarget.commands.artifact_inputs import prepare_artifact_inputs
from leanretarget.commands.base import CommandResult
from leanretarget.physics_retarget.rl_tracking import RLTracking
from leanretarget.physics_retarget.tracking.method_options import options_from_settings


class ViewPolicyCommand:
    """Record a video of a policy or show its rollout in the browser.

    These are diagnostics of the training; h2r-bench does the evaluation.
    """

    name = "view_policy"

    def run(self, config: DictConfig) -> CommandResult:
        path = prepare_artifact_inputs(
            Path(config.artifact.root).expanduser(),
            {"artifact_input.path": Path(config.artifact_input.path).expanduser()},
            config.artifact_input.store_mismatch_policy,
            allow_unmarked_manifest=True,
        )["artifact_input.path"]
        options, simulator = options_from_settings(
            OmegaConf.to_container(config.rl_train, resolve=True)
        )
        summary = RLTracking.from_mapping(options).play_checkpoint(
            product_path=path,
            run_dir=Path(HydraConfig.get().runtime.output_dir),
            device=str(simulator["device"]),
        )
        return CommandResult(self.name, metadata={"checkpoint_play": summary})
