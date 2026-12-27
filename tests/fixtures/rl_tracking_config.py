"""The options of RL tracking, composed like `leanretarget rl_train` does."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from leanretarget.physics_retarget.tracking.method_options import options_from_settings

CONF = Path(__file__).resolve().parents[2] / "conf"


def resolved_options(*overrides: str) -> dict:
    """The options a training receives, as plain values."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONF)):
        config = compose(config_name="base", overrides=["+stage=rl_train", *overrides])
    return options_from_settings(OmegaConf.to_container(config.rl_train, resolve=True))[0]


def rl_tracking_options(domain_randomization: str | None = None) -> DictConfig:
    """The same with attribute access; ``narrow`` or ``wide`` selects the randomization."""
    chosen = domain_randomization
    return OmegaConf.create(resolved_options(
        *([] if chosen is None else [f"stage/rl_train/domain_randomization={chosen}"])
    ))
