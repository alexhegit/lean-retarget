"""LeanRetarget's bounded residual Gaussian heads for UniLab FlashSAC."""

from __future__ import annotations

import math

import torch
from torch import nn
from unilab.rl.algos.flash_sac.layers import NormalTanhPolicy
from unilab.rl.algos.flash_sac.network import FlashSACActor


def validate_policy_std(
    std_mode: str | None,
    initial_normalized_std: float,
    log_std_min: float,
    log_std_max: float,
) -> None:
    if std_mode not in (None, "state_independent", "state_dependent"):
        raise ValueError(f"Unsupported FlashSAC std mode: {std_mode!r}")
    if not (
        math.isfinite(log_std_min) and math.isfinite(log_std_max) and log_std_min < log_std_max
    ):
        raise ValueError("FlashSAC log_std_min and log_std_max must be finite and increasing")
    if std_mode is not None:
        if not math.isfinite(initial_normalized_std) or initial_normalized_std <= 0:
            raise ValueError("FlashSAC initial_normalized_std must be finite and positive")
        if not log_std_min < math.log(initial_normalized_std) < log_std_max:
            raise ValueError("FlashSAC initial log std must lie strictly inside the log std bounds")


class ResidualNormalTanhPolicy(NormalTanhPolicy):
    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
        *,
        std_mode: str | None = None,
        initial_normalized_std: float = 0.02,
    ):
        super().__init__(hidden_dim, action_dim, log_std_min, log_std_max)
        validate_policy_std(std_mode, initial_normalized_std, log_std_min, log_std_max)
        self.std_mode = std_mode
        if std_mode == "state_independent":
            self.std_w = None
        self.mean_gain = nn.Parameter(torch.zeros(action_dim)) if std_mode is not None else None
        self.std_gain = (
            nn.Parameter(torch.zeros(action_dim)) if std_mode == "state_dependent" else None
        )
        if std_mode is not None:
            normalized_log_std = (
                2.0 * (math.log(initial_normalized_std) - log_std_min) / (log_std_max - log_std_min)
                - 1.0
            )
            nn.init.constant_(self.std_bias, math.atanh(normalized_log_std))

    def get_mean_and_std(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mean_gain is None:
            return super().get_mean_and_std(x)
        mean = self.mean_w(x) * self.mean_gain + self.mean_bias
        raw_log_std = self.std_bias.expand_as(mean)
        if self.std_w is not None:
            raw_log_std = raw_log_std + self.std_w(x) * self.std_gain
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (
            1.0 + torch.tanh(raw_log_std)
        )
        return mean, torch.exp(log_std)


class ResidualFlashSACActor(FlashSACActor):
    action_transform_id = "tanh"

    def __init__(self, *args, std_mode, initial_normalized_std, log_std_min, log_std_max, **kwargs):
        super().__init__(*args, **kwargs)
        self.predictor = ResidualNormalTanhPolicy(
            hidden_dim=kwargs["hidden_dim"],
            action_dim=kwargs["action_dim"],
            std_mode=std_mode,
            initial_normalized_std=initial_normalized_std,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
        ).to(self.zeta_cdf.device)
        self.normalize_parameters()
