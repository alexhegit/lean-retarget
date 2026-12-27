"""Residual actor installation that preserves UniLab's whole-cycle learner path."""

from __future__ import annotations

import torch
from unilab.rl.algos.common.learner_base import fused_adam_supported
from unilab.rl.algos.flash_sac.learner import _disable_parameter_normalization

from leanretarget.physics_retarget.tracking.algos.flashsac.actor import (
    ResidualNormalTanhPolicy,
    validate_policy_std,
)


def install_residual_flashsac_actor(
    learner,
    *,
    std_mode: str,
    initial_normalized_std: float,
    log_std_min: float,
    log_std_max: float,
    flat_adam: bool = False,
) -> None:
    """Install the residual head before warmup and whole-cycle graph capture.

    With UniLab's ``algo.algo_params.fuse_learner_steps`` (``flat_adam``, whole-cycle CUDA path
    only) the head gets UniLab's ``FlatAdam``, which needs a gradient for every actor parameter at
    every step, and UniLab's one-kernel parameter normalization is rebuilt over the head: both
    bind parameter addresses.
    """
    validate_policy_std(std_mode, initial_normalized_std, log_std_min, log_std_max)
    actor = learner.actor
    actor.predictor = ResidualNormalTanhPolicy(
        hidden_dim=learner.actor.predictor.mean_w.w.in_features,
        action_dim=learner.action_dim,
        std_mode=std_mode,
        initial_normalized_std=initial_normalized_std,
        log_std_min=log_std_min,
        log_std_max=log_std_max,
    ).to(learner.device)
    if flat_adam and learner._compile_full_update_cycle:
        from unilab.rl.algos.common.flat_adam import FlatAdam
        from unilab.rl.algos.flash_sac.kernels import RowRenormalizer

        learner.actor_optimizer = FlatAdam(actor.parameters(), lr=learner._lr_peak)
        if learner.actor_normalize_parameters:
            # FlatAdam re-laid the parameters out and UniLab bound the actor's renormalizer to
            # the previous head: rebuild it over the residual head, then normalize the head.
            renormalizer = RowRenormalizer.build(actor)
            if renormalizer is None:
                actor.__dict__.pop("normalize_parameters", None)
            else:
                actor.normalize_parameters = renormalizer
            actor.normalize_parameters()
        else:
            _disable_parameter_normalization(actor.predictor)
    else:
        if learner.actor_normalize_parameters:
            actor.normalize_parameters()
        else:
            _disable_parameter_normalization(actor.predictor)
        optimizer_kwargs = {"fused": fused_adam_supported(learner.device.type)}
        if optimizer_kwargs["fused"] and learner._performance_tier.supports_capturable_optimizer:
            optimizer_kwargs["capturable"] = True
        learner.actor_optimizer = torch.optim.Adam(
            actor.parameters(), lr=learner._lr_peak, **optimizer_kwargs
        )
    learner.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
        learner.actor_optimizer, learner._lr_schedule_fn
    )
    if learner._compile_full_update_cycle:
        learner._materialize_capturable_optimizer_state()
