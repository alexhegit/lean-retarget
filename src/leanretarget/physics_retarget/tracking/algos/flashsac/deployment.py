"""FlashSAC checkpoint inference, independent of collector and learner startup."""

from __future__ import annotations

import numpy as np

from leanretarget.contracts import PolicySpec
from leanretarget.physics_retarget.tracking.terms.control import position_targets_limited


def policy_spec(program, training) -> PolicySpec:
    """Describe the shared residual action task and FlashSAC's actor normalization."""
    limited = position_targets_limited(program)
    return PolicySpec(
        runtime="torchscript",
        network="uni_rl_flashsac",
        observation_names=("obs",),
        observation_shapes={"obs": (program.observation_contract["layout"]["obs"]["width"],)},
        action_names=program.action_names,
        action_units=("normalized",) * len(program.action_names),
        action_ranges=np.tile([-1.0, 1.0], (len(program.action_names), 1)),
        action_semantics={
            **program.action_contract,
            "task_clock": "reference_index",
            "actuator_ctrl_limited": limited,
            **({"action_base_source": "action_reference"} if program.has_action_reference else {}),
        },
        normalization={
            "actor": "empirical" if training["obs_normalization"] else "none",
            "critic": "none",
            "action": "tanh",
        },
    )


def network_config(program, training, *, normalization_eps=0.01) -> dict:
    """Keep only the actor construction parameters needed by offline deployment."""
    params = training["algo_params"]
    network = {
        "algorithm": "flashsac",
        "observation_width": program.observation_contract["layout"]["obs"]["width"],
        "action_width": len(program.action_names),
        "hidden_dim": training["actor_hidden_dim"],
        "num_blocks": params["actor_num_blocks"],
        "noise_zeta_mu": params["actor_noise_zeta_mu"],
        "noise_zeta_max": params["actor_noise_zeta_max"],
        "obs_normalization": training["obs_normalization"],
        "normalization_eps": normalization_eps,
    }
    network.update(
        {
            name: params[name]
            for name in (
                "actor_std_mode",
                "initial_normalized_std",
                "log_std_min",
                "log_std_max",
            )
        }
    )
    return network


def checkpoint_actor(network: dict, payload: dict):
    """Restore a frozen deterministic actor."""
    import torch
    from torch import nn
    from unilab.rl.algos.common.normalization import EmpiricalNormalization

    from leanretarget.physics_retarget.tracking.algos.flashsac.actor import ResidualFlashSACActor

    head_options = {
        "std_mode": network["actor_std_mode"],
        "initial_normalized_std": network["initial_normalized_std"],
        "log_std_min": network["log_std_min"],
        "log_std_max": network["log_std_max"],
    }
    actor = ResidualFlashSACActor(
        num_blocks=network["num_blocks"],
        input_dim=network["observation_width"],
        hidden_dim=network["hidden_dim"],
        action_dim=network["action_width"],
        noise_zeta_mu=network["noise_zeta_mu"],
        noise_zeta_max=network["noise_zeta_max"],
        device="cpu",
        **head_options,
    )
    actor.load_state_dict(payload[payload.get("deployment_actor", "actor")], strict=True)
    normalizer = nn.Identity()
    if network["obs_normalization"]:
        normalizer = EmpiricalNormalization(
            network["observation_width"],
            device="cpu",
            eps=network["normalization_eps"],
        )
        normalizer.load_state_dict(payload["obs_normalizer"], strict=True)
    elif payload["obs_normalizer"]:
        raise ValueError("checkpoint normalization differs from FlashSAC deployment context")
    module = nn.Sequential(normalizer, actor.as_export_module())
    module = module.eval().requires_grad_(False)
    if any(not torch.isfinite(value).all() for value in module.state_dict().values()):
        raise ValueError("FlashSAC checkpoint contains non-finite actor parameters")
    return module
