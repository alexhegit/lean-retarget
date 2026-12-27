"""FlashSAC actor EMA: update, warmup isolation, checkpoints and deployment choice."""

import copy
from types import SimpleNamespace

import pytest
import torch

OBS, ACT, HIDDEN, DECAY = 6, 3, 16, 0.9


@pytest.fixture
def learner():
    from unilab.rl.algos.flash_sac.learner import FlashSACLearner

    from leanretarget.physics_retarget.tracking.algos.flashsac.ema import install_actor_ema
    from leanretarget.physics_retarget.tracking.algos.flashsac.learner import (
        install_residual_flashsac_actor,
    )

    torch.manual_seed(0)
    learner = FlashSACLearner(
        obs_dim=OBS, action_dim=ACT, critic_obs_dim=OBS, device="cpu",
        actor_hidden_dim=HIDDEN, critic_hidden_dim=HIDDEN, actor_num_blocks=1,
        critic_num_blocks=1, num_atoms=11,
        obs_normalization=False, normalize_reward=False,
        use_amp=False, use_compile=False,
    )
    install_residual_flashsac_actor(
        learner, std_mode="state_independent", initial_normalized_std=0.1,
        log_std_min=-10.0, log_std_max=2.0,
    )
    install_actor_ema(SimpleNamespace(learner=learner), DECAY)
    return learner


def batch(rows):
    return {
        "obs": torch.randn(rows, OBS), "next_obs": torch.randn(rows, OBS),
        "critic": torch.randn(rows, OBS), "next_critic": torch.randn(rows, OBS),
        "actions": torch.rand(rows, ACT) * 1.8 - 0.9, "rewards": torch.randn(rows),
        "dones": torch.zeros(rows), "truncated": torch.zeros(rows),
    }


def floats(state):
    return {name: value.clone() for name, value in state.items() if value.is_floating_point()}


def test_average_follows_every_actor_step_including_batchnorm_statistics(learner):
    average = learner.get_state_dict()["actor_ema"]
    assert any("running_mean" in name for name in average)
    torch.testing.assert_close(average, learner.actor.state_dict(), rtol=0, atol=0)
    for _ in range(3):
        before = floats(learner.get_state_dict()["actor_ema"])
        learner.update_critic(batch(32), read_metrics=False)
        learner.update_actor(batch(32), read_metrics=False)
        live = floats(learner.actor.state_dict())
        expected = {name: DECAY * before[name] + (1 - DECAY) * live[name] for name in before}
        torch.testing.assert_close(floats(learner.get_state_dict()["actor_ema"]), expected)
    average, live = learner.get_state_dict()["actor_ema"], learner.actor.state_dict()
    assert any(not torch.equal(average[name], live[name]) for name in expected)


def test_collection_warmup_leaves_average_unchanged(learner):
    # Eager CPU warmup; the CUDA whole-cycle graph warmup needs a compiled GPU learner.
    from unilab.rl.runtime.offpolicy.warmup import OffPolicyWarmupContext

    learner.update_actor(batch(32), read_metrics=False)
    before = floats(learner.get_state_dict()["actor_ema"])
    learner.prepare_for_collection(OffPolicyWarmupContext(
        inference_observations=torch.zeros(4, OBS),
        inference_dones=torch.zeros(4, dtype=torch.bool),
        batch_size=8, updates_per_step=4, policy_frequency=2, target_frequency=1,
        policy_before_critic=False,
    ))
    torch.testing.assert_close(floats(learner.get_state_dict()["actor_ema"]), before,
                               rtol=0, atol=0)


def test_checkpoint_round_trip_and_checkpoint_without_average(learner):
    learner.update_actor(batch(32), read_metrics=False)
    saved = copy.deepcopy(learner.get_state_dict())
    assert saved["deployment_actor"] == "actor_ema"
    learner.update_actor(batch(32), read_metrics=False)
    learner.load_state_dict(saved)
    torch.testing.assert_close(learner.get_state_dict()["actor_ema"], saved["actor_ema"])
    torch.testing.assert_close(learner.actor.state_dict(), saved["actor"])
    learner.load_state_dict({key: value for key, value in saved.items()
                             if key not in ("actor_ema", "deployment_actor")})
    torch.testing.assert_close(learner.get_state_dict()["actor_ema"], saved["actor"])


def test_deployment_uses_marked_weights(learner):
    from leanretarget.physics_retarget.tracking.algos.flashsac.deployment import checkpoint_actor

    for _ in range(3):
        learner.update_actor(batch(32), read_metrics=False)
    payload = {**learner.get_state_dict(), "obs_normalizer": {}}
    network = {
        "observation_width": OBS, "action_width": ACT, "hidden_dim": HIDDEN, "num_blocks": 1,
        "noise_zeta_mu": 2.0, "noise_zeta_max": 16, "obs_normalization": False,
        "normalization_eps": 0.01, "actor_std_mode": "state_independent",
        "initial_normalized_std": 0.1, "log_std_min": -10.0, "log_std_max": 2.0,
    }
    observations = torch.randn(5, OBS)
    deployed = checkpoint_actor(network, payload)(observations)
    live = checkpoint_actor(network, {**payload, "deployment_actor": "actor"})(observations)
    legacy = checkpoint_actor(network, {"actor": payload["actor"], "obs_normalizer": {}})
    torch.testing.assert_close(legacy(observations), live, rtol=0, atol=0)
    assert not torch.equal(deployed, live)
