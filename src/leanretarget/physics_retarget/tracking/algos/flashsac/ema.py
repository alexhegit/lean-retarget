"""Actor weight EMA for FlashSAC checkpoints, following Uni-SuperMimic's ``pi_ema``.

The live actor keeps training and collecting. The average follows it after
every actor optimizer step and is what deterministic deployment loads.
"""

from __future__ import annotations

import torch


def install_actor_ema(runner, decay: float) -> None:
    """Adapt one runner's learner; call before resume loading and ``learn``.

    The average is attached to the learner instance. Its tensors keep their
    storage for the whole run; when whole-cycle CUDA graphs are enabled, the
    update is recorded into the graph with the actor step.
    """
    learner = runner.learner
    # Parameters and floating buffers (UnitBatchNorm running statistics).
    live = {
        name: value
        for name, value in learner.actor.state_dict().items()
        if value.is_floating_point()
    }
    average = {name: value.detach().clone() for name, value in live.items()}
    update_actor = learner.update_actor
    prepare_for_collection = learner.prepare_for_collection
    get_state_dict = learner.get_state_dict
    load_state_dict = learner.load_state_dict

    def copy_average(source):
        with torch.no_grad():
            for name, value in average.items():
                value.copy_(source[name])

    def update_actor_and_average(batch, **options):
        metrics = update_actor(batch, **options)
        with torch.no_grad():
            for name, value in average.items():
                value.lerp_(live[name], 1.0 - decay)
        return metrics

    def prepare(context):
        # Warmup runs actor updates and then restores the learner. The eager
        # path restores through get/load_state_dict, but the CUDA whole-cycle
        # graph warmup restores module state dicts directly, missing the average.
        saved = {name: value.clone() for name, value in average.items()}
        try:
            return prepare_for_collection(context)
        finally:
            copy_average(saved)

    def state():
        result = get_state_dict()
        result["actor_ema"] = {
            name: average.get(name, value) for name, value in result["actor"].items()
        }
        result["deployment_actor"] = "actor_ema"
        return result

    def load(state_dict):
        load_state_dict(state_dict)
        # Checkpoints without an average restart it at the restored actor.
        copy_average(state_dict.get("actor_ema") or live)

    learner.update_actor = update_actor_and_average
    learner.prepare_for_collection = prepare
    learner.get_state_dict = state
    learner.load_state_dict = load
