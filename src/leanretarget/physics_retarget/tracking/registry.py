"""UniLab registration of the TRACKING task."""

from __future__ import annotations

TASK_NAME = "ReferenceTracking"


def make_task(
    task_spec_path, *, sim_backend, num_envs, device, env_cfg_override=None,
    collector_tensor_device="auto",
):
    """Create the method-local task with explicit inputs and one registry binding.

    Torch carriers follow UniLab's collector contract: ``collector_tensor_device``
    is ``auto``, ``cpu`` or ``cuda``. ``auto`` follows the learner device, so a
    HOST_BRIDGE backend such as MuJoCo keeps its Torch carriers next to the
    learner. An explicit ``collector_tensor_device`` in ``env_cfg_override`` wins.
    """
    from unilab.base import registry
    from unilab.base.process_device import apply_collector_tensor_device_override

    from leanretarget.physics_retarget.tracking.backend.device import configure_process_device

    configure_process_device(sim_backend, device)
    _register_task(sim_backend)
    override = {
        **apply_collector_tensor_device_override(
            {}, sim_backend, collector_tensor_device=collector_tensor_device, learner_device=device,
        ),
        **(env_cfg_override or {}),
        "task_spec_path": str(task_spec_path),
        "device": device,
    }
    return registry.make(
        TASK_NAME, sim_backend=sim_backend, num_envs=num_envs, env_cfg_override=override
    )


def _register_task(sim_backend: str) -> None:
    """Register the task for one backend.

    Args:
        sim_backend: Requested UniLab simulation backend.

    Returns:
        None.
    """
    from unilab.base import registry

    from leanretarget.physics_retarget.tracking.env import (
        ReferenceTrackingCfg,
        make_reference_tracking,
    )

    if not registry.contains(TASK_NAME):
        registry.register_env_config(TASK_NAME, ReferenceTrackingCfg)
    registered = registry.list_registered_envs()[TASK_NAME]["available_backends"]
    if sim_backend not in registered:
        registry.register_env(TASK_NAME, make_reference_tracking, sim_backend=sim_backend)
