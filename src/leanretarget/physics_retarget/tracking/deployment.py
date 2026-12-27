"""Run-local TRACKING checkpoint preparation without a training runtime."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch


def export_checkpoint(checkpoint: Path, context: dict, output: Path) -> dict:
    """Export and compare one completed FlashSAC checkpoint without its learner.

    Args:
        checkpoint: Fixed completed .pt or .pth file, never a temporary file.
        context: Resolved run deployment context.
        output: Independent evaluation directory.

    Returns:
        Selected file, training counters, and actor verification error.
    """
    checkpoint = checkpoint.resolve(strict=True)
    if checkpoint.suffix not in {".pt", ".pth"} or checkpoint.name.startswith("."):
        raise ValueError("evaluation requires a completed .pt/.pth checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    algorithm = context["network"].get("algorithm")
    if algorithm != "flashsac":
        raise ValueError(f"checkpoint export supports FlashSAC, not algorithm={algorithm}")
    from leanretarget.physics_retarget.tracking.algos.flashsac.deployment import checkpoint_actor

    actor = checkpoint_actor(context["network"], payload)
    width = context["network"]["observation_width"]
    # Nonzero, nonconstant inputs exercise both affine normalization and the MLP.
    observations = torch.linspace(-1.7, 2.3, 5 * width).reshape(5, width)
    output.mkdir(parents=True, exist_ok=True)
    actor_path = output / "actor.pt"
    # UniLab's nested export wrapper has annotations unsupported by scripting.
    exported_module = torch.jit.trace(actor, observations, check_inputs=[(observations[:1],)])
    exported_module.save(str(actor_path))
    exported = torch.jit.load(str(actor_path), map_location="cpu").eval()
    with torch.inference_mode():
        expected, actual = actor(observations), exported(observations)
    if not torch.isfinite(actual).all():
        raise ValueError("exported actor produced non-finite actions")
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    return {
        "checkpoint": str(checkpoint),
        "completed_iterations": int(payload["update_count"]),
        "runner_iteration": int(payload["update_count"]),
        "actor": str(actor_path),
        "export_max_abs_error": float((actual - expected).abs().max()),
    }


def write_context(
    destination: Path,
    task_spec: Path,
    reference_path: Path,
    training: dict,
    policy: dict,
    compatibility: dict,
    *,
    network: dict | None = None,
    backend_env_options: dict | None = None,
) -> Path:
    """Persist one immutable context and its scene/reference program per run.

    Args:
        destination: Run-owned deployment directory, created once.
        task_spec: Materialized task descriptor whose assets must survive training.
        reference_path: Existing source kinematic-reference artifact.
        training: Resolved training network options.
        policy: Existing PolicySpec mapping.
        compatibility: Existing representation and joint compatibility mapping.
        network: Explicit descriptor for another actor sharing the task contract.
        backend_env_options: Simulator capacity the training task was built with (MJWarp
            ``mjwarp_njmax`` / ``mjwarp_nconmax``), so rollouts in that task use the same.

    Returns:
        Persistent deployment context path.
    """
    from leanretarget.physics_retarget.tracking.task_spec import load_task_program

    program = load_task_program(task_spec)
    if network is None:
        from leanretarget.physics_retarget.tracking.algos.flashsac.deployment import network_config

        network = network_config(program, training)
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(program.scene_xml.parent, destination / "scene")
    spec = json.loads(task_spec.read_text())
    arrays = (task_spec.parent / spec["arrays_file"]).resolve()
    shutil.copyfile(arrays, destination / "task_arrays.npz")
    spec["arrays_file"] = "task_arrays.npz"
    spec["scene"]["scene_xml"] = "scene/scene.xml"
    spec["scene"]["scene_manifest"] = "scene/scene_manifest.json"
    (destination / "task_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    context = {
        "reference_path": str(reference_path.resolve(strict=True)),
        "task_spec": "task_spec.json",
        "policy": policy,
        "compatibility": compatibility,
        "network": network,
        **({"backend_env_options": dict(backend_env_options)} if backend_env_options else {}),
    }
    path = destination / "deployment.json"
    path.write_text(json.dumps(context, indent=2) + "\n")
    return path


def read_context(path: Path) -> dict:
    """Resolve context-relative file references at the owning directory.

    Args:
        path: Immutable deployment.json file.

    Returns:
        Context with absolute task and source-reference paths.
    """
    result = json.loads(path.read_text())
    if "base_action" in result["network"]:
        raise ValueError(
            "controllers with a learnable base action need the commit they were trained with"
        )
    for key in ("task_spec", "reference_path"):
        result[key] = str((path.parent / result[key]).resolve(strict=True))
    return result
