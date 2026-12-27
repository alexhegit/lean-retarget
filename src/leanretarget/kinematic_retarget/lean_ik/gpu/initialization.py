"""Warm-start frame zero without robot-object collisions, retaining its objective."""

from copy import copy

import numpy as np
import torch

from .accept import GpuSolveError
from .free_steps import FreeSteps


def initialize_first_frame(solver, exported, source):
    """Keep self/support collisions; the caller restores every pair for the real solve."""
    from .solver import solve_trajectory

    object_geometries = np.isin(exported["geom_body"], solver.part_bodies)
    keep = ~object_geometries[exported["pairs"]].any(axis=1)
    relaxed_model = {**exported, "pairs": exported["pairs"][keep]}
    warmup = copy(solver)
    # A failed warmup falls back to the original initialization and the ordinary
    # constrained solve.
    warmup.config = {**solver.config, "first_frame_two_stage": False}
    # The warmup writes the poses of optimized free bodies into its own locked positions.
    warmup.source = {key: value if key == "initial" else value[:1].copy()
                     for key, value in source.items()}
    warmup.frame_count = 1
    if getattr(solver, "timestamps", None) is not None:
        warmup.timestamps = solver.timestamps[:1]
    warmup.part_poses = tuple(value[:1] for value in solver.part_poses)
    try:
        q, costs, iterations, _, diagnostics = solve_trajectory(
            warmup, model_export=relaxed_model,
        )
    except GpuSolveError as error:
        if (solver.config["first_frame_trust_region"] or {}).get("enabled"):
            raise
        print(f"lean_ik first-frame warmup failed; using original initialization: {error}",
              flush=True)
        return None, {"status": "fallback", "reason": str(error)}
    summary = {
        "status": "warm_started",
        "omitted_robot_object_pairs": int((~keep).sum()),
        "warmup_iterations": int(iterations[0]),
        "warmup_cost": float(costs[0]),
    }
    print(f"lean_ik first-frame initialization: {summary}", flush=True)
    if "first_frame_trust_region" in diagnostics:
        summary["trust_region"] = diagnostics["first_frame_trust_region"]
    steps = FreeSteps(exported, "cpu")
    if steps:
        # Express the warm poses as steps from the initial pose, the caller's first base.
        start = torch.as_tensor(source["initial"])
        zero = torch.zeros(exported["nd"], dtype=start.dtype)
        warm = torch.as_tensor(warmup.source["locked"][0])
        q[0] = steps.replace(torch.as_tensor(q[0]), warm, zero, start, zero).numpy()
    return q[0], summary
