"""Lean IK solve on the GPU and the reference outputs and metadata it reports.

Needs neither Drake nor Mosek. The task comes from scene.py, built from the task MJCF.
"""

import importlib.metadata
import platform
import sys
from pathlib import Path

import numpy as np

from leanretarget.kinematic_retarget.lean_ik.gpu.solver import solve_trajectory
from leanretarget.kinematic_retarget.lean_ik.gpu.task import robot_outputs


def solve(task):
    """Sequential solve, then (by default) whole-trajectory joint optimization."""
    options = task.config["joint_optimization"]
    if not options["enabled"]:
        return solve_trajectory(task)
    from leanretarget.kinematic_retarget.lean_ik.trajectory import optimize_trajectory

    # The sequential pass only has to provide a feasible start for the joint solve.
    task.config = {**task.config, "later_frame_iterations": options["serial_iterations"]}
    # Its geometry terms would be replaced by those of the delivered trajectory below.
    q, _, iterations, _, summary = solve_trajectory(task, geometry_terms=False)
    q, costs, distances, joint = optimize_trajectory(task, q)
    # The summary describes the delivered trajectory, not the sequential start.
    summary["geometry_cost_terms"] = joint.pop("geometry_cost_terms")
    summary["joint_optimization"] = joint
    return q, costs, iterations + joint["iterations"], distances, summary


def _runtime_identity():
    packages = {}
    for name in ("numpy", "scipy", "torch", "trimesh", "warp-lang"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    return {
        "python_executable": Path(sys.executable).name,
        "python_version": platform.python_version(),
        "packages": packages,
    }


def result_arrays(task, q, costs, iterations, distances):
    return {
        "solver_cost": costs,
        "solver_iterations": iterations,
        "solver_success": np.ones(len(q), dtype=np.bool_),
        "minimum_signed_distance_m": distances,
        "maximum_constraint_violation": np.maximum(
            0.0, -distances - task.config["penetration_tolerance_m"]
        ),
        **robot_outputs(task, q),
    }


def solver_metadata(config, summary, adapter, arm_initialization):
    return {
        "runtime": _runtime_identity(),
        "robot_model_adapter": adapter,
        "table": config["table"],
        "arm_initialization": arm_initialization,
        "gpu": summary,
        "geometry_tracking": {
            "keypoint_count_per_hand": 21,
            "coordinate_frame": "world",
            "node_budget": "all_selected_hands_normalized_to_hand_count",
            "term_ratios": "per_finger_a_b_c_times_surface_activation_normalized_per_node",
            "source_weights_fixed_per_frame": True,
            "geometry_cost": config["geometry_cost"],
        },
    }
