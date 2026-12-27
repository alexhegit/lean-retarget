"""Tensor termination masks for the native TRACKING task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def termination_masks(
    *,
    episode_steps: torch.Tensor,
    max_episode_steps: int,
    keypoint_residuals: torch.Tensor,
    object_orientation_error_rad: torch.Tensor,
    demo_end: torch.Tensor,
    table_normal_forces: torch.Tensor | None = None,
    object_deviation_threshold: float = 0.05,
    table_force_threshold: float = 10.0,
    object_orientation_threshold_deg: float = 30.0,
    object_deviation_enabled: bool = True,
    object_orientation_enabled: bool = True,
    object_joint_enabled: bool = True,
    object_joint_threshold_deg: float = 30.0,
    object_joint_error_rad: torch.Tensor | None = None,
    object_point_counts: tuple[int, ...] | None = None,
    fingertip_position_error: torch.Tensor | None = None,
    wrist_position_error: torch.Tensor | None = None,
    wrist_orientation_error_rad: torch.Tensor | None = None,
    fingertip_deviation_threshold_m: float | None = None,
    wrist_deviation_threshold_m: float | None = None,
    wrist_orientation_threshold_deg: float | None = None,
) -> dict[str, torch.Tensor]:
    """Return independent masks; any part strictly over the angle limit fails.

    The hand checks compare the robot with the kinematic reference and are off while their
    threshold is ``None``: any fingertip (B, tips, 3) or wrist (B, hands, 3) farther than its
    distance threshold, any wrist (B, hands) rotated by more than its angle threshold.
    """
    import torch

    steps = episode_steps
    points = keypoint_residuals
    demo = demo_end
    if steps.ndim != 1 or points.ndim != 3 or points.shape[0] != steps.numel():
        raise ValueError("termination inputs have incompatible batch shapes")
    if demo.shape != steps.shape:
        raise ValueError("demo_end must match episode_steps")
    if max_episode_steps <= 0 or object_deviation_threshold <= 0 or table_force_threshold <= 0:
        raise ValueError("termination thresholds must be positive")
    from leanretarget.physics_retarget.tracking.terms.tensor_reward import _group_means

    deviation = (_group_means(points.norm(dim=-1), object_point_counts)
                 > object_deviation_threshold).any(-1)
    deviation &= object_deviation_enabled
    angles = object_orientation_error_rad
    if angles.ndim != 2 or angles.shape[0] != steps.numel():
        raise ValueError("object_orientation_error_rad must have shape (B, parts)")
    if not math.isfinite(object_orientation_threshold_deg) or object_orientation_threshold_deg <= 0:
        raise ValueError("object_orientation_threshold_deg must be finite and positive")
    orientation = (angles > math.radians(object_orientation_threshold_deg)).any(axis=-1)
    orientation &= object_orientation_enabled
    joint = torch.zeros_like(deviation)
    if object_joint_enabled:
        if not math.isfinite(object_joint_threshold_deg) or object_joint_threshold_deg <= 0:
            raise ValueError("object_joint_threshold_deg must be finite and positive")
        if (object_joint_error_rad is None or object_joint_error_rad.ndim != 2
                or object_joint_error_rad.shape[0] != steps.numel()):
            raise ValueError("object_joint_error_rad must have shape (B, joints)")
        joint = (object_joint_error_rad.abs() > math.radians(object_joint_threshold_deg)).any(
            dim=-1
        )
    if table_normal_forces is None:
        table = torch.zeros_like(deviation)
    else:
        forces = table_normal_forces
        if forces.ndim != 2 or forces.shape[0] != steps.numel():
            raise ValueError("table_normal_forces must have shape (B, fingertips)")
        table = torch.nan_to_num(forces.abs(), nan=0.0).amax(dim=-1) > table_force_threshold
    hand = {}
    for name, error, threshold in (
        ("fingertip_deviation", fingertip_position_error, fingertip_deviation_threshold_m),
        ("wrist_deviation", wrist_position_error, wrist_deviation_threshold_m),
        ("wrist_orientation", wrist_orientation_error_rad, wrist_orientation_threshold_deg),
    ):
        if threshold is None:
            hand[name] = torch.zeros_like(deviation)
            continue
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError(f"{name} termination threshold must be finite and positive")
        if error is None or error.shape[0] != steps.numel():
            raise ValueError(f"{name} termination requires its per-environment errors")
        if name == "wrist_orientation":
            hand[name] = (error > math.radians(threshold)).any(dim=-1)
        else:
            hand[name] = (error.norm(dim=-1) > threshold).any(dim=-1)
    return {
        **hand,
        "time_out": steps >= max_episode_steps,
        "demo_end": demo,
        "object_deviation": deviation,
        "object_orientation": orientation,
        "object_joint": joint,
        "table_contact": table,
    }
