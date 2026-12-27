"""TRACKING reward formulas on the environment's tensor device."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from leanretarget.physics_retarget.tracking.backend.state import merge_rows_
from leanretarget.physics_retarget.tracking.terms.hand_tracking import HandTrackingTerm
from leanretarget.physics_retarget.tracking.terms.reward import (
    RewardExtensions,
    RewardParameters,
    reward_weights_from_mapping,
)


class JointTargetHistory:
    """Two executed position commands per environment, in robot joint order.

    Targets are q-layout; scales and accelerations have one entry per tangent dof. With a
    ``layout`` of pose joints the second difference is taken in the tangent space.
    ``accelerations`` selects the costs to keep: ``absolute`` for the target itself and
    ``relative`` for its offset from the action base, so a target that keeps its offset from
    the moving base costs nothing.
    """

    def __init__(
        self, num_envs: int, scales: torch.Tensor, control_dt: float, layout=None,
        *, accelerations: tuple[str, ...] = (),
    ) -> None:
        self.scales = scales
        self.control_dt = control_dt
        self.layout = layout if layout is not None and layout.has_pose else None
        width = len(scales) if self.layout is None else self.layout.nq
        self.targets = scales.new_zeros((num_envs, 2, width))
        self.offsets = scales.new_zeros((num_envs, 2, len(scales))) if (
            "relative" in accelerations
        ) else None
        self.count = torch.zeros(num_envs, dtype=torch.long, device=scales.device)
        self.valid = torch.zeros(num_envs, dtype=torch.bool, device=scales.device)
        # Mean squared normalized second difference per dof, by cost name.
        self.squared_accelerations = {
            name: scales.new_zeros((num_envs, len(scales))) for name in accelerations
        }

    def reset(self, ids) -> None:
        """Discard only the reset rows; reset state is not an executed command.

        ``ids`` is environment ids or UniLab's fixed-shape ``ResetSelection``.
        """
        merge_rows_(self.targets, ids, 0)
        if self.offsets is not None:
            merge_rows_(self.offsets, ids, 0)
        merge_rows_(self.count, ids, 0)
        merge_rows_(self.valid, ids, False)
        for squared in self.squared_accelerations.values():
            merge_rows_(squared, ids, 0)

    def update(self, targets: torch.Tensor, base: torch.Tensor | None = None) -> None:
        """Compute this interval's curvature before advancing command history.

        ``base`` is the interval's action base, required with ``relative``.

        Every field is written in place: the captured action segment reads
        these tensors at fixed addresses.
        """
        torch.ge(self.count, 2, out=self.valid)
        difference = torch.sub if self.layout is None else self.layout.difference
        changes = {}
        if "absolute" in self.squared_accelerations:
            previous, before = self.targets[:, 1], self.targets[:, 0]
            changes["absolute"] = difference(targets, previous) - difference(previous, before)
        if self.offsets is not None:
            offset = difference(targets, base)
            changes["relative"] = offset - 2 * self.offsets[:, 1] + self.offsets[:, 0]
            self.offsets[:, 0] = self.offsets[:, 1]
            self.offsets[:, 1] = offset
        for name, change in changes.items():
            acceleration = change / self.scales / self.control_dt**2
            self.squared_accelerations[name].copy_(
                torch.where(self.valid[:, None], acceleration.square(), 0.0)
            )
        self.targets[:, 0] = self.targets[:, 1]
        self.targets[:, 1] = targets
        self.count.add_(1).clamp_(max=2)


def hand_tracking_scores(
    terms: Sequence[HandTrackingTerm], errors: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Unweighted hand terms by name, one value per environment.

    ``errors`` maps reward inputs to ``(batch, wrists, 3)`` vectors, ``(batch, wrists)`` angles
    or ``(batch, joints)`` finger errors, in m, rad or per second. Each wrist or joint gets its
    own kernel, so one that has to leave the reference saturates alone.
    """
    scores = {}
    for term in terms:
        scaled = errors[term.error] / term.scale
        squared = scaled.square() if scaled.ndim == 2 else scaled.square().sum(dim=-1)
        score = (
            (1.0 - squared).clamp_min(0.0) if term.kernel == "position_quadratic"
            else torch.exp(-squared)
        )
        scores[term.name] = score.mean(dim=-1)
    return scores


# FlashCHORD contact terms: reward-input names and TrackingReward fields, in weight order.
FLASHCHORD_REWARD_INPUTS = (
    "flashchord_wrench_support", "flashchord_missed_contact", "flashchord_unintended_contact",
)
FLASHCHORD_REWARD_TERMS = (
    "contact_flashchord_wrench_support",
    "contact_flashchord_missed_contact",
    "contact_flashchord_unintended_contact",
)


@dataclass(frozen=True, slots=True)
class TrackingReward:
    """Unweighted terms, failure density, and their weighted total density.

    A term with weight 0 is ``None``: nothing is computed for it.
    """

    object_keypoint: torch.Tensor | None
    object_linear_velocity: torch.Tensor | None
    object_angular_velocity: torch.Tensor | None
    action_l2: torch.Tensor | None
    action_out_of_bounds: torch.Tensor | None
    constant_baseline: torch.Tensor | None
    early_termination: torch.Tensor
    contact_event: torch.Tensor | None
    contact_distance: torch.Tensor | None
    object_joint: torch.Tensor | None
    object_orientation: torch.Tensor | None
    # Enabled hand tracking and joint-target terms by name; see RewardExtensions.robot_weights.
    robot_terms: dict[str, torch.Tensor]
    total: torch.Tensor
    contact_flashchord_wrench_support: torch.Tensor | None = None
    contact_flashchord_missed_contact: torch.Tensor | None = None
    contact_flashchord_unintended_contact: torch.Tensor | None = None


def scale_reward_by_control_dt(total: torch.Tensor, control_dt: float, *, validate: bool = True):
    """Convert a weighted reward density into the environment step reward.

    IsaacLab applies this scaling in ``RewardManager.compute(dt)`` after
    evaluating and weighting every reward term.  Bench-native performs the
    weighted sum locally, so its environment boundary must apply the same
    control-step integration explicitly.  ``validate=False`` skips the raising
    host read for callers that isolate non-finite rows themselves.
    """
    values = total
    if validate and not torch.isfinite(values).all():
        raise ValueError("reward total must be finite")
    if not np.isfinite(control_dt) or control_dt <= 0.0:
        raise ValueError("control_dt must be finite and positive")
    return values * control_dt


def compute_tracking_reward(
    *,
    keypoint_residuals: torch.Tensor | None,
    object_linear_velocity_error: torch.Tensor | None,
    object_angular_velocity_error: torch.Tensor | None,
    raw_action: torch.Tensor,
    failed: torch.Tensor,
    weights: dict[str, float],
    object_point_counts: tuple[int, ...] | None = None,
    object_part_counts: tuple[int, ...] | None = None,
    object_joint_error_rad: torch.Tensor | None = None,
    object_orientation_error_rad: torch.Tensor | None = None,
    object_tracking_mask: torch.Tensor | None = None,
    wrist_position_error: torch.Tensor | None = None,
    wrist_orientation_error: torch.Tensor | None = None,
    finger_joint_error: torch.Tensor | None = None,
    wrist_linear_velocity_error: torch.Tensor | None = None,
    wrist_angular_velocity_error: torch.Tensor | None = None,
    finger_velocity_error: torch.Tensor | None = None,
    joint_target_acceleration_absolute: torch.Tensor | None = None,
    joint_target_acceleration_relative: torch.Tensor | None = None,
    contact_event_score: torch.Tensor | None = None,
    contact_distance_score: torch.Tensor | None = None,
    flashchord_wrench_support: torch.Tensor | None = None,
    flashchord_missed_contact: torch.Tensor | None = None,
    flashchord_unintended_contact: torch.Tensor | None = None,
    reward_extensions: RewardExtensions = RewardExtensions(),
    parameters: RewardParameters = RewardParameters(),
    validate: bool = True,
) -> TrackingReward:
    """Compute enabled reward terms and their weighted density in native Torch.

    Object tracking shapes each object independently before equal averaging.
    Hand errors have the shapes of ``hand_tracking_scores``; the joint-target accelerations are
    mean squared costs per environment.
    An optional per-row mask gates object contributions, preserving raw terms for diagnostics.
    ``validate=False`` skips the device-reading input checks; the environment's
    per-row isolation replaces non-finite inputs before it gets here.
    """
    weights = reward_weights_from_mapping(weights)
    action = _array(raw_action, "raw_action", 2)
    batch_size = action.shape[0]
    if validate and not torch.isfinite(action).all():
        raise ValueError("raw_action must be finite")
    if failed.shape != (batch_size,) or failed.dtype != torch.bool:
        raise ValueError("failed must be boolean with shape (B,)")
    zero = action.new_zeros(batch_size)

    object_keypoint = None
    if weights["object_keypoint"] > 0:
        points = _error(keypoint_residuals, "keypoint_residuals", 3, batch_size, validate)
        point_distance = _group_means(torch.linalg.vector_norm(points, dim=-1), object_point_counts)
        object_keypoint = torch.exp(-point_distance / parameters.object_keypoint_scale_m).mean(-1)
    object_linear_velocity = None
    if weights["object_linear_velocity"] > 0:
        lin = _error(
            object_linear_velocity_error, "object_linear_velocity_error", (2, 3), batch_size,
            validate,
        )
        object_linear_velocity = torch.exp(
            -lin.square().sum(dim=-1) / parameters.object_linear_velocity_scale_m_s**2
        )
        if object_linear_velocity.ndim == 2:
            object_linear_velocity = object_linear_velocity.mean(-1)
    object_angular_velocity = None
    if weights["object_angular_velocity"] > 0:
        ang = _error(
            object_angular_velocity_error, "object_angular_velocity_error", (2, 3), batch_size,
            validate,
        )
        object_angular_velocity = torch.exp(
            -ang.square().sum(dim=-1) / parameters.object_angular_velocity_scale_rad_s**2
        )
        if object_angular_velocity.ndim == 2:
            object_angular_velocity = object_angular_velocity.mean(-1)
    object_joint = None
    if reward_extensions.object_joint_weight > 0.0:
        if object_joint_error_rad is None:
            raise ValueError("object joint reward requires hinge angle errors")
        joint_error = _array(object_joint_error_rad, "object_joint_error_rad", 2)
        if joint_error.shape[0] != action.shape[0] or (
            validate and not torch.isfinite(joint_error).all()
        ):
            raise ValueError("object joint errors must be finite and match reward batch")
        if joint_error.shape[1]:
            object_joint = torch.exp(
                -joint_error.abs().mean(dim=-1) / reward_extensions.object_joint_scale_rad
            )
        else:
            # A rigid object satisfies the absent joint-tracking constraint.
            object_joint = torch.ones_like(action[:, 0])
    object_orientation = None
    if reward_extensions.object_orientation_weight > 0.0:
        if object_orientation_error_rad is None:
            raise ValueError("object orientation reward requires per-part angle errors")
        part_error = _array(object_orientation_error_rad, "object_orientation_error_rad", 2)
        if part_error.shape[0] != action.shape[0] or part_error.shape[1] == 0 or (
            validate and not (torch.isfinite(part_error) & (part_error >= 0)).all()
        ):
            raise ValueError("part angle errors must be finite, nonnegative and match reward batch")
        object_orientation = torch.exp(
            -_group_means(part_error, object_part_counts)
            / reward_extensions.object_orientation_scale_rad
        ).mean(-1)
    hand_errors = {
        name: _error(value, name, ndim, batch_size, validate)
        for name, value, ndim in (
            ("wrist_position_error", wrist_position_error, 3),
            ("wrist_orientation_error", wrist_orientation_error, 2),
            ("finger_joint_error", finger_joint_error, 2),
            ("wrist_linear_velocity_error", wrist_linear_velocity_error, 3),
            ("wrist_angular_velocity_error", wrist_angular_velocity_error, 3),
            ("finger_velocity_error", finger_velocity_error, 2),
        )
        if name in reward_extensions.hand_errors
    }
    robot_terms = hand_tracking_scores(reward_extensions.hand_tracking, hand_errors)
    for name, cost in (
        ("absolute", joint_target_acceleration_absolute),
        ("relative", joint_target_acceleration_relative),
    ):
        if name in reward_extensions.joint_target_acceleration:
            name = f"joint_target_acceleration_{name}"
            if cost is None:
                raise ValueError(f"enabled reward requires the {name} cost")
            robot_terms[name] = -_nonnegative_term(cost, batch_size, name, validate)
    contact_event = contact_distance = None
    if reward_extensions.contact_event_weight > 0.0:
        if contact_event_score is None:
            raise ValueError("contact event reward requires a computed event score")
        contact_event = _score(
            contact_event_score, action.shape[0], "contact_event_score", validate
        )
    if reward_extensions.contact_distance_weight > 0.0:
        if contact_distance_score is None:
            raise ValueError("contact distance reward requires a computed distance score")
        contact_distance = _score(
            contact_distance_score, action.shape[0], "contact_distance_score", validate
        )
    action_l2 = None
    if weights["action_l2"] > 0:
        action_l2 = torch.exp(-action.square().mean(dim=-1) / parameters.action_l2_scale**2)
    action_out_of_bounds = None
    if weights["action_out_of_bounds"] > 0:
        out = (action.abs() - 1.0).clamp_min(0).sum(dim=-1)
        action_out_of_bounds = torch.exp(-out / parameters.action_out_of_bounds_scale)
    constant_baseline = torch.ones_like(zero) if weights["constant_baseline"] > 0 else None
    early_termination = torch.where(failed, parameters.failure_penalty, 0.0)
    object_tracking = _add_weighted(None, (
        (weights["object_keypoint"], object_keypoint),
        (weights["object_linear_velocity"], object_linear_velocity),
        (weights["object_angular_velocity"], object_angular_velocity),
        (reward_extensions.object_joint_weight, object_joint),
        (reward_extensions.object_orientation_weight, object_orientation),
    ))
    if object_tracking_mask is not None:
        if object_tracking_mask.shape != (batch_size,) or object_tracking_mask.dtype != torch.bool:
            raise ValueError("object_tracking_mask must be boolean with shape (B,)")
        if object_tracking is not None:
            object_tracking = torch.where(object_tracking_mask, object_tracking, 0.0)
    total = _add_weighted(object_tracking, (
        (weights["action_l2"], action_l2),
        (weights["action_out_of_bounds"], action_out_of_bounds),
        (weights["constant_baseline"], constant_baseline),
        (reward_extensions.contact_event_weight, contact_event),
        (reward_extensions.contact_distance_weight, contact_distance),
    ))
    total = early_termination if total is None else total + early_termination
    for name, weight in reward_extensions.robot_weights.items():
        total = total + weight * robot_terms[name]
    flashchord = {}
    if reward_extensions.contact_flashchord_active:
        # Added only when enabled, so the reward without it is the same expression as before.
        for name, value, weight in zip(
            FLASHCHORD_REWARD_TERMS,
            (flashchord_wrench_support, flashchord_missed_contact, flashchord_unintended_contact),
            reward_extensions.contact_flashchord.weights,
            strict=True,
        ):
            if weight == 0:
                continue
            if value is None:
                raise ValueError("FlashCHORD contact reward requires its computed terms")
            flashchord[name] = (
                _score(value, batch_size, name, validate) if name.endswith("support") else (
                    _nonnegative_term(value, batch_size, name, validate)
                )
            )
            total = total + weight * flashchord[name]
    return TrackingReward(
        object_keypoint=object_keypoint,
        object_linear_velocity=object_linear_velocity,
        object_angular_velocity=object_angular_velocity,
        action_l2=action_l2,
        action_out_of_bounds=action_out_of_bounds,
        constant_baseline=constant_baseline,
        early_termination=early_termination,
        contact_event=contact_event,
        contact_distance=contact_distance,
        object_joint=object_joint,
        object_orientation=object_orientation,
        robot_terms=robot_terms,
        total=total,
        **flashchord,
    )


def _add_weighted(total, terms):
    """Add ``weight * value`` in the given order; ``None`` stands for a disabled term."""
    for weight, value in terms:
        if value is not None:
            total = weight * value if total is None else total + weight * value
    return total


def _group_means(values, counts):
    if counts is None:
        return values.mean(-1, keepdim=True)
    if sum(counts) != values.shape[-1] or any(n <= 0 for n in counts):
        raise ValueError("object groups must partition tracking values")
    return torch.stack([group.mean(-1) for group in values.split(counts, dim=-1)], dim=-1)


def _array(value: torch.Tensor, name: str, ndim: int | tuple[int, ...]) -> torch.Tensor:
    result = value
    if result.ndim not in (ndim if isinstance(ndim, tuple) else (ndim,)):
        raise ValueError(f"{name} must have {ndim} dimensions")
    return result


def _error(
    value: torch.Tensor | None, name: str, ndim: int | tuple[int, ...], batch_size: int,
    validate: bool = True,
) -> torch.Tensor:
    if value is None:
        raise ValueError(f"enabled reward requires {name}")
    result = _array(value, name, ndim)
    if result.shape[0] != batch_size or (validate and not torch.isfinite(result).all()):
        raise ValueError(f"{name} must be finite and match reward batch")
    return result


def _nonnegative_term(
    value: torch.Tensor, batch_size: int, name: str, validate: bool = True,
) -> torch.Tensor:
    if value.shape != (batch_size,) or (
        validate and not (torch.isfinite(value) & (value >= 0)).all()
    ):
        raise ValueError(f"{name} must be finite and nonnegative for every environment")
    return value


def _score(value: torch.Tensor, batch_size: int, name: str, validate: bool = True) -> torch.Tensor:
    result = value
    if result.shape != (batch_size,) or (
        validate and not (torch.isfinite(result) & (result >= 0) & (result <= 1)).all()
    ):
        raise ValueError(f"{name} must be finite and in [0, 1] for every environment")
    return result
