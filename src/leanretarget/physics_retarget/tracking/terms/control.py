"""Residual control shared by tracking and deployment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


def position_targets_limited(program) -> bool:
    """Inherit target limits from the effective scene, including h2r's defaults."""
    import mujoco

    from leanretarget.scene.mujoco_scene import position_targets_limited as model_limits

    return model_limits(mujoco.MjModel.from_xml_path(str(program.scene_xml)))


def position_control_model(program, model_file=None):
    """Check the compiled scene used by training or playback against its target policy."""
    import mujoco

    from leanretarget.contracts.reference import POSE_UNIT
    from leanretarget.scene.mujoco_scene import position_targets_limited as model_limits

    model = mujoco.MjModel.from_xml_path(str(model_file or program.scene_xml))
    limited = model_limits(model)
    joints = tuple(model.joint(int(i)).name for i in model.actuator_trnid[:, 0])
    # Pose joints are driven by their servo, every other robot joint by one actuator. A parked
    # hand keeps its actuators, interleaved in MJCF joint order.
    units = zip(program.robot_joint_names, program.robot_joint_units, strict=True)
    scalar = tuple(name for name, unit in units if unit != POSE_UNIT)
    parked = {
        name for name, unit in zip(
            program.parked_joint_names, program.parked_joint_units, strict=True
        ) if unit != POSE_UNIT
    }
    if tuple(name for name in joints if name not in parked) != scalar or (
        set(joints) != set(scalar) | parked
    ):
        raise ValueError("position actuator order differs from the task program")
    return model, limited


def actuator_indices(model, joint_names):
    """The actuator of each named joint, in the given order."""
    import numpy as np

    row = {model.joint(int(j)).name: i for i, j in enumerate(model.actuator_trnid[:, 0])}
    return np.asarray([row[name] for name in joint_names], dtype=np.int64)


# Hydra groups of control.target_lpf and the robot joint groups they filter.
TARGET_LPF_GROUPS = {"arm": "wrist", "fingers": "hand"}


@dataclass(frozen=True, slots=True)
class ActionScaleOptions:
    """Method-local residual scales and target filters for joint position control.

    ``joint_scales`` is either the robot config's grouped form (``arm: {translation,
    rotation}``, ``fingers``, ``joint_overrides``) or one value per action name, as a task
    spec saves it. ``target_lpf_hz`` holds the cutoff of each enabled group in
    ``TARGET_LPF_GROUPS``; an absent group is not filtered.
    """

    joint_scales: Mapping[str, object] | None = None
    mode: str = "joint_position_residual"
    target_lpf_hz: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if self.mode != "joint_position_residual":
            raise ValueError(f"control mode must be joint_position_residual, got {self.mode}")
        for group, hz in (self.target_lpf_hz or {}).items():
            if group not in TARGET_LPF_GROUPS:
                raise ValueError(f"target_lpf groups are {sorted(TARGET_LPF_GROUPS)}, got {group}")
            if isinstance(hz, bool) or not isinstance(hz, (int, float)) or not 0 < hz < np.inf:
                raise ValueError(f"target_lpf.{group}.cutoff_hz must be positive and finite")

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "ActionScaleOptions":
        """Parse a Hydra control mapping; ``target_lpf.<group>`` is ``{enabled, cutoff_hz}``."""
        value = dict(value)
        groups = value.pop("target_lpf", None) or {}
        cutoffs = {}
        for group, item in groups.items():
            if not isinstance(item, Mapping) or set(item) != {"enabled", "cutoff_hz"}:
                raise ValueError(f"target_lpf.{group} requires enabled and cutoff_hz")
            if not isinstance(item["enabled"], bool):
                raise ValueError(f"target_lpf.{group}.enabled must be a boolean")
            if item["enabled"]:
                cutoffs[group] = item["cutoff_hz"]
        return cls(**value, target_lpf_hz=cutoffs or None)


def build_action_scale_contract(
    joint_names: Sequence[str],
    joint_units: Sequence[str],
    arm_joints: Sequence[str],
    options: ActionScaleOptions,
) -> tuple[np.ndarray, dict[str, object]]:
    """Name every action and give it a residual scale, in robot joint order.

    A scalar joint is one action named after it; a pose joint is six, its world translation
    and body-frame rotation (``<joint>/x`` ... ``/rz``).
    """
    from types import SimpleNamespace

    from leanretarget.kinematic_retarget.robot_assets import is_grouped_scale, resolve_dof_scales
    from leanretarget.physics_retarget.tracking.terms.joint_layout import dof_names

    names, units = tuple(joint_names), tuple(joint_units)
    if options.joint_scales is None:
        raise ValueError("joint position control requires explicit named joint_scales")
    if not names or len(set(names)) != len(names):
        raise ValueError("action scales need distinct robot joint names")
    action_names = dof_names(names, units)
    if is_grouped_scale(options.joint_scales):
        robot = SimpleNamespace(joint_names=names, joint_units=units)
        scales = np.asarray(
            resolve_dof_scales(
                {"joint_scale": options.joint_scales}, {"robot": robot}, names, units, arm_joints
            ),
            dtype=np.float64,
        )
    else:
        # One profile per hand model holds both hands; a single-hand robot uses its own joints.
        if set(action_names) - set(options.joint_scales):
            raise ValueError("joint_scales must cover the action names")
        if any(
            isinstance(options.joint_scales[name], bool)
            or not isinstance(options.joint_scales[name], (int, float))
            for name in action_names
        ):
            raise ValueError("joint residual scales must be numbers")
        scales =np.asarray([options.joint_scales[name] for name in action_names], dtype=np.float64)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("joint residual scales must be finite and positive")
    return scales, {
        "control_mode": "joint_position_residual",
        "joint_order": list(names),
        "action_names": list(action_names),
        "joint_scales": dict(zip(action_names, scales.tolist(), strict=True)),
        "raw_clip": [-1.0, 1.0],
        "base": "reference_robot_q",
        # Unfiltered contracts keep their earlier form, so their checkpoints still load.
        **({
            "target_lpf_hz": {group: float(hz) for group, hz in options.target_lpf_hz.items()},
            "composition": "target = target_lpf(reference_robot_q + clip(action, -1, 1) * scale)",
        } if options.target_lpf_hz else {
            "composition": "target = reference_robot_q + clip(action, -1, 1) * scale",
        }),
    }


class TargetLowPass:
    """First-order EMA on the sent q-layout targets, one update per policy step.

    ``y_k = y_{k-1} + alpha * (u_k - y_{k-1})`` in each joint's tangent space: plain EMA for
    scalar joints, world translation and body-frame rotation for pose joints. Columns of
    unfiltered groups pass ``u_k`` through unchanged.
    """

    def __init__(self, layout, alpha, filtered_q) -> None:
        self.layout, self.alpha, self.filtered_q = layout, alpha, filtered_q

    def __call__(self, targets, previous):
        import torch

        step = self.alpha * self.layout.difference(targets, previous)
        return torch.where(self.filtered_q, self.layout.integrate(previous, step), targets)


def target_low_pass(program, layout) -> TargetLowPass | None:
    """The task's target filter on the layout's device, or ``None`` when no group is enabled."""
    import torch

    cutoffs = program.action_contract.get("target_lpf_hz")
    if not cutoffs:
        return None
    device = layout.scalar_q.device
    alpha = torch.zeros(layout.nv, device=device)
    filtered_q = torch.zeros(layout.nq, dtype=torch.bool, device=device)
    columns = {name: i for i, name in enumerate(program.robot_joint_names)}
    for group, hz in cutoffs.items():
        joints = [columns[name] for name in program.robot_joint_groups[TARGET_LPF_GROUPS[group]]]
        alpha[layout.v_indices(joints)] = float(-np.expm1(-2 * np.pi * hz / program.task_fps))
        filtered_q[layout.q_indices(joints)] = True
    return TargetLowPass(layout, alpha, filtered_q)


def residual_position_targets(
    actions: np.ndarray,
    reference_targets: np.ndarray,
    ctrl_range: np.ndarray,
    residual_scale: float | Sequence[float] | np.ndarray,
    *,
    target_limited: bool = True,
) -> np.ndarray:
    """Compose bounded residuals with references, optionally limiting the total target.

    Args:
        actions: Batch of normalized actions with shape ``(B, A)``.
        reference_targets: Reference position targets with shape ``(B, A)``.
        ctrl_range: Actuator lower and upper limits with shape ``(A, 2)``.
        residual_scale: Maximum position residual applied to a unit action, either
            as a scalar, a vector per action, or a batch of per-action scales.
        target_limited: Apply nominal actuator bounds to the total target.

    Returns:
        Position targets with shape ``(B, A)``.
    """
    action_values = np.asarray(actions, dtype=np.float64)
    references = np.asarray(reference_targets, dtype=np.float64)
    limits = np.asarray(ctrl_range, dtype=np.float64)
    if action_values.ndim != 2 or references.shape != action_values.shape:
        raise ValueError("actions and reference_targets must have the same two-dimensional shape")
    if limits.shape != (action_values.shape[1], 2):
        raise ValueError("ctrl_range must have one lower/upper pair per action")
    if not np.isfinite(action_values).all() or not np.isfinite(references).all():
        raise ValueError("actions and reference_targets must be finite")
    if not np.isfinite(limits).all() or np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError("ctrl_range must contain finite ordered bounds")
    scales = np.asarray(residual_scale, dtype=np.float64)
    if scales.ndim == 0:
        if not np.isfinite(scales) or scales <= 0.0:
            raise ValueError("residual_scale must be finite and positive")
    elif (
        scales.shape not in {(action_values.shape[1],), action_values.shape}
        or not np.isfinite(scales).all()
        or np.any(scales <= 0.0)
    ):
        raise ValueError("residual_scale must be one finite positive value per action")
    residual = np.clip(action_values, -1.0, 1.0) * scales
    targets = references + residual
    return np.clip(targets, limits[:, 0], limits[:, 1]) if target_limited else targets
