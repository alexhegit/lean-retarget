"""Action-retarget problem: scene, reference and action semantics in one object."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np

from leanretarget.action_retarget.layout import Layout


@dataclass
class ActionProblem:
    """Contact-free robot scene with prescribed objects and its tracking reference.

    ``part_pose`` holds the object poses on the physics-substep clock, including the final
    state; they are saved with the result and do not affect the robot. ``scene_xml`` is
    ``None`` for derived problems compiled from the full scene without writing a file. Pose
    targets occupy seven qpos columns and six tangent DOFs. Component indices, tracking
    (position, velocity) and smoothing scales and ``finger_dofs`` are in DOF order; the
    tracked DOFs are those of ``component_indices``. ``wrist_frames`` and
    ``fingertip_points`` are only for task-space diagnostics.
    """

    model: mujoco.MjModel
    scene_xml: Path | None
    timestamps: np.ndarray
    reference_q: np.ndarray
    reference_dq: np.ndarray
    nominal_controls: np.ndarray
    control_substeps: np.ndarray
    component_indices: tuple[np.ndarray, ...]
    action_names: tuple[str, ...]
    action_units: tuple[str, ...]
    action_ranges: np.ndarray
    part_names: tuple[str, ...]
    part_pose: np.ndarray
    action_joint_names: tuple[str, ...]
    joint_position_scales: np.ndarray | None = None
    layout: Layout | None = None  # Defaults to that of a robot without pose joints.
    parked_joint_names: tuple[str, ...] = ()
    # Position tracking: weight / scale**2 per DOF (m or rad).
    tracking_scales: np.ndarray | None = None
    # Velocity tracking: weight / scale**2 per DOF (m/s or rad/s).
    velocity_scales: np.ndarray | None = None
    # Mask of the finger DOFs; the remaining DOFs of a robot tree are its arm (or body).
    finger_dofs: np.ndarray | None = None
    # Per tracked component: (body id, xyz in the body, wxyz in the body).
    wrist_frames: tuple = ()
    # Per tracked component: (body ids, xyz in each body) of its fingertip points.
    fingertip_points: tuple = ()

    def __post_init__(self):
        if self.layout is None:
            self.layout = Layout(self.model)

    @cached_property
    def ctrl_columns(self):
        """Map MuJoCo actuators to columns of the robot target."""
        return self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]].astype(np.int32)

    @property
    def control_mode(self):
        if self.layout.poses:
            return np.where(np.asarray(self.action_units) == "pose_wxyz", "pose", "position")
        return np.asarray("position")
