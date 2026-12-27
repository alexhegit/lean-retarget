"""Geometric whole-body IK. No simulation steps: only FK, Jacobians and collision queries."""

import logging
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.transform import Rotation

from leanretarget.kinematic_retarget.neutral_pose import (
    joint_position_limits,
    neutral_joint_positions,
)

LOG = logging.getLogger(__name__)


@dataclass
class BasePoseOptions:
    device: str
    distances_m: list[float]
    yaw_offsets_deg: list[float]
    uniform_samples: int
    fit_iterations: int
    wrist_orientation_scale_m_per_rad: float
    torso_neutral_weight: float
    arm_neutral_weight: float
    worst_frame_fraction: float
    torso_score_weight: float
    arm_margin_score_weight: float
    arm_margin_rad: float
    max_attempts: int
    search_enabled: bool
    distance_m: float

    def __post_init__(self):
        if not isinstance(self.search_enabled, bool):
            raise ValueError("base_pose.search_enabled must be boolean")
        if not self.search_enabled and (
            not np.isfinite(self.distance_m) or self.distance_m <= 0
        ):
            raise ValueError("base_pose.distance_m must be finite and positive")
        for name in ("uniform_samples", "fit_iterations", "max_attempts"):
            count = getattr(self, name)
            if type(count) is not int or count < 1:
                raise ValueError(f"base_pose.{name} must be a positive integer")
        if self.device not in {"cpu", "cuda"} and not (
            self.device.startswith("cuda:") and self.device[5:].isdigit()
        ):
            raise ValueError("base_pose.device must be cpu, cuda or cuda:<index>")
        if (
            not self.distances_m
            or not np.all(np.isfinite(self.distances_m))
            or min(self.distances_m) <= 0
        ):
            raise ValueError("Base candidate distances must be finite and positive")
        if not self.yaw_offsets_deg or not np.all(np.isfinite(self.yaw_offsets_deg)):
            raise ValueError("Base pose requires finite yaw offsets")
        if not 0 < self.worst_frame_fraction <= 1:
            raise ValueError("base_pose.worst_frame_fraction must be in (0, 1]")
        for name in (
            "wrist_orientation_scale_m_per_rad",
            "torso_neutral_weight",
            "arm_neutral_weight",
            "torso_score_weight",
            "arm_margin_score_weight",
            "arm_margin_rad",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid base_pose.{name}: {value}")


def _box_qp(hessian, gradient, low, high):
    n = len(low)
    delta = np.zeros(n)
    scratch = np.empty((n, n + 7))
    rank = mujoco.mju_boxQP(
        delta, scratch, None, np.ascontiguousarray(hessian), gradient, low, high
    )
    if rank < 0:
        raise RuntimeError("lean_ik box QP failed")
    return delta


def _step_qp(hessian, gradient, low, high, rows, bounds):
    """Bounded GN step with linearized contact distances and exact nonlinear acceptance."""
    delta = _box_qp(hessian, gradient, low, high)
    if not len(rows) or np.all(rows @ delta >= bounds - 1e-8):
        return delta
    # For A*d >= b, d = H^-1 (A.T*y - g). The dual has only box constraints.
    # Bound the contact multipliers (elastic linearization) and regularize
    # coincident contact normals. True joint bounds and distances are checked in fit().
    eye = np.eye(len(low))
    constraints = np.vstack((rows, eye, -eye))
    limits = np.r_[bounds, low, -high]
    factor = cho_factor(hessian)
    directions = cho_solve(factor, constraints.T)
    free = cho_solve(factor, -gradient)
    dual = constraints @ directions
    dual.flat[:: len(dual) + 1] += 1e-9
    upper = np.full(len(limits), np.inf)
    upper[: len(rows)] = 1000.0
    multipliers = _box_qp(dual, constraints @ free - limits, np.zeros(len(limits)), upper)
    return np.clip(free + directions @ multipliers, low, high)


class TaskRobot:
    """The robot in the task model: sets its positions and reads MuJoCo's contacts.

    Needs ``model``, ``data``, ``world`` (qpos of every frame), ``qpos`` (the robot's qpos
    addresses) and ``robot_geom`` (a mask over the model's geoms).
    """

    def forward(self, frame, q):
        self.data.qpos[:] = self.world[frame]
        self.data.qpos[self.qpos] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)

    def contacts(self):
        contact = self.data.contact
        idx = np.flatnonzero(self.robot_geom[contact.geom].any(axis=1))
        return idx, contact.dist[idx]

    def minimum_distance(self):
        return self.contacts()[1].min(initial=np.inf)


class BasePlacement(TaskRobot):
    def __init__(self, opts, model, world, semantics, robot, frames, points, wrists):
        self.opts, self.model, self.world = opts, model, world
        self.base_pose = BasePoseOptions(**opts.base_pose)
        components = robot.components
        self.data = mujoco.MjData(model)
        self.names = list(semantics["joint_names"])
        joints = [model.joint(n) for n in self.names]
        self.qpos = np.array([j.qposadr.item() for j in joints])
        self.dofs = np.array([j.dofadr.item() for j in joints])
        self.low, self.high = joint_position_limits(model, self.names, components)

        groups = semantics["joint_groups"]
        self.base = self.indices(groups["base"]["joints"])
        self.torso = self.indices(groups["body"]["joints"])
        if groups["base"]["kind"] != "planar" or len(self.base) != 3:
            raise ValueError("lean_ik requires three planar base coordinates (x, y, yaw)")
        hands = [semantics["hands"][components[n].hand_side] for n in sorted(components)]
        self.arms = self.indices([j for h in hands for j in h["arm"]["joints"]])
        self.fingers = self.indices([j for h in hands for j in h["fingers"]["joints"]])
        self.active = np.r_[self.torso, self.arms, self.fingers]
        if sorted(np.r_[self.base, self.active].tolist()) != list(range(len(joints))):
            raise ValueError("Joint groups must partition the complete robot")
        scales = robot.configuration["joint_scales"]["kinematic_retarget"]
        self.velocity_scale = {
            stage: self.joint_scale_vector(scales[f"{stage}_velocity"])
            for stage in ("sequential", "full_traj")
        }
        step = scales["full_traj_step"]
        self.joint_step = self.joint_scale_vector(step)
        units = np.asarray(semantics["joint_units"])
        if step["unit"] not in {"m", "rad"} or np.any(units[self.active] != step["unit"]):
            raise ValueError(
                "kinematic_retarget.full_traj_step.unit must match the active joint units"
            )
        self.points, self.wrists = points, wrists
        self.target_rot = (
            Rotation.from_quat(wrists[..., 3:].reshape(-1, 4), scalar_first=True)
            .as_matrix()
            .reshape(-1, 2, 3, 3)
        )
        self.point_bodies = np.array([model.body(f["body"]).id for f in frames])
        self.offsets = np.array([f["xyz"] for f in frames])
        self.palm_bodies = np.array([model.body(hand["wrist_body"]).id for hand in hands])
        offsets = np.array([hand["wrist_frame_in_body"] for hand in hands])
        self.palm_xyz = offsets[:, :3]
        self.palm_rot = Rotation.from_quat(offsets[:, 3:], scalar_first=True).as_matrix()
        root = model.body_rootid[model.jnt_bodyid[joints[self.base[0]].id]]
        self.robot_geom = model.body_rootid[model.geom_bodyid] == root
        self.jacp = np.empty((3, model.nv))
        self.jacr = np.empty_like(self.jacp)
        self.neutral_pose = neutral_joint_positions(
            model,
            self.names,
            groups["base"]["joints"],
            robot.configuration["neutral_pose"],
            self.low,
            self.high,
        )
        self.torso_ref = self.neutral_pose[self.torso]
        self.placement_indices = np.r_[self.torso, self.arms]
        self.placement_weights = np.r_[
            np.full(len(self.torso), self.base_pose.torso_neutral_weight),
            np.full(len(self.arms), self.base_pose.arm_neutral_weight),
        ]

    def indices(self, names):
        return np.array([self.names.index(n) for n in names], dtype=int)

    def joint_scale_vector(self, spec):
        scale = np.ones(len(self.names))
        for role, indices in (("body", self.torso), ("arm", self.arms), ("fingers", self.fingers)):
            scale[indices] = spec[role]
        for name, value in spec.get("joint_overrides", {}).items():
            j = self.names.index(name)
            if j not in self.active:
                raise ValueError(f"joint_scales.kinematic_retarget override for fixed joint {name}")
            scale[j] = value
        if not np.isfinite(scale).all() or np.min(scale) <= 0:
            raise ValueError("joint_scales.kinematic_retarget must contain finite positive values")
        return scale

    def palms(self):
        rotation = self.data.xmat[self.palm_bodies].reshape(-1, 3, 3)
        return (
            self.data.xpos[self.palm_bodies] + (rotation @ self.palm_xyz[..., None])[..., 0],
            rotation @ self.palm_rot,
        )

    def collision_rows(self, dofs, clearance):
        contact = self.data.contact
        idx, distance = self.contacts()
        rows, bounds = [], []
        for i, d in zip(idx, distance, strict=True):
            c = contact[i]
            row = np.zeros(len(dofs))
            for sign, geom in zip((-1, 1), c.geom, strict=True):
                if self.robot_geom[geom]:
                    mujoco.mj_jac(
                        self.model, self.data, self.jacp, None, c.pos, self.model.geom_bodyid[geom]
                    )
                    row += sign * (c.frame[:3] @ self.jacp)[dofs]
            if np.linalg.norm(row) > 1e-9:
                rows.append(row)
                bounds.append(clearance - d)
        return np.array(rows), np.array(bounds)

    def wrist_cost(self, frame, idx, jacobian):
        dofs = self.dofs[idx]
        xyz, rotation = self.palms()
        orientation = Rotation.from_matrix(
            rotation @ self.target_rot[frame].transpose(0, 2, 1)
        ).as_rotvec()
        scale = self.base_pose.wrist_orientation_scale_m_per_rad
        residual = np.c_[xyz - self.wrists[frame, :, :3], scale * orientation].ravel()
        if not jacobian:
            return residual @ residual
        blocks = []
        for body, point in zip(self.palm_bodies, xyz, strict=True):
            mujoco.mj_jac(self.model, self.data, self.jacp, self.jacr, point, body)
            blocks.extend((self.jacp[:, dofs], scale * self.jacr[:, dofs]))
        matrix = np.vstack(blocks)
        return matrix.T @ matrix, matrix.T @ residual

    def fit(self, frame, q, idx, weight, anchor, iterations):
        q = q.copy()
        tol = self.opts.penetration_tolerance_m
        for _ in range(iterations):
            self.forward(frame, q)
            hessian, gradient = self.wrist_cost(frame, idx, True)
            diff = q[idx] - anchor
            hessian.flat[:: len(idx) + 1] += weight + 1e-5
            gradient += weight * diff
            rows, bounds = self.collision_rows(self.dofs[idx], -0.85 * tol)
            step = _step_qp(
                hessian,
                gradient,
                np.maximum(-0.20, self.low[idx] - q[idx]),
                np.minimum(0.20, self.high[idx] - q[idx]),
                rows,
                bounds,
            )
            if np.max(np.abs(step)) < 1e-5:
                break
            violation = max(0, -self.minimum_distance() - tol)
            cost = self.wrist_cost(frame, idx, False) + weight @ diff**2
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = q.copy()
                candidate[idx] += alpha * step
                self.forward(frame, candidate)
                new_violation = max(0, -self.minimum_distance() - tol)
                if new_violation > max(1e-8, violation - 1e-8):
                    continue
                new_cost = (
                    self.wrist_cost(frame, idx, False) + weight @ (candidate[idx] - anchor) ** 2
                )
                if new_cost < cost or new_violation < violation - 1e-8:
                    q = candidate
                    break
            else:
                break
        return q

    def fit_base_frame(self, frame, q, start_pose):
        opts = self.base_pose
        idx = self.placement_indices
        self.forward(frame, q)
        if self.minimum_distance() < -self.opts.penetration_tolerance_m:
            q = start_pose
        return self.fit(
            frame,
            q,
            idx,
            self.placement_weights,
            self.neutral_pose[idx],
            opts.fit_iterations,
        )

    def score_base(self, base, *, frames):
        idx = self.placement_indices
        start_pose = self.neutral_pose.copy()
        start_pose[self.base] = base
        q = start_pose
        samples, errors, violation = [], [], 0.0
        for frame in frames:
            q = self.fit_base_frame(frame, q, start_pose)
            self.forward(frame, q)
            samples.append(q)
            violation = max(violation, -self.minimum_distance() - self.opts.penetration_tolerance_m)
            errors.append(np.sqrt(self.wrist_cost(frame, idx, False)))
        return self.base_rank(np.stack(samples), errors, violation)

    def base_rank(self, samples, errors, violation):
        opts = self.base_pose
        neutral = self.neutral_pose
        work = np.median(samples[:, self.torso], axis=0)
        arm_margin = np.minimum(
            samples[:, self.arms] - self.low[self.arms],
            self.high[self.arms] - samples[:, self.arms],
        )
        worst_count = max(1, int(len(errors) * opts.worst_frame_fraction))
        score = (
            np.mean(np.sort(errors)[-worst_count:])
            + opts.torso_score_weight * np.mean((samples[:, self.torso] - neutral[self.torso]) ** 2)
            + opts.arm_margin_score_weight * np.mean(arm_margin < opts.arm_margin_rad)
        )
        rank = (violation > 1e-7, violation if violation > 1e-7 else 0.0, score)
        return rank, samples[0], work

    def placement(self, object_roots, extra_frames):
        wrists = self.wrists[:, :, :3]
        span = np.linalg.norm(wrists[:, 0] - wrists[:, 1], axis=1)
        widest = int(span.argmax())
        left = wrists[widest, 0, :2] - wrists[widest, 1, :2]
        yaw = np.arctan2(left[1], left[0]) - np.pi / 2
        center = np.median(wrists.mean(axis=1)[:, :2], axis=0)
        if self.base_pose.search_enabled:
            rank, seed, self.torso_ref, frames = self._search(
                wrists, span, center, yaw, object_roots, extra_frames
            )
            details = dict(sampled_frames=frames.tolist(), score=float(rank[2]))
        else:
            if not np.any(left):
                raise ValueError(f"Widest wrist pair at frame {widest} has no horizontal direction")
            yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
            forward = np.array([np.cos(yaw), np.sin(yaw)])
            base = np.r_[center - self.base_pose.distance_m * forward, yaw]
            if np.any(base < self.low[self.base]) or np.any(base > self.high[self.base]):
                raise ValueError(f"Computed base pose {base.tolist()} is outside the base joint limits")
            seed = self.neutral_pose.copy()
            seed[self.base] = base
            details = dict(heading_frame=widest)
        placement = dict(
            joints=[self.names[j] for j in self.base],
            base_pose=seed[self.base].tolist(),
            torso_joints=[self.names[j] for j in self.torso],
            torso_work_pose=self.torso_ref.tolist(),
            **details,
        )
        LOG.info("lean_ik placement %s", placement)
        return seed, placement

    def _search(self, wrists, span, center, yaw, object_roots, extra_frames):
        opts = self.base_pose
        excursion = np.linalg.norm(wrists - wrists[:1], axis=-1)
        reach = np.linalg.norm(wrists[:, :, None] - object_roots[:, None], axis=-1)
        frames = np.unique(
            np.r_[
                np.linspace(0, len(wrists) - 1, opts.uniform_samples, dtype=int),
                span.argmax(),
                span.argmin(),
                excursion.argmax(axis=0),
                reach.min(axis=2).argmin(axis=0),
                extra_frames,
            ]
        ).astype(int)
        candidates = []
        for offset in opts.yaw_offsets_deg:
            angle = np.arctan2(np.sin(yaw + np.deg2rad(offset)), np.cos(yaw + np.deg2rad(offset)))
            forward = np.array([np.cos(angle), np.sin(angle)])
            for distance in opts.distances_m:
                base = np.r_[center - distance * forward, angle]
                if np.any(base < self.low[self.base]) or np.any(base > self.high[self.base]):
                    continue
                candidates.append(base)
        if not candidates:
            raise ValueError("No placement candidate inside the base joint limits")
        # Generate nearby pairs during placement, then restore the task contact model.
        margins = self.model.geom_margin.copy()
        self.model.geom_margin[:] = np.maximum(margins, 0.003)
        try:
            if opts.device == "cpu":
                results = [self.score_base(base, frames=frames) for base in candidates]
                best = min(results, key=lambda result: result[0])
            else:
                from .placement_gpu import select_base

                best = select_base(self, np.stack(candidates), frames)
        finally:
            self.model.geom_margin[:] = margins
        rank, seed, torso_ref = best
        if rank[0]:
            raise RuntimeError(
                f"No collision-feasible base placement on sampled frames: {rank[1]:g} m excess"
            )
        return rank, seed, torso_ref, frames
