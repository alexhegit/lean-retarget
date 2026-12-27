"""Robot coordinates of an action scene: scalar joints and servo-driven free (pose) joints.

An action vector has the qpos layout of the robot: a position target per scalar joint and a
world pose target ``[x, y, z, qw, qx, qy, qz]`` per pose joint. Its tangent has the qvel
layout. ``difference`` and ``integrate`` agree with ``mj_differentiatePos`` and
``mj_integratePos``: a pose joint differs by its world translation and the body-frame
rotation vector ``Log(R_b^T R_a)``. On scalar joints they are plain subtraction and addition.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

SERVO_GAINS = ("kp_translation", "kd_translation", "kp_rotation", "kd_rotation")


@dataclass(frozen=True)
class PoseJoint:
    """A free joint commanded by its world pose through an explicit SE(3) spring-damper."""

    name: str
    qpos: int
    dof: int
    gains: tuple[float, float, float, float]  # kp_t, kd_t, kp_r, kd_r


class Layout:
    """Columns of every robot joint of one model; the model holds only robot joints."""

    def __init__(self, model, pose_servos=None):
        pose_servos = pose_servos or {}
        scalar_q, scalar_v, poses = [], [], []
        translation = np.zeros(model.nv, dtype=bool)
        free, hinge, slide = (
            int(mujoco.mjtJoint.mjJNT_FREE),
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        )
        for j in range(model.njnt):
            kind = int(model.jnt_type[j])
            q, v = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])
            if kind == free:
                name = model.joint(j).name
                if name not in pose_servos:
                    raise ValueError(f"free robot joint {name!r} has no pose servo")
                gains = tuple(float(pose_servos[name][key]) for key in SERVO_GAINS)
                if not all(np.isfinite(gains)) or min(gains) <= 0:
                    raise ValueError(f"pose servo gains of {name!r} must be positive")
                poses.append(PoseJoint(name, q, v, gains))
                translation[v : v + 3] = True
            elif kind in (hinge, slide):
                scalar_q.append(q)
                scalar_v.append(v)
                translation[v] = kind == slide
            else:
                raise ValueError("robot joints must be hinge, slide or servo-driven free joints")
        if set(pose_servos) - {p.name for p in poses}:
            raise ValueError("pose servos name joints missing from the model")
        self.nq, self.nv = model.nq, model.nv
        self.scalar_q = np.asarray(scalar_q, dtype=np.intp)
        self.scalar_v = np.asarray(scalar_v, dtype=np.intp)
        self.poses = tuple(poses)
        self.translation_dofs = translation
        # Scalar-only robots keep their arrays untouched, bit for bit.
        self.identity = not poses and np.array_equal(self.scalar_q, np.arange(self.nq))

    def difference(self, a, b):
        """Tangent ``a ⊖ b`` of two qpos-layout arrays."""
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if self.identity:
            return a - b
        out = np.empty((*np.broadcast_shapes(a.shape, b.shape)[:-1], self.nv))
        out[..., self.scalar_v] = a[..., self.scalar_q] - b[..., self.scalar_q]
        for p in self.poses:
            q, v = p.qpos, p.dof
            out[..., v : v + 3] = a[..., q : q + 3] - b[..., q : q + 3]
            out[..., v + 3 : v + 6] = quat_log(
                quat_multiply(quat_conjugate(b[..., q + 3 : q + 7]), a[..., q + 3 : q + 7])
            )
        return out

    def integrate(self, q, dv):
        """``q ⊕ dv``: add translations, right-multiply ``Exp(dv)`` onto pose orientations."""
        q, dv = np.asarray(q, dtype=np.float64), np.asarray(dv, dtype=np.float64)
        if self.identity:
            return q + dv
        out = np.array(np.broadcast_to(q, (*dv.shape[:-1], self.nq)), dtype=np.float64)
        out[..., self.scalar_q] += dv[..., self.scalar_v]
        for p in self.poses:
            a, v = p.qpos, p.dof
            out[..., a : a + 3] += dv[..., v : v + 3]
            out[..., a + 3 : a + 7] = quat_normalize(
                quat_multiply(out[..., a + 3 : a + 7], quat_exp(dv[..., v + 3 : v + 6]))
            )
        return out

    def local(self, u, anchor):
        """Coordinates of ``u`` in a chart at ``anchor``: scalar values as is, poses ``u ⊖ anchor``.

        Linear combinations whose coefficients sum to zero (finite differences) give the same
        result as on tangent differences, and stay bitwise unchanged on scalar joints.
        """
        u = np.asarray(u, dtype=np.float64)
        if self.identity:
            return u
        out = self.difference(u, anchor)
        out[..., self.scalar_v] = u[..., self.scalar_q]
        return out

    def tangent_values(self, u):
        """Scalar target values per dof and zero on pose dofs, for step bounds."""
        return self.local(u, u)

    def dof_ranges(self, ranges):
        """Per-dof bounds of qpos-column ranges; pose dofs are unbounded."""
        ranges = np.asarray(ranges, dtype=np.float64)
        if self.identity:
            return ranges
        out = np.tile([-np.inf, np.inf], (self.nv, 1))
        out[self.scalar_v] = ranges[self.scalar_q]
        return out

    def servo_arrays(self):
        """Native arguments: qpos and dof address per pose joint, and its four gains."""
        joints = np.asarray([[p.qpos, p.dof] for p in self.poses], dtype=np.int32).reshape(-1, 2)
        gains = np.asarray([p.gains for p in self.poses], dtype=np.float64).reshape(-1, 4)
        return np.ascontiguousarray(joints), np.ascontiguousarray(gains)


def servo_force(layout, qpos, qvel, target, qfrc):
    """Write every pose servo's generalized force into ``qfrc`` (h2r's control law).

    ``F = kp_t (p* - p) - kd_t v`` in the world frame and ``tau = kp_r e - kd_r w`` in the
    hand frame, with ``e`` the shortest rotation from the current to the target orientation.
    """
    relative, error = np.empty(4), np.empty(3)
    for p in layout.poses:
        q, v = p.qpos, p.dof
        kp_t, kd_t, kp_r, kd_r = p.gains
        quat = qpos[q + 3 : q + 7] / np.linalg.norm(qpos[q + 3 : q + 7])
        mujoco.mju_mulQuat(relative, quat * [1, -1, -1, -1], target[q + 3 : q + 7])
        if relative[0] < 0:
            relative = -relative
        mujoco.mju_quat2Vel(error, relative, 1.0)
        qfrc[v : v + 3] = kp_t * (target[q : q + 3] - qpos[q : q + 3]) - kd_t * qvel[v : v + 3]
        qfrc[v + 3 : v + 6] = kp_r * error - kd_r * qvel[v + 3 : v + 6]


def dof_coefficients(model, layout):
    """Per-dof stiffness, velocity coefficient, implicit damping and target gain.

    A scalar dof takes its joint stiffness and damping plus its unit-gear position actuator;
    implicitfast integrates both damping terms. A pose dof takes its servo gains; the servo
    damping is explicit and stays out of the implicit factor. Constraint terms are added later.
    """
    if model.na or np.any(model.actuator_dyntype != mujoco.mjtDyn.mjDYN_NONE):
        raise ValueError("action dynamics require actuators without activation")
    if model.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST:
        raise ValueError("action dynamics require the implicitfast integrator")
    n = model.nv
    stiffness, velocity, implicit, gain = (np.full(n, np.nan) for _ in range(4))
    for a in range(model.nu):
        joint = int(model.actuator_trnid[a, 0])
        if (
            model.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT
            or int(model.jnt_type[joint])
            not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
            or model.actuator_gaintype[a] != mujoco.mjtGain.mjGAIN_FIXED
            or model.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_AFFINE
            or model.actuator_gear[a, 0] != 1
        ):
            raise ValueError("action dynamics require unit-gear scalar position actuators")
        d = int(model.jnt_dofadr[joint])
        if np.isfinite(gain[d]):
            raise ValueError("action dynamics require one actuator per scalar dof")
        stiffness[d] = model.jnt_stiffness[joint] - model.actuator_biasprm[a, 1]
        velocity[d] = model.dof_damping[d] - model.actuator_biasprm[a, 2]
        implicit[d] = velocity[d]
        gain[d] = model.actuator_gainprm[a, 0]
    for p in layout.poses:
        kp_t, kd_t, kp_r, kd_r = p.gains
        joint = model.joint(p.name).id
        if model.jnt_stiffness[joint] or np.any(model.dof_damping[p.dof : p.dof + 6]):
            raise ValueError(f"pose joint {p.name!r} must have no passive stiffness or damping")
        rows = slice(p.dof, p.dof + 6)
        stiffness[rows] = gain[rows] = [kp_t] * 3 + [kp_r] * 3
        velocity[rows] = [kd_t] * 3 + [kd_r] * 3
        implicit[rows] = 0.0
    if not np.isfinite(gain).all():
        raise ValueError("every robot dof needs a position actuator or a pose servo")
    return np.ascontiguousarray(np.stack((stiffness, velocity, implicit, gain)))


def quat_conjugate(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_normalize(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_multiply(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_log(q):
    """Rotation vector of the shortest rotation equal to unit-ish quaternion ``q``."""
    q = np.where(q[..., :1] < 0, -q, q)
    vector = q[..., 1:]
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2 * np.arctan2(norm, q[..., :1])
    safe = np.where(norm > 1e-12, norm, 1.0)
    small = 2 * vector / np.maximum(q[..., :1], 1e-300)
    return np.where(norm > 1e-12, vector / safe * angle, small)


def quat_exp(w):
    angle = np.linalg.norm(w, axis=-1, keepdims=True)
    safe = np.where(angle > 1e-12, angle, 1.0)
    axis = np.where(angle > 1e-12, w / safe, 0.5 * w)
    sine = np.where(angle > 1e-12, np.sin(angle / 2), 1.0)
    return np.concatenate((np.cos(angle / 2), axis * sine), axis=-1)
