"""Frozen recovery or reference roll-in with external PD assistance per rigid part."""

from __future__ import annotations

import math
from collections.abc import Mapping

_GAINS = ("kp_pos", "kd_pos", "kp_rot", "kd_rot")
_LIMITS = ("max_force_n", "max_torque_nm")


def _voc_gains(voc, label):
    """Validate PD gains (>= 0) and per-axis wrench limits (> 0, or null for none)."""
    if not isinstance(voc, Mapping) or set(voc) != {*_GAINS, *_LIMITS}:
        raise ValueError(f"{label} requires exactly {sorted({*_GAINS, *_LIMITS})}")
    for name, value in voc.items():
        if name in _LIMITS and value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
                or (name in _LIMITS and value == 0)):
            raise ValueError(f"invalid {label}.{name}: {value}")
    return {name: None if value is None else float(value) for name, value in voc.items()}


def _positive_seconds(value, label):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"invalid {label}: {value}")
    return float(value)


def stabilization_options(config):
    """Resolve and validate the optional method-local reset assistance."""
    label = "reset.state_initialization.stabilization"
    if config is None:
        return None
    if not isinstance(config, Mapping) or type(config.get("enabled")) is not bool:
        raise ValueError(f"{label} requires boolean enabled")
    if not config["enabled"]:
        return None
    if set(config) - {"mode", "disable_object_tracking_reward"} != {"enabled", "duration_s", "voc"}:
        raise ValueError(f"{label} requires enabled, mode, duration_s and voc")
    # Saved recipes predating the mode selector used frozen references.
    mode = config.get("mode", "frozen_reference")
    if mode not in {"frozen_reference", "voc_roll_in"}:
        raise ValueError(f"{label}.mode must be frozen_reference or voc_roll_in")
    disable_tracking = config.get("disable_object_tracking_reward", True)
    if type(disable_tracking) is not bool:
        raise ValueError(f"{label}.disable_object_tracking_reward must be boolean")
    return {"enabled": True, "mode": mode,
            "duration_s": _positive_seconds(config["duration_s"], f"{label}.duration_s"),
            "disable_object_tracking_reward": disable_tracking,
            "voc": _voc_gains(config["voc"], f"{label}.voc")}


def voc_curriculum_options(config, max_iterations):
    """Resolve the optional FlashCHORD-style VOC curriculum (``curriculum.voc``) of FlashSAC.

    Returns None when absent or disabled. Otherwise the schedule fractions become
    learner iterations of ``max_iterations``: ``[[iteration, scale], ...]``.
    """
    label = "curriculum.voc"
    if config is None:
        return None
    if not isinstance(config, Mapping) or type(config.get("enabled")) is not bool:
        raise ValueError(f"{label} requires boolean enabled")
    if not config["enabled"]:
        return None
    fields = {"enabled", "schedule", "critic_observation", "reset_hold", "controller"}
    if set(config) != fields:
        raise ValueError(f"{label} requires exactly {sorted(fields)}")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError(f"{label} requires a positive integer training.max_iterations")
    schedule = config["schedule"]
    if (not isinstance(schedule, (list, tuple)) or not schedule
            or any(not isinstance(entry, (list, tuple)) or len(entry) != 2 for entry in schedule)):
        raise ValueError(f"{label}.schedule must be a non-empty list of [fraction, scale]")
    for entry in schedule:
        for value in entry:
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{label}.schedule values must be in [0, 1], got {entry}")
    fractions = [float(fraction) for fraction, _ in schedule]
    if fractions[0] != 0.0 or any(a >= b for a, b in zip(fractions, fractions[1:])):
        raise ValueError(f"{label}.schedule fractions must start at 0.0 and strictly increase")
    iterations = [round(fraction * max_iterations) for fraction in fractions]
    if len(set(iterations)) != len(iterations):
        raise ValueError(
            f"{label}.schedule fractions collide at max_iterations={max_iterations}: {iterations}"
        )
    if type(config["critic_observation"]) is not bool:
        raise ValueError(f"{label}.critic_observation must be boolean")
    hold = config["reset_hold"]
    if (not isinstance(hold, Mapping)
            or set(hold) != {"enabled", "duration_s", "finger_opening"}
            or type(hold["enabled"]) is not bool):
        raise ValueError(
            f"{label}.reset_hold requires boolean enabled, duration_s and finger_opening"
        )
    duration = _positive_seconds(hold["duration_s"], f"{label}.reset_hold.duration_s")
    fingers = hold["finger_opening"]
    if (not isinstance(fingers, Mapping) or set(fingers) != {"enabled", "openness"}
            or type(fingers["enabled"]) is not bool):
        raise ValueError(f"{label}.reset_hold.finger_opening requires boolean enabled and openness")
    openness = fingers["openness"]
    if (isinstance(openness, bool) or not isinstance(openness, (int, float))
            or not math.isfinite(openness) or not 0 <= openness <= 1):
        raise ValueError(f"{label}.reset_hold.finger_opening.openness must be in [0, 1]")
    if fingers["enabled"] and not hold["enabled"]:
        raise ValueError(f"{label}.reset_hold.finger_opening requires reset_hold.enabled=true")
    return {
        "schedule": [[iteration, float(scale)]
                     for iteration, (_, scale) in zip(iterations, schedule, strict=True)],
        "critic_observation": config["critic_observation"],
        "hold_duration_s": duration if hold["enabled"] else None,
        "finger_openness": float(openness) if fingers["enabled"] else None,
        "voc": _voc_gains(config["controller"], f"{label}.controller"),
    }


def voc_schedule_scale(schedule, iteration):
    """Stage index and scale of the last entry at or before ``max(iteration, 0)``."""
    stage = 0
    for index, (start, _) in enumerate(schedule):
        if start <= max(iteration, 0):
            stage = index
    return stage, schedule[stage][1]


def recovery_step_count(options, control_dt):
    """Require a whole number of control intervals, without shortening the hold."""
    ratio = options["duration_s"] / control_dt
    count = round(ratio)
    if count < 1 or not math.isclose(ratio, count, rel_tol=0, abs_tol=1e-8):
        raise ValueError("reset stabilization duration_s must be a multiple of control dt")
    return count


class ObjectRecovery:
    """Apply a COM PD wrench to each rigid part using its randomized inertia.

    Fixed bodies share one controller; hinges separate controllers. Physical
    parameters remain owned by the method's existing randomization state.
    """

    def __init__(self, options, randomization, root_body_ids, object_body_ids, model, program):
        import mujoco
        import numpy as np
        import torch

        self.options = options["voc"]
        self.randomization = randomization
        batch = randomization._object_model["body_mass"].shape[0]
        device = randomization._object_model["body_mass"].device
        body_columns = {int(body): column for column, body in enumerate(object_body_ids)}
        joint_ids = [model.joint(name).id for name in program.object_joint_names]
        joint_columns = {joint: column for column, joint in enumerate(joint_ids)}
        # MuJoCo body order is topological. Keep root order from the program,
        # and append one new part for each hinge without changing DR object groups.
        parts = list(root_body_ids)
        groups = {body: [] for body in parts}
        owner = {body: body for body in parts}
        root_columns = {body: column for column, body in enumerate(parts)}
        ancestors = {body: [] for body in parts}
        for body in sorted(body_columns):
            count = int(model.body_jntnum[body])
            joint = int(model.body_jntadr[body])
            if body in root_body_ids:
                if count != 1 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                    raise ValueError("reset stabilization requires free object roots")
            else:
                parent = int(model.body_parentid[body])
                owner[body] = owner[parent]
                root_columns[body] = root_columns[parent]
                ancestors[body] = ancestors[parent]
                if count:
                    if (count != 1 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE
                            or joint not in joint_columns):
                        raise ValueError("reset stabilization requires named single-hinge bodies")
                    owner[body] = body
                    parts.append(body)
                    groups[body] = []
                    ancestors[body] = [*ancestors[parent], joint_columns[joint]]
            groups[owner[body]].append(body_columns[body])
        if {j for body in parts for j in ancestors[body]} != set(range(len(joint_ids))):
            raise ValueError("reset stabilization joints must belong to the object trees")
        self.body_ids = np.asarray(parts, dtype=np.intp)
        self.part_columns = [body_columns[body] for body in parts]
        self.part_roots = [root_columns[body] for body in parts]
        self.groups = [groups[body] for body in parts]
        self.ancestors = [ancestors[body] for body in parts]
        for group in self.groups:
            if model.body_mass[np.asarray(object_body_ids)[group]].sum() <= 0:
                raise ValueError("reset stabilization requires positive rigid-part mass")
        self.joint_body_columns = [body_columns[int(model.jnt_bodyid[j])] for j in joint_ids]
        self.joint_axes = torch.tensor(
            model.jnt_axis[joint_ids], device=device, dtype=torch.float32,
        )
        self.joint_anchors = torch.tensor(
            model.jnt_pos[joint_ids], device=device, dtype=torch.float32,
        )
        self.local_pose = self.local_twist = None
        if joint_ids:
            pose, twist = _reference_parts(model, program, root_body_ids, parts, joint_ids,
                                           self.ancestors)
            self.local_pose = torch.tensor(pose, device=device, dtype=torch.float32)
            self.local_twist = torch.tensor(twist, device=device, dtype=torch.float32)
        self.target_pose = torch.zeros((batch, len(parts), 7), device=device)
        # The scene gravity is never randomized, so every row shares the compiled value.
        self.gravity = torch.as_tensor(
            model.opt.gravity, device=device, dtype=torch.float32,
        ).expand(batch, 3)
        self.log = {}

    def reset(self, ids, root_pose, frames):
        self.target_pose[ids] = self.reference_targets(root_pose, frames)[0]

    def reference_targets(self, root_pose, frames, root_twist=None):
        """Compose each part's reference with the reference root pose."""
        import torch

        from leanretarget.physics_retarget.tracking.terms.tensor_math import (
            quaternion_multiply,
            rotate_vectors_wxyz,
        )

        root_pose = root_pose.reshape(len(frames), -1, 7)[:, self.part_roots]
        if root_twist is not None:
            root_twist = root_twist.reshape(len(frames), -1, 6)[:, self.part_roots]
        if self.local_pose is None:
            return root_pose, root_twist
        local = self.local_pose[frames]
        rotation = root_pose[..., 3:]
        offset = rotate_vectors_wxyz(rotation, local[..., :3])
        pose = torch.cat((root_pose[..., :3] + offset,
                          quaternion_multiply(rotation, local[..., 3:])), dim=-1)
        twist = None
        if root_twist is not None:
            local_twist = self.local_twist[frames]
            linear = (root_twist[..., :3] + torch.linalg.cross(root_twist[..., 3:], offset)
                      + rotate_vectors_wxyz(rotation, local_twist[..., :3]))
            angular = root_twist[..., 3:] + rotate_vectors_wxyz(rotation, local_twist[..., 3:])
            twist = torch.cat((linear, angular), dim=-1)
        return pose, twist

    def part_velocity(self, root_pose, root_twist, body_pose, joint_velocity):
        """World body-origin twists, including motion from all ancestor hinges.

        ``root_twist`` holds each root's world-frame origin twist as published by
        the task reader.
        """
        import torch

        from leanretarget.physics_retarget.tracking.terms.tensor_math import rotate_vectors_wxyz

        positions, quaternions = body_pose
        roots = root_pose[:, self.part_roots]
        root_velocity = root_twist[:, self.part_roots]
        omega = root_velocity[..., 3:]
        origins = positions[:, self.part_columns]
        velocity = root_velocity[..., :3] + torch.linalg.cross(omega, origins - roots[..., :3])
        if self.joint_body_columns:
            joint_rotation = quaternions[:, self.joint_body_columns]
            axes = rotate_vectors_wxyz(joint_rotation, self.joint_axes)
            anchors = (positions[:, self.joint_body_columns]
                       + rotate_vectors_wxyz(joint_rotation, self.joint_anchors))
            for part, joints in enumerate(self.ancestors):
                for joint in joints:
                    spin = axes[:, joint] * joint_velocity[:, joint, None]
                    omega[:, part] += spin
                    velocity[:, part] += torch.linalg.cross(
                        spin, origins[:, part] - anchors[:, joint],
                    )
        return torch.cat((velocity, omega), dim=-1)

    def wrench(self, root_pose, root_twist, body_pose, joint_velocity, scale, *, frames,
               target_pose=None, target_twist=None, frozen=None):
        """Return world [force, torque] at each receiving body's COM per control step.

        ``scale`` (B,) multiplies each row's wrench, gravity compensation included, before
        the limits; zero rows receive no wrench. Without ``target_pose`` every row tracks its
        stored reset pose at rest; with it, rows marked ``frozen`` still do.
        """
        import torch

        from leanretarget.physics_retarget.tracking.terms.randomization import composite_inertia
        from leanretarget.physics_retarget.tracking.terms.tensor_math import (
            quaternion_multiply,
            quaternion_rotation_error,
            rotate_vectors_wxyz,
        )

        model = self.randomization._object_model
        positions, quaternions = body_pose
        centers = positions + rotate_vectors_wxyz(quaternions, model["body_ipos"])
        inertial_quats = quaternion_multiply(quaternions, self.randomization._object_iquat)
        part_pose = torch.cat((positions[:, self.part_columns],
                               quaternions[:, self.part_columns]), dim=-1)
        part_twist = self.part_velocity(root_pose, root_twist, body_pose, joint_velocity)
        result = torch.zeros_like(part_twist)
        scale = scale.to(torch.float32)
        active = scale > 0
        force_saturated = torch.zeros_like(scale)
        torque_saturated = torch.zeros_like(scale)
        force_over_weight = torch.zeros_like(scale)
        p = self.options
        if target_pose is None:
            target_pose = self.target_pose
        else:
            target_pose, target_twist = self.reference_targets(target_pose, frames, target_twist)
            if frozen is not None:
                target_pose = torch.where(frozen[:, None, None], self.target_pose, target_pose)
                if target_twist is not None:
                    target_twist = torch.where(frozen[:, None, None], 0.0, target_twist)
        for column, group in enumerate(self.groups):
            masses = model["body_mass"][:, group]
            mass = masses.sum(dim=1, keepdim=True)
            center = (masses[..., None] * centers[:, group]).sum(dim=1) / mass
            pose = part_pose[:, column]
            offset = center - pose[:, :3]
            inverse = torch.cat((pose[:, 3:4], -pose[:, 4:]), dim=-1)
            local_com = rotate_vectors_wxyz(inverse, offset)
            target = target_pose[:, column]
            target_offset = rotate_vectors_wxyz(target[:, 3:], local_com)
            target_com = target[:, :3] + target_offset
            omega = part_twist[:, column, 3:]
            velocity = part_twist[:, column, :3] + torch.linalg.cross(omega, offset)
            target_velocity = target_omega = 0.0
            if target_twist is not None:
                target_omega = target_twist[:, column, 3:]
                target_velocity = target_twist[:, column, :3] + torch.linalg.cross(
                    target_omega, target_offset,
                )
            force = mass * (
                p["kp_pos"] * (target_com - center)
                + p["kd_pos"] * (target_velocity - velocity) - self.gravity
            )
            inertia = composite_inertia(
                masses, model["body_inertia"][:, group], centers[:, group],
                inertial_quats[:, group],
            )
            acceleration = (
                p["kp_rot"] * quaternion_rotation_error(pose[:, 3:], target[:, 3:])
                + p["kd_rot"] * (target_omega - omega)
            )
            torque = (inertia @ acceleration[..., None])[..., 0]
            force = scale[:, None] * force
            torque = scale[:, None] * torque
            if p["max_force_n"] is not None:
                force_saturated += (force.abs() > p["max_force_n"]).float().mean(dim=1)
                force = force.clamp(-p["max_force_n"], p["max_force_n"])
            if p["max_torque_nm"] is not None:
                torque_saturated += (torque.abs() > p["max_torque_nm"]).float().mean(dim=1)
                torque = torque.clamp(-p["max_torque_nm"], p["max_torque_nm"])
            force_over_weight += (torch.linalg.vector_norm(force, dim=-1)
                                  / (mass[:, 0] * self.gravity.norm(dim=-1)))
            # Translate this rigid part's COM wrench to its receiving body COM.
            torque += torch.linalg.cross(center - centers[:, self.part_columns[column]], force)
            result[:, column, :3] = force
            result[:, column, 3:] = torque
        result = torch.where(active[:, None, None], result, 0.0)
        denominator = active.sum().clamp_min(1) * len(self.part_columns)
        self.log = {
            "Recovery/active_fraction": float(active.float().mean()),
            "Recovery/force_saturation_fraction": float((force_saturated * active).sum()
                                                        / denominator),
            "Recovery/torque_saturation_fraction": float((torque_saturated * active).sum()
                                                         / denominator),
            "VOC/force_over_weight_mean": float((force_over_weight * active).sum() / denominator),
        }
        return result


def _reference_parts(model, program, root_body_ids, parts, joint_ids, ancestors):
    """Cache part-origin poses/twists with free roots at identity, without stepping."""
    import mujoco
    import numpy as np

    for column, joint in enumerate(joint_ids):
        if model.jnt_limited[joint]:
            lower, upper = model.jnt_range[joint]
            q = program.object_q[:, column]
            if np.any((q < lower - 1e-6) | (q > upper + 1e-6)):
                raise ValueError(
                    f"reset stabilization reference exceeds {model.joint(joint).name} limits"
                )
    data = mujoco.MjData(model)
    for body in root_body_ids:
        address = model.jnt_qposadr[model.body_jntadr[body]]
        data.qpos[address:address + 7] = (0, 0, 0, 1, 0, 0, 0)
    pose = np.empty((program.frame_count, len(parts), 7))
    twist = np.zeros((program.frame_count, len(parts), 6))
    for frame in range(program.frame_count):
        data.qpos[model.jnt_qposadr[joint_ids]] = program.object_q[frame]
        mujoco.mj_kinematics(model, data)
        pose[frame, :, :3] = data.xpos[parts]
        pose[frame, :, 3:] = data.xquat[parts]
        for part, joints in enumerate(ancestors):
            for column in joints:
                joint = joint_ids[column]
                spin = data.xaxis[joint] * program.object_dq[frame, column]
                twist[frame, part, :3] += np.cross(
                    spin, data.xpos[parts[part]] - data.xanchor[joint],
                )
                twist[frame, part, 3:] += spin
    return pose, twist
