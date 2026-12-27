"""Candidate-parallel base placement with MuJoCo Warp scene geometry."""

import logging
from functools import lru_cache

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation

from leanretarget.physics_retarget.tracking.terms.tensor_math import (
    quaternion_multiply,
    quaternion_rotation_error,
)

from .gpu.cuda_active import CudaActiveQp

LOG = logging.getLogger(__name__)


@wp.kernel
def _contact_rows(
    nacon: wp.array[int],
    world: wp.array[int],
    geoms: wp.array[wp.vec2i],
    distance: wp.array[float],
    point: wp.array[wp.vec3],
    frame: wp.array[wp.mat33],
    robot: wp.array[int],
    geom_body: wp.array[int],
    ancestors: wp.array2d[int],
    joints: wp.array[int],
    dofs: wp.array[int],
    is_slide: wp.array[int],
    axis: wp.array2d[wp.vec3],
    anchor: wp.array2d[wp.vec3],
    clearance: float,
    minimum: wp.array[float],
    count: wp.array[int],
    rows: wp.array3d[float],
    bounds: wp.array2d[float],
):
    i = wp.tid()
    if i >= nacon[0]:
        return
    g1 = geoms[i][0]
    g2 = geoms[i][1]
    if robot[g1] == 0 and robot[g2] == 0:
        return
    w = world[i]
    wp.atomic_min(minimum, w, distance[i])
    # Both geom Jacobians use the same point, so their common ancestors cancel.
    b1 = geom_body[g1]
    b2 = geom_body[g2]
    normal = wp.vec3(frame[i][0, 0], frame[i][0, 1], frame[i][0, 2])
    slot = int(-1)
    for j in range(joints.shape[0]):
        sign = ancestors[b2, dofs[j]] - ancestors[b1, dofs[j]]
        if sign != 0:
            jid = joints[j]
            v = axis[w, jid]
            if is_slide[j] == 0:
                v = wp.cross(v, point[i] - anchor[w, jid])
            value = float(sign) * wp.dot(v, normal)
            if wp.abs(value) > 1.0e-10:
                if slot < 0:
                    slot = wp.atomic_add(count, w, 1)
                    if slot >= rows.shape[1]:
                        return
                    bounds[w, slot] = clearance - distance[i]
                rows[w, slot, j] = value


@lru_cache
def _placement_qp(device_index, num_joints, num_rows):
    # The compiled module and its identity matrix belong to one CUDA device.
    with torch.cuda.device(device_index):
        return CudaActiveQp(num_joints, num_rows, matrix_free=True)


def select_base(solver, bases, frames):
    device = torch.device(solver.base_pose.device)
    with (
        torch.cuda.device(device),
        wp.ScopedDevice(str(torch.device("cuda", torch.cuda.current_device()))),
    ):
        batch = _PlacementBatch(solver, bases)
        results = batch.evaluate(frames)
    return min(results, key=lambda result: result[0])


class _PlacementBatch:
    def __init__(self, solver, bases):
        self.solver = solver
        self.opts = solver.base_pose
        self.tol = solver.opts.penetration_tolerance_m
        self.model = model = mjw.put_model(solver.model)
        self.idx = idx = solver.placement_indices
        # A pair of robot geoms with identical moving ancestors stays rigid
        # throughout placement (fingers stay neutral). Check its distance once.
        ancestry = model.body_isdofancestor.numpy()[solver.model.geom_bodyid][:, solver.dofs[idx]]

        def variable_pairs(pairs):
            a, b = pairs.T
            both_robot = solver.robot_geom[a] & solver.robot_geom[b]
            return (solver.robot_geom[a] | solver.robot_geom[b]) & (
                ~both_robot | (ancestry[a] != ancestry[b]).any(axis=1)
            )

        solver.forward(0, solver.neutral_pose)
        contacts = solver.data.contact
        fixed = solver.robot_geom[contacts.geom].all(axis=1) & ~variable_pairs(contacts.geom)
        self.fixed_distance = float(contacts.dist[fixed].min(initial=np.inf))
        pairs = model.nxn_geom_pair_filtered.numpy()
        keep = variable_pairs(pairs)
        model.nxn_geom_pair_filtered = wp.array(pairs[keep], dtype=wp.vec2i)
        model.nxn_pairid_filtered = wp.array(
            model.nxn_pairid_filtered.numpy()[keep], dtype=wp.vec2i
        )
        self.data = data = mjw.make_data(solver.model, nworld=len(bases), nconmax=256)
        joint_ids = np.array([solver.model.joint(solver.names[j]).id for j in idx])
        types = solver.model.jnt_type[joint_ids]
        if not np.isin(types, [mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE]).all():
            raise ValueError("CUDA placement requires scalar hinge or slide coordinates")
        slide = types == mujoco.mjtJoint.mjJNT_SLIDE
        self.slide = self.tensor(slide)
        self.joints = self.tensor(joint_ids)
        self.palms = self.tensor(solver.palm_bodies)
        self.mask = wp.to_torch(model.body_isdofancestor)[self.palms][
            :, self.tensor(solver.dofs[idx])
        ].bool()
        self.offset = self.tensor(solver.palm_xyz)
        self.rotation = self.tensor(
            Rotation.from_matrix(solver.palm_rot).as_quat(scalar_first=True)
        )
        self.low, self.high = self.tensor(solver.low[idx]), self.tensor(solver.high[idx])
        self.neutral = self.tensor(solver.neutral_pose[idx])
        self.weight = self.tensor(solver.placement_weights)
        self.diag = torch.diag(self.weight + 1e-5)
        self.target = self.tensor(solver.wrists[0])
        self.initial = np.tile(solver.neutral_pose, (len(bases), 1))
        self.initial[:, solver.base] = bases
        self.scene = wp.to_torch(data.qpos)
        self.columns = self.tensor(solver.qpos[idx])
        self.q = self.neutral.expand(len(bases), -1).clone()
        self.query = self.q.clone()
        self.step = torch.zeros_like(self.q)
        self.pending = torch.zeros_like(self.q[:, 0], dtype=torch.bool)
        self.failed = torch.zeros_like(self.pending)
        self.active = torch.ones_like(self.pending)
        self.cost = torch.zeros_like(self.q[:, 0])
        self.violation = torch.zeros_like(self.cost)
        self.minimum = wp.empty(len(bases), dtype=float)
        self.count = wp.empty(len(bases), dtype=int)
        # Fixed workspace for graph replay. Overflow triggers an exact native refit.
        row_capacity = 96
        self.rows = wp.empty((len(bases), row_capacity, len(idx)), dtype=float)
        self.bounds = wp.empty((len(bases), row_capacity), dtype=float)
        self.contact_args = [
            data.nacon,
            data.contact.worldid,
            data.contact.geom,
            data.contact.dist,
            data.contact.pos,
            data.contact.frame,
            wp.array(solver.robot_geom.astype(np.int32)),
            model.geom_bodyid,
            model.body_isdofancestor,
            wp.array(joint_ids.astype(np.int32)),
            wp.array(solver.dofs[idx].astype(np.int32)),
            wp.array(slide.astype(np.int32)),
            data.xaxis,
            data.xanchor,
            -0.85 * self.tol,
            self.minimum,
            self.count,
            self.rows,
            self.bounds,
        ]
        self.qp = _placement_qp(torch.cuda.current_device(), len(idx), row_capacity)
        # Warm up kernels and library handles outside capture. Each graph works
        # on persistent tensors, including the frame target and the candidate mask.
        self.set_frame(0)
        self.probe = self.capture(self._probe)
        self.propose = self.capture(self._propose)
        self.accept = self.capture(self._accept)
        self.failed.zero_()
        self.q.copy_(self.neutral)

    @staticmethod
    def tensor(value):
        return torch.as_tensor(value, device="cuda")

    @staticmethod
    def capture(function):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        warp_stream = wp.stream_from_torch(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), wp.ScopedStream(warp_stream):
            function()
            stream.synchronize()
            graph.capture_begin()
            try:
                with wp.ScopedCapture(stream=warp_stream, external=True):
                    function()
            finally:
                graph.capture_end()
        return graph

    def set_frame(self, frame):
        solver = self.solver
        world = np.tile(solver.world[frame], (len(self.q), 1))
        world[:, solver.qpos] = self.initial
        self.scene.copy_(self.tensor(world))
        self.target.copy_(self.tensor(solver.wrists[frame]))

    def _probe(self):
        data = self.data
        self.scene[:, self.columns] = self.query.float()
        mjw.kinematics(self.model, data)
        mjw.collision(self.model, data)
        self.minimum.fill_(self.fixed_distance)
        self.count.zero_()
        self.rows.zero_()
        self.bounds.fill_(-1.0)
        wp.launch(_contact_rows, dim=data.naconmax, inputs=self.contact_args)
        self.overflow = (wp.to_torch(data.nacon) > data.naconmax) | (
            wp.to_torch(data.ncollision) > data.naconmax
        )
        body = wp.to_torch(data.xquat)[:, self.palms].double()
        offset = self.offset.expand(len(body), -1, -1)
        turn = 2 * torch.linalg.cross(body[..., 1:], offset)
        offset = offset + body[..., :1] * turn + torch.linalg.cross(body[..., 1:], turn)
        self.xyz = wp.to_torch(data.xpos)[:, self.palms].double() + offset
        quat = quaternion_multiply(body, self.rotation)
        angle = quaternion_rotation_error(self.target[:, 3:], quat)
        self.residual = torch.cat(
            (self.xyz - self.target[:, :3], self.opts.wrist_orientation_scale_m_per_rad * angle), -1
        ).flatten(1)
        self.error_sq = self.residual.square().sum(-1)
        self.query_cost = self.error_sq + ((self.query - self.neutral).square() * self.weight).sum(
            -1
        )
        self.query_violation = (-wp.to_torch(self.minimum).double() - self.tol).clamp_min(0.0)

    def _propose(self):
        data = self.data
        axis = wp.to_torch(data.xaxis)[:, self.joints].double()[:, None]
        arm = self.xyz[:, :, None] - wp.to_torch(data.xanchor)[:, self.joints].double()[:, None]
        jacp = torch.where(self.slide[:, None], axis, torch.linalg.cross(axis.expand_as(arm), arm))
        jacr = (
            torch.where(self.slide[:, None], 0.0, axis)
            * self.opts.wrist_orientation_scale_m_per_rad
        )
        jac = torch.cat((jacp * self.mask[..., None], jacr * self.mask[..., None]), -1)
        jac = jac.transpose(-1, -2).flatten(1, 2)
        transpose = jac.transpose(1, 2)
        hessian = transpose @ jac + self.diag
        gradient = (transpose @ self.residual[..., None]).squeeze(-1) + self.weight * (
            self.q - self.neutral
        )
        step, stats = self.qp(
            hessian,
            gradient,
            wp.to_torch(self.rows).double(),
            wp.to_torch(self.bounds).double(),
            (self.low - self.q).clamp_min(-0.20),
            (self.high - self.q).clamp_max(0.20),
        )
        bad = (
            (stats["factor_info"] != 0)
            | (stats["violation"] > 1e-7)
            | (stats["dual"] > 1e-6)
            | ~step.isfinite().all(-1)
        )
        self.failed.logical_or_(
            (bad | self.overflow | (wp.to_torch(self.count) > self.rows.shape[1])) & self.active
        )
        self.step.copy_(step.nan_to_num())
        self.pending.copy_(self.active & ~self.failed & (self.step.abs().amax(-1) >= 1e-5))
        self.active.copy_(self.pending)
        self.cost.copy_(self.query_cost)
        self.violation.copy_(self.query_violation)

    def _accept(self):
        accept = (
            self.pending
            & ~self.overflow
            & (self.query_violation <= (self.violation - 1e-8).clamp_min(1e-8))
            & ((self.query_cost < self.cost) | (self.query_violation < self.violation - 1e-8))
        )
        self.q.copy_(torch.where(accept[:, None], self.query, self.q))
        self.pending.logical_and_(~accept)

    def evaluate(self, frames):
        solver = self.solver
        poses = self.initial.copy()
        samples, errors = [], []
        violation = np.zeros(len(poses))
        native_frames = 0
        for frame in frames:
            self.set_frame(frame)
            self.query.copy_(self.q)
            self.probe.replay()
            reset = (wp.to_torch(self.minimum) < -self.tol) | self.overflow
            if reset.any().item():
                self.q.copy_(torch.where(reset[:, None], self.neutral, self.q))
                self.query.copy_(self.q)
                self.probe.replay()
            self.failed.zero_()
            self.active.fill_(True)
            for _ in range(self.opts.fit_iterations):
                self.propose.replay()
                for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    if not self.pending.any().item():
                        break
                    self.query.copy_(
                        torch.where(self.pending[:, None], self.q + alpha * self.step, self.q)
                    )
                    self.probe.replay()
                    self.accept.replay()
                # Every still-active world's last probe is its accepted pose.
                self.active.logical_and_(~self.pending)
                if not self.active.any().item():
                    break
            # Score every fitted pose against the native scene. Repair the
            # current sample if its GPU QP failed or FP32 contact differs at
            # the tolerance boundary; resume the next frame from that pose.
            active_q = self.q.cpu().numpy()
            failed = self.failed.cpu().numpy()
            last = poses.copy()
            poses[:, self.idx] = active_q
            frame_errors = np.empty(len(poses))
            for i, q in enumerate(poses):
                solver.forward(frame, q)
                distance = solver.minimum_distance()
                if failed[i] or distance < -self.tol - 1e-7:
                    q = solver.fit_base_frame(frame, last[i], self.initial[i])
                    poses[i] = q
                    solver.forward(frame, q)
                    distance = solver.minimum_distance()
                    native_frames += 1
                violation[i] = max(violation[i], -distance - self.tol)
                frame_errors[i] = np.sqrt(solver.wrist_cost(frame, self.idx, False))
            self.q.copy_(self.tensor(poses[:, self.idx]))
            samples.append(poses.copy())
            errors.append(frame_errors)
        LOG.info(
            "CUDA scored %d bases on %d frames; %d native frame refits",
            len(poses),
            len(frames),
            native_frames,
        )
        return [
            solver.base_rank(q, e, v)
            for q, e, v in zip(
                np.stack(samples, axis=1), np.stack(errors, axis=1), violation, strict=True
            )
        ]
