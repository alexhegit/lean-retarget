"""Five training diagnostics on nominal playback states, using only the common h2r input.

Mirrors h2r-bench's default 30 Hz method-sim grid, hand correspondences and
thresholds. The common scene supplies forward kinematics only. No evaluation rollout
or score is read by training.
"""

from __future__ import annotations

import hashlib

import h2r_io
import mujoco
import numpy as np
from h2r_io.files import content_hash
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

# h2r-bench conf/evaluation/hands/<hand>/correspondence.yaml: the MANO axes in each wrist
# measurement frame, then the fingertip points in their body frames, thumb to pinky.
_HANDS = {
    "sharpa_wave": (
        {
            "left": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            "right": [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
        },
        [[0.001396, 0, 0.000319]] + [[0.003567, 0, -0.001245]] * 4,
    ),
    "wuji_hand2_2": (
        {
            "left": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
            "right": [[0, 0, 1], [0, -1, 0], [1, 0, 0]],
        },
        [[0, 0, 0]] * 5,
    ),
}
_TIPS = ("thumb", "index", "middle", "ring", "pinky")
_MANO_TIPS = [766, 327, 442, 578, 694]
_FAILED = (False, False, False, False)


def _surface(model, body, geom_name):
    """Reproduce h2r's geometry-seeded area sampling and farthest point selection."""
    geom = model.geom(geom_name)
    mesh = int(geom.dataid[0])
    offset = geom.pos.copy()
    rotation = Rotation.from_quat(geom.quat, scalar_first=True)
    parent = int(geom.bodyid[0])
    while parent != model.body(body).id:
        if not parent or model.body_jntnum[parent]:
            raise ValueError(f"Invalid visual surface for {body}")
        fixed = Rotation.from_quat(model.body_quat[parent], scalar_first=True)
        offset, rotation = model.body_pos[parent] + fixed.apply(offset), fixed * rotation
        parent = int(model.body_parentid[parent])
    v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
    # Match the bench's matrix product explicitly. Older SciPy Rotation.apply uses
    # einsum, whose last-bit differences change the entire geometry-derived seed.
    vertices = (
        model.mesh_vert[v : v + model.mesh_vertnum[mesh]].astype(float) @ rotation.as_matrix().T
        + offset
    )
    faces = model.mesh_face[f : f + model.mesh_facenum[mesh]]
    identity = content_hash({"body": body, "vertices": vertices.tolist(), "faces": faces.tolist()})
    seed = int.from_bytes(hashlib.sha256(f"0:{identity}".encode()).digest()[:16], "big")
    rng = np.random.default_rng(seed)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    area, triangles = area[area > 0], vertices[faces[area > 0]]
    a, b, c = triangles[rng.choice(len(area), 16384, p=area / area.sum())].transpose(1, 0, 2)
    u, v = rng.random((2, 16384, 1))
    r = np.sqrt(u)
    samples = (1 - r) * a + r * (1 - v) * b + r * v * c
    distance = np.full(len(samples), np.inf)
    points = np.empty((128, 3))
    for point in points:
        point[:] = samples[distance.argmax()]
        np.minimum(distance, ((samples - point) ** 2).sum(axis=1), out=distance)
    return points


def _sample(states, times, quaternions):
    """Use coinciding physics samples directly and spline only off-grid times."""
    source = states["time_s"]
    indices = np.rint(times / source[1]).astype(int) if len(source) > 1 else np.zeros(1, int)
    exact = np.abs(source[indices] - times) <= 1e-9
    robot, roots, joints = (
        states[k][indices] for k in ("robot_q", "object_root_poses", "object_q")
    )
    if not exact.all():
        query = times[~exact]
        robot[~exact] = CubicSpline(source, states["robot_q"])(query)
        if joints.shape[1]:
            joints[~exact] = CubicSpline(source, states["object_q"])(query)
        poses = states["object_root_poses"]
        roots[~exact, :, :3] = CubicSpline(source, poses[..., :3])(query)

        def rotation(values):
            spline = RotationSpline(source, Rotation.from_quat(values, scalar_first=True))
            return spline(query).as_quat(scalar_first=True)

        for columns in quaternions:
            robot[~exact, columns] = rotation(states["robot_q"][:, columns])
        for i in range(roots.shape[1]):
            roots[~exact, i, 3:] = rotation(poses[:, i, 3:])
    return robot, roots, joints


class ValidationMetrics:
    def __init__(self, task, ignored_rotation_axis=None):
        """Rotation errors of the objects about the ignored axis do not count (in h2r they do)."""
        self.ignored_rotation_axis = ignored_rotation_axis
        demo, semantics, binding = task.demo, task.robot.semantics, task.object_binding
        if semantics["hand"] not in _HANDS or not task.hand_sides:
            raise ValueError(f"No validation hand correspondence for {semantics['hand']}")
        mano_axes, tip_offsets = _HANDS[semantics["hand"]]
        self.tip_offsets = np.array(tip_offsets, dtype=float)
        model = self.model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = model.key("reference_initial").qpos
        layout = h2r_io.joint_layout(semantics)
        self.robot, self.quaternions, self.limits = [], [], []
        for name, (q, _) in layout.items():
            joint = model.joint(name)
            start = int(joint.qposadr[0])
            self.robot.extend(range(start, start + q.stop - q.start))
            if q.stop - q.start == 7:
                self.quaternions.append(slice(q.start + 3, q.stop))
            elif joint.limited[0]:
                self.limits.append((q.start, *joint.range))
        self.roots = [int(model.joint(r["joint"]).qposadr[0]) for r in binding["roots"].values()]
        self.joints = [int(model.joint(j).qposadr[0]) for j in binding["joints"].values()]
        parts = list(demo.scoring_parts)
        self.bodies = [model.body(binding["parts"][p]).id for p in parts]
        self.objects = [
            [i for i, p in enumerate(parts) if p in obj.parts]
            for obj in demo.objects.values()
            if set(obj.parts).intersection(parts)
        ]
        self.free = [
            parts.index(o.root_part)
            for o in demo.objects.values()
            if o.root_joint and o.root_part in parts
        ]
        self.points = np.stack(
            [_surface(model, binding["parts"][p], binding["surface_geoms"][p][0]) for p in parts]
        )
        stride = round(1 / (30 * task.timestep_s))
        self.times = np.arange(round(task.duration_s * 30) + 1) * stride * task.timestep_s
        if not np.isclose(self.times[-1], task.duration_s, rtol=0, atol=1e-9):
            raise ValueError("Validation requires a sequence ending on the 30 Hz grid")
        source = demo.time_s
        query = self.times.clip(source[0], source[-1])

        def linear(values):
            flat = values.reshape(len(source), -1)
            return np.column_stack([np.interp(query, source, col) for col in flat.T]).reshape(
                len(query), *values.shape[1:]
            )

        def rotations(values):
            return Slerp(source, Rotation.from_quat(values, scalar_first=True))(query)

        poses = [demo.part_pose(p) for p in parts]
        self.position = np.stack([linear(p) for p, _ in poses], axis=1)
        self.rotation = np.stack([rotations(q).as_matrix() for _, q in poses], axis=1)
        self.surface = self._transform(self.position, self.rotation)
        self.angles = np.empty((len(query), len(self.joints)))
        for i, key in enumerate(binding["reference_joint_keys"].values()):
            self.angles[:, i] = linear(demo.arrays[key])
        self.hands = {}
        for side, human in demo.hands.items():
            hand = semantics["hands"][side]
            local = hand["wrist_frame_in_body"]
            self.hands[side] = (
                model.body(hand["wrist_body"]).id,
                np.asarray(local[:3]),
                Rotation.from_quat(local[3:], scalar_first=True).as_matrix() @ mano_axes[side],
                [model.body(f"{side}_{finger}_fingertip").id for finger in _TIPS],
                linear(human.mano_trans),
                rotations(human.mano_quat[:, 0]).as_matrix(),
                linear(human.vertices_m[:, _MANO_TIPS]),
            )

    def _transform(self, position, rotation):
        return np.einsum("tbij,bkj->tbki", rotation, self.points) + position[:, :, None]

    def _without_axis_rotation(self, actual):
        """As ``tensor_math.without_axis_rotation``, on rotation matrices (frames, parts, 3, 3)."""
        axis, target = np.asarray(self.ignored_rotation_axis), self.rotation[: len(actual)]
        relative = Rotation.from_matrix((target.swapaxes(-1, -2) @ actual).reshape(-1, 3, 3))
        *vector, w = relative.as_quat().T
        twist = 2 * np.arctan2(np.stack(vector, axis=1) @ axis, w)
        swing = relative * Rotation.from_rotvec(-twist[:, None] * axis)
        return target @ swing.as_matrix().reshape(actual.shape)

    def score(self, states):
        """Return SR-Mean, SR-Max, SR-Obj-Mean, SR-Obj-Max flags and full-grid AUC10."""
        times = self.times[self.times <= states["time_s"][-1] + 1e-9]
        robot, roots, joints = _sample(states, times, self.quaternions)
        model, data = self.model, self.data
        # Method-sim admission uses the proposed robot pose and the task's initial objects.
        if any(not lo - 1e-6 <= robot[0, i] <= hi + 1e-6 for i, lo, hi in self.limits):
            return _FAILED, 0.0
        data.qpos[:] = model.key("reference_initial").qpos
        data.qpos[self.robot] = robot[0]
        mujoco.mj_forward(model, data)
        if any(c.dist < -0.02 for c in data.contact):
            return _FAILED, 0.0

        n = len(times)
        position = np.empty((n, model.nbody, 3))
        frame = np.empty((n, model.nbody, 9))
        quat = np.empty((n, len(self.bodies), 4))
        qpos = np.tile(data.qpos, (n, 1))
        # Method-sim stores the sampled joints and FK body poses in float32.
        qpos[:, self.robot], qpos[:, self.joints] = robot.astype(np.float32), joints
        for i, address in enumerate(self.roots):
            qpos[:, address : address + 7] = roots[:, i]
        # Only the forward kinematics runs frame by frame; everything else is batched.
        for i in range(n):
            data.qpos[:] = qpos[i]
            mujoco.mj_kinematics(model, data)
            position[i], frame[i], quat[i] = data.xpos, data.xmat, data.xquat[self.bodies]
        frame = frame.reshape(n, model.nbody, 3, 3)
        pos = position[:, self.bodies]
        complete = n == len(self.times)
        # The 1 m recording cutoff includes the violating frame. Training terminations
        # have no effect here, even when the policy recovers later.
        lost = np.linalg.norm(pos[:, self.free] - self.position[:n, self.free], axis=2) > 1
        lost = lost.any(axis=1)
        if lost.any():
            n, complete = int(lost.argmax()) + 1, False
        hands = np.empty((n, len(self.hands), 3))
        for j, (wrist, offset, axes, tips, target, rotation, points) in enumerate(
            self.hands.values()
        ):
            wrists = frame[:n, wrist]
            fingers = position[:n, tips] + np.einsum(
                "tkij,kj->tki", frame[:n, tips], self.tip_offsets
            )
            hands[:, j, 0] = np.linalg.norm(fingers - points[:n], axis=2).mean(axis=1)
            hands[:, j, 1] = np.linalg.norm(
                position[:n, wrist] + wrists @ offset - target[:n], axis=1
            )
            hands[:, j, 2] = Rotation.from_matrix(
                rotation[:n].swapaxes(1, 2) @ wrists @ axes
            ).magnitude()
        pos = pos[:n].astype(np.float32).astype(float)
        quat = quat[:n].astype(np.float32).astype(float)
        joints = joints.astype(np.float32).astype(float)
        actual = Rotation.from_quat(quat.reshape(-1, 4), scalar_first=True).as_matrix()
        actual = actual.reshape(n, -1, 3, 3)
        if self.ignored_rotation_axis is not None:
            actual = self._without_axis_rotation(actual)
        distance = np.linalg.norm(self._transform(pos[:n], actual) - self.surface[:n], axis=-1)
        auc = np.zeros(len(self.times))
        auc[:n] = np.maximum(1 - distance.mean(axis=(1, 2)) / 0.10, 0)
        score = float(100 * auc.mean())
        if not complete:
            return _FAILED, score
        part = distance.mean(axis=2)
        obj = np.stack([part[:, cols].mean(axis=1) for cols in self.objects], axis=1)
        relative = self.rotation.swapaxes(-1, -2) @ actual
        angles = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude().reshape(n, -1)
        angular = np.column_stack((angles, np.abs(joints - self.angles)))
        obj_mean = (obj.mean(axis=0) <= 0.025).all() and (
            angular.mean(axis=0) <= np.deg2rad(15)
        ).all()
        obj_max = (obj <= 0.05).all() and (angular <= np.deg2rad(30)).all()
        mean = obj_mean and (hands.mean(axis=0) <= [0.05, 0.10, np.pi / 4]).all()
        maximum = obj_max and (hands <= [0.10, 0.20, np.pi / 2]).all()
        return (bool(mean), bool(maximum), bool(obj_mean), bool(obj_max)), score
