# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N803, N806
"""GPU model arrays from a parsed scene and batched FP64 Warp kinematics."""

from __future__ import annotations

import itertools

import numpy as np
import torch
import warp as wp
from scipy.spatial import ConvexHull

wp.set_module_options({"enable_backward": False})


def assemble_model(
    *,
    body_names,
    parent,
    kind,
    qindex,
    axis,
    pre_R,
    pre_p,
    post_R,
    post_p,
    nq,
    optimized_indices,
    geometries,
    pairs,
    point_body,
    point_local,
    free_steps=None,
):
    """Arrays for GpuModel from a kinematic tree and its collision geometry.

    ``kind`` is 0 for welded, 1 revolute, 2 prismatic and 3 free bodies; free bodies take their
    world pose directly from 7 positions (wxyz quaternion, xyz). Each geometry is
    ``(body, rotation, translation, shape)`` in its body frame, with shape
    ``("capsule" | "cylinder", radius, half_length)`` along z, or ``("convex", vertices)``
    for a convex hull. ``pairs`` index ``geometries``.

    ``free_steps`` maps an optimized free body to the first of its six step positions: a world
    translation d and a rotation vector r that move the body from its 7 base positions to
    ``p = p_base + d``, ``R = R_base Exp(r)``. The six steps are consecutive optimized positions
    and behave as three prismatic and three revolute columns.
    """
    nb, nd = len(body_names), len(optimized_indices)
    optindex = np.full(nb, -1, np.int32)
    stepindex = np.full(nb, -1, np.int32)
    column_kind = np.zeros(nd, np.int32)
    for b in range(nb):
        if kind[b] in (1, 2):
            hits = np.flatnonzero(optimized_indices == qindex[b])
            if len(hits):
                optindex[b] = hits[0]
                column_kind[hits[0]] = kind[b]
    for b, step in (free_steps or {}).items():
        hits = np.flatnonzero(optimized_indices == step)
        if kind[b] != 3 or len(hits) != 1 or not np.array_equal(
            optimized_indices[hits[0] : hits[0] + 6], np.arange(step, step + 6)
        ):
            raise ValueError("a free body needs six consecutive optimized step positions")
        optindex[b], stepindex[b] = hits[0], step
        column_kind[hits[0] : hits[0] + 6] = (2, 2, 2, 1, 1, 1)
    chains = []
    ancestor = np.zeros((nb, nd), np.int32)
    for b in range(nb):
        chain = []
        current = b
        while current > 0:
            chain.append(current)
            first = optindex[current]
            if first >= 0:
                width = 6 if stepindex[current] >= 0 else 1
                ancestor[b, first : first + width] = column_kind[first : first + width]
            current = parent[current]
        chains.append(chain[::-1])
    chain_indices = np.full((nb, max(map(len, chains))), -1, np.int32)
    for b, chain in enumerate(chains):
        chain_indices[b, : len(chain)] = chain

    from mujoco_warp._src.types import GeomType

    geom_body, geom_R, geom_p, vertices, starts, counts, graph, graphstarts, radii = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    geom_types, geom_sizes = [], []
    for body, rotation, translation, shape in geometries:
        geom_body.append(int(body))
        if shape[0] in ("capsule", "cylinder"):
            radius, half_length = shape[1], shape[2]
            geom_types.append(int(GeomType.CAPSULE if shape[0] == "capsule" else GeomType.CYLINDER))
            geom_sizes.append([radius, half_length, 0.0])
            geom_R.append(rotation)
            geom_p.append(translation)
            radii.append(radius + half_length)
            starts.append(0)
            counts.append(0)
            graphstarts.append(-1)
            continue
        if shape[0] != "convex":
            raise NotImplementedError(shape[0])
        vs = np.asarray(shape[1], dtype=np.float64)
        geom_types.append(int(GeomType.MESH))
        geom_sizes.append([0.0, 0.0, 0.0])
        hull = ConvexHull(vs)
        used = hull.vertices
        vs = vs[used]
        # Remove interior mesh vertices without altering the convex geometry.
        hull = ConvexHull(vs)
        center = vs.mean(axis=0)
        vs -= center
        geom_R.append(rotation)
        geom_p.append(rotation @ center + translation)
        radii.append(float(np.linalg.norm(vs, axis=1).max()))
        starts.append(sum(len(v) for v in vertices))
        counts.append(len(vs))
        vertices.append(vs)
        # Each vertex's sorted neighbours on the hull, terminated by -1.
        simplices = hull.simplices.astype(np.int64)
        directed = np.concatenate(
            [simplices[:, [a, b]] for a, b in itertools.permutations(range(3), 2)]
        )
        directed = np.unique(directed[:, 0] * len(vs) + directed[:, 1])
        source, neighbor = np.divmod(directed, len(vs))
        degree = np.bincount(source, minlength=len(vs))
        addresses = np.cumsum(degree + 1) - degree - 1
        edges = np.full(len(directed) + len(vs), -1, np.int64)
        edges[np.arange(len(directed)) + source] = neighbor
        graphstarts.append(len(graph))
        graph.extend([len(vs), len(edges), *addresses.tolist(), *range(len(vs)), *edges.tolist()])
    return dict(
        nq=nq,
        nd=nd,
        nb=nb,
        body_names=list(body_names),
        parent=np.asarray(parent, np.int32),
        kind=np.asarray(kind, np.int32),
        qindex=np.asarray(qindex, np.int32),
        optindex=optindex,
        stepindex=stepindex,
        column_kind=column_kind,
        axis=np.asarray(axis, dtype=np.float64),
        pre_R=np.asarray(pre_R, dtype=np.float64),
        pre_p=np.asarray(pre_p, dtype=np.float64),
        post_R=np.asarray(post_R, dtype=np.float64),
        post_p=np.asarray(post_p, dtype=np.float64),
        chains=chain_indices,
        ancestor=ancestor,
        geom_body=np.array(geom_body, np.int32),
        geom_R=np.array(geom_R),
        geom_p=np.array(geom_p),
        vertices=np.vstack(vertices) if vertices else np.empty((0, 3)),
        vert_start=np.array(starts, np.int32),
        vert_count=np.array(counts, np.int32),
        mesh_graph=np.array(graph, np.int32),
        graph_start=np.array(graphstarts, np.int32),
        geom_type=np.array(geom_types, np.int32),
        geom_size=np.array(geom_sizes),
        radius=np.array(radii),
        pairs=np.array(pairs, np.int32).reshape(-1, 2),
        point_body=np.array(point_body, np.int32),
        point_local=np.array(point_local),
        optimized_indices=np.asarray(optimized_indices).copy(),
    )


def translation_columns(exported):
    """Optimized columns in meters: prismatic joints and the translation steps of free bodies."""
    if "column_kind" in exported:
        return np.flatnonzero(exported["column_kind"] == 2)
    # Models exported before free bodies could be optimized.
    return exported["optindex"][(exported["kind"] == 2) & (exported["optindex"] >= 0)]


@wp.func
def axis_rotation(axis: wp.vec3d, angle: wp.float64):
    x, y, z = axis[0], axis[1], axis[2]
    c, s = wp.cos(angle), wp.sin(angle)
    v = wp.float64(1.0) - c
    return wp.mat33d(
        c + x * x * v,
        x * y * v - z * s,
        x * z * v + y * s,
        y * x * v + z * s,
        c + y * y * v,
        y * z * v - x * s,
        z * x * v - y * s,
        z * y * v + x * s,
        c + z * z * v,
    )


@wp.func
def skew(v: wp.vec3d):
    zero = wp.float64(0.0)
    return wp.mat33d(zero, -v[2], v[1], v[2], zero, -v[0], -v[1], v[0], zero)


@wp.func
def rotation_vector_coefficients(square: wp.float64):
    """sin(t)/t, (1 - cos t)/t^2 and (t - sin t)/t^3 at t^2 = square."""
    if square < wp.float64(1.0e-8):
        return wp.vec3d(
            wp.float64(1.0) - square / wp.float64(6.0),
            wp.float64(0.5) - square / wp.float64(24.0),
            wp.float64(1.0) / wp.float64(6.0) - square / wp.float64(120.0),
        )
    angle = wp.sqrt(square)
    return wp.vec3d(
        wp.sin(angle) / angle,
        (wp.float64(1.0) - wp.cos(angle)) / square,
        (angle - wp.sin(angle)) / (square * angle),
    )


@wp.kernel
def kinematics(
    q: wp.array2d(dtype=wp.float64),
    chains: wp.array2d(dtype=wp.int32),
    kind: wp.array(dtype=wp.int32),
    qindex: wp.array(dtype=wp.int32),
    optindex: wp.array(dtype=wp.int32),
    stepindex: wp.array(dtype=wp.int32),
    axis: wp.array(dtype=wp.vec3d),
    pre_R: wp.array(dtype=wp.mat33d),
    pre_p: wp.array(dtype=wp.vec3d),
    post_R: wp.array(dtype=wp.mat33d),
    post_p: wp.array(dtype=wp.vec3d),
    body_R: wp.array2d(dtype=wp.mat33d),
    body_p: wp.array2d(dtype=wp.vec3d),
    joint_axis: wp.array2d(dtype=wp.vec3d),
    joint_p: wp.array2d(dtype=wp.vec3d),
):
    env, body = wp.tid()
    R = wp.identity(n=3, dtype=wp.float64)
    p = wp.vec3d()
    for level in range(chains.shape[1]):
        b = chains[body, level]
        if b < 0:
            break
        p += R @ pre_p[b]
        R = R @ pre_R[b]
        typ = kind[b]
        qi = qindex[b]
        oi = optindex[b]
        if b == body and oi >= 0:
            joint_axis[env, oi] = R @ axis[b]
            joint_p[env, oi] = p
        if typ == 1:
            R = R @ axis_rotation(axis[b], q[env, qi])
        elif typ == 2:
            p += R @ (axis[b] * q[env, qi])
        elif typ == 3:
            w, x, y, z = q[env, qi], q[env, qi + 1], q[env, qi + 2], q[env, qi + 3]
            quat = wp.quatd(x, y, z, w)
            R = wp.quat_to_matrix(wp.normalize(quat))
            p = wp.vec3d(q[env, qi + 4], q[env, qi + 5], q[env, qi + 6])
            si = stepindex[b]
            if si >= 0:
                # Step from the base pose: p += d, R = R Exp(r). A change dr turns the body by
                # the world angular velocity R J_l(r) dr about its origin.
                p += wp.vec3d(q[env, si], q[env, si + 1], q[env, si + 2])
                r = wp.vec3d(q[env, si + 3], q[env, si + 4], q[env, si + 5])
                K = skew(r)
                c = rotation_vector_coefficients(wp.dot(r, r))
                unit = wp.identity(n=3, dtype=wp.float64)
                if b == body:
                    turn = R @ (unit + c[1] * K + c[2] * (K @ K))
                    for k in range(3):
                        joint_axis[env, oi + k] = wp.vec3d(unit[0, k], unit[1, k], unit[2, k])
                        joint_p[env, oi + k] = p
                        joint_axis[env, oi + 3 + k] = wp.vec3d(turn[0, k], turn[1, k], turn[2, k])
                        joint_p[env, oi + 3 + k] = p
                R = R @ (unit + c[0] * K + c[1] * (K @ K))
        p += R @ post_p[b]
        R = R @ post_R[b]
    body_R[env, body] = R
    body_p[env, body] = p


@wp.kernel
def tracking(
    body_R: wp.array2d(dtype=wp.mat33d),
    body_p: wp.array2d(dtype=wp.vec3d),
    joint_axis: wp.array2d(dtype=wp.vec3d),
    joint_p: wp.array2d(dtype=wp.vec3d),
    ancestor: wp.array2d(dtype=wp.int32),
    point_body: wp.array(dtype=wp.int32),
    point_local: wp.array(dtype=wp.vec3d),
    points: wp.array2d(dtype=wp.vec3d),
    J: wp.array4d(dtype=wp.float64),
    derivatives: int,
):
    env, point = wp.tid()
    body = point_body[point]
    p = body_R[env, body] @ point_local[point] + body_p[env, body]
    points[env, point] = p
    if derivatives:
        for j in range(J.shape[3]):
            v = wp.vec3d()
            typ = ancestor[body, j]
            if typ == 1:
                v = wp.cross(joint_axis[env, j], p - joint_p[env, j])
            elif typ == 2:
                v = joint_axis[env, j]
            for k in range(3):
                J[env, point, k, j] = v[k]


@wp.kernel
def geometry_poses(
    body_R: wp.array2d(dtype=wp.mat33d),
    body_p: wp.array2d(dtype=wp.vec3d),
    geom_body: wp.array(dtype=wp.int32),
    geom_R: wp.array(dtype=wp.mat33d),
    geom_p: wp.array(dtype=wp.vec3d),
    out_R: wp.array2d(dtype=wp.mat33),
    out_p: wp.array2d(dtype=wp.vec3d),
):
    env, g = wp.tid()
    b = geom_body[g]
    out_R[env, g] = wp.mat33(body_R[env, b] @ geom_R[g])
    out_p[env, g] = body_R[env, b] @ geom_p[g] + body_p[env, b]


class GpuModel:
    def __init__(
        self,
        exported,
        batch,
        device="cuda:0",
        geom_soa=False,
    ):
        self.data = exported
        self.batch = batch
        self.device = device
        self.geom_soa = geom_soa
        wp.init()
        types = {
            "chains": wp.int32,
            "kind": wp.int32,
            "qindex": wp.int32,
            "optindex": wp.int32,
            "stepindex": wp.int32,
            "axis": wp.vec3d,
            "pre_R": wp.mat33d,
            "pre_p": wp.vec3d,
            "post_R": wp.mat33d,
            "post_p": wp.vec3d,
            "ancestor": wp.int32,
            "point_body": wp.int32,
            "point_local": wp.vec3d,
            "geom_body": wp.int32,
            "geom_R": wp.mat33d,
            "geom_p": wp.vec3d,
        }
        defaults = {"stepindex": np.full(exported["nb"], -1, np.int32)}  # earlier exports
        self.arrays = {
            k: wp.array(exported.get(k, defaults.get(k)), dtype=v, device=device)
            for k, v in types.items()
        }
        self.q = torch.zeros((batch, exported["nq"]), device=device, dtype=torch.float64)
        self.q_wp = wp.from_torch(self.q)
        self.body_R = wp.empty((batch, exported["nb"]), dtype=wp.mat33d, device=device)
        self.body_p = wp.empty((batch, exported["nb"]), dtype=wp.vec3d, device=device)
        self.joint_axis = wp.empty((batch, exported["nd"]), dtype=wp.vec3d, device=device)
        self.joint_p = wp.empty_like(self.joint_axis)
        npoints = len(exported["point_body"])
        ngeoms = len(exported["geom_body"])
        self.points_wp = wp.empty((batch, npoints), dtype=wp.vec3d, device=device)
        self.J_wp = wp.empty(
            (batch, npoints, 3, exported["nd"]),
            dtype=wp.float64,
            device=device,
        )
        self.points = wp.to_torch(self.points_wp)
        self.J = wp.to_torch(self.J_wp)
        shape = (ngeoms, batch) if geom_soa else (batch, ngeoms)
        self.geom_R_storage = wp.empty(shape, dtype=wp.mat33, device=device)
        self.geom_p_storage = wp.empty(shape, dtype=wp.vec3d, device=device)
        self.geom_R = self.geom_R_storage.transpose() if geom_soa else self.geom_R_storage
        self.geom_p = self.geom_p_storage.transpose() if geom_soa else self.geom_p_storage

    def forward(self, tracking_jacobians=True, geometry=True):
        a = self.arrays
        wp.launch(
            kinematics,
            (self.batch, self.data["nb"]),
            inputs=[
                self.q_wp,
                *[
                    a[k]
                    for k in [
                        "chains",
                        "kind",
                        "qindex",
                        "optindex",
                        "stepindex",
                        "axis",
                        "pre_R",
                        "pre_p",
                        "post_R",
                        "post_p",
                    ]
                ],
                self.body_R,
                self.body_p,
                self.joint_axis,
                self.joint_p,
            ],
            device=self.device,
        )
        wp.launch(
            tracking,
            (self.batch, len(self.data["point_body"])),
            inputs=[
                self.body_R,
                self.body_p,
                self.joint_axis,
                self.joint_p,
                *[a[k] for k in ["ancestor", "point_body", "point_local"]],
                self.points_wp,
                self.J_wp,
                int(tracking_jacobians),
            ],
            device=self.device,
        )
        if geometry:
            wp.launch(
                geometry_poses,
                (self.batch, len(self.data["geom_body"])),
                inputs=[
                    self.body_R,
                    self.body_p,
                    *[a[k] for k in ["geom_body", "geom_R", "geom_p"]],
                    self.geom_R,
                    self.geom_p,
                ],
                device=self.device,
            )
