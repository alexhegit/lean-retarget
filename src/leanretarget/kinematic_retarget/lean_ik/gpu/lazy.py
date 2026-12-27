# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N803, N806
"""Exact collision Jacobian products and selected rows without a full dense A.

For a frozen collision linearization, A @ step is evaluated using body spatial
velocities. All original inequalities are still checked after every QP solve.
"""

import torch
import warp as wp

from .qp import CapturedQp, solve_factor

wp.set_module_options({"enable_backward": False})


@wp.kernel
def body_velocity(
    step: wp.array2d(dtype=wp.float64),
    ancestor: wp.array2d(dtype=wp.int32),
    body_p: wp.array2d(dtype=wp.vec3d),
    joint_axis: wp.array2d(dtype=wp.vec3d),
    joint_p: wp.array2d(dtype=wp.vec3d),
    linear: wp.array2d(dtype=wp.vec3d),
    angular: wp.array2d(dtype=wp.vec3d),
):
    env, body = wp.tid()
    v = wp.vec3d()
    w = wp.vec3d()
    p = body_p[env, body]
    for j in range(step.shape[1]):
        typ = ancestor[body, j]
        if typ == 1:
            axis = joint_axis[env, j] * step[env, j]
            w += axis
            v += wp.cross(axis, p - joint_p[env, j])
        elif typ == 2:
            v += joint_axis[env, j] * step[env, j]
    linear[env, body] = v
    angular[env, body] = w


@wp.kernel
def project_rows(
    pairs: wp.array(dtype=wp.vec2i),
    geom_body: wp.array(dtype=wp.int32),
    body_p: wp.array2d(dtype=wp.vec3d),
    linear: wp.array2d(dtype=wp.vec3d),
    angular: wp.array2d(dtype=wp.vec3d),
    distance: wp.array2d(dtype=wp.float64),
    witness_a: wp.array2d(dtype=wp.vec3d),
    witness_b: wp.array2d(dtype=wp.vec3d),
    threshold: wp.float64,
    output: wp.array2d(dtype=wp.float64),
):
    env, pair = wp.tid()
    d = distance[env, pair]
    if d > threshold:
        output[env, pair] = wp.float64(0.0)
        return
    a, b = geom_body[pairs[pair][0]], geom_body[pairs[pair][1]]
    pa, pb = witness_a[env, pair], witness_b[env, pair]
    n = wp.vec3d()
    if wp.abs(d) > wp.float64(1.0e-12):
        n = (pa - pb) / d
    va = linear[env, a] + wp.cross(angular[env, a], pa - body_p[env, a])
    vb = linear[env, b] + wp.cross(angular[env, b], pb - body_p[env, b])
    output[env, pair] = wp.dot(n, va - vb)


@wp.kernel
def selected_rows(
    selected: wp.array2d(dtype=wp.int32),
    pairs: wp.array(dtype=wp.vec2i),
    geom_body: wp.array(dtype=wp.int32),
    ancestor: wp.array2d(dtype=wp.int32),
    joint_axis: wp.array2d(dtype=wp.vec3d),
    joint_p: wp.array2d(dtype=wp.vec3d),
    distance: wp.array2d(dtype=wp.float64),
    witness_a: wp.array2d(dtype=wp.vec3d),
    witness_b: wp.array2d(dtype=wp.vec3d),
    threshold: wp.float64,
    tolerance: wp.float64,
    A: wp.array3d(dtype=wp.float64),
    lower: wp.array2d(dtype=wp.float64),
):
    env, row, j = wp.tid()
    pair = selected[env, row]
    d = distance[env, pair]
    if d > threshold:
        A[env, row, j] = wp.float64(0.0)
        if j == 0:
            lower[env, row] = wp.float64(-1.0)
        return
    a, b = geom_body[pairs[pair][0]], geom_body[pairs[pair][1]]
    pa, pb = witness_a[env, pair], witness_b[env, pair]
    n = wp.vec3d()
    if wp.abs(d) > wp.float64(1.0e-12):
        n = (pa - pb) / d
    va, vb = wp.vec3d(), wp.vec3d()
    if ancestor[a, j] == 1:
        va = wp.cross(joint_axis[env, j], pa - joint_p[env, j])
    elif ancestor[a, j] == 2:
        va = joint_axis[env, j]
    if ancestor[b, j] == 1:
        vb = wp.cross(joint_axis[env, j], pb - joint_p[env, j])
    elif ancestor[b, j] == 2:
        vb = joint_axis[env, j]
    A[env, row, j] = wp.dot(n, va - vb)
    if j == 0:
        lower[env, row] = -d - tolerance


class LazyRows:
    def __init__(self, collision):
        self.collision = collision
        self.model = collision.model
        m = self.model
        self.step = torch.empty((m.batch, m.data["nd"]), device=m.device, dtype=torch.float64)
        self.step_wp = wp.from_torch(self.step)
        self.linear = wp.empty((m.batch, m.data["nb"]), device=m.device, dtype=wp.vec3d)
        self.angular = wp.empty_like(self.linear)
        self.output_wp = wp.empty_like(collision.distance)
        self.output = wp.to_torch(self.output_wp)
        self.workspaces = {}

    def project(self, step):
        m = self.model
        c = self.collision
        self.step.copy_(step)
        wp.launch(
            body_velocity,
            self.linear.shape,
            inputs=[
                self.step_wp,
                m.arrays["ancestor"],
                m.body_p,
                m.joint_axis,
                m.joint_p,
                self.linear,
                self.angular,
            ],
            device=m.device,
        )
        wp.launch(
            project_rows,
            self.output_wp.shape,
            inputs=[
                c.arrays["pairs"],
                m.arrays["geom_body"],
                m.body_p,
                self.linear,
                self.angular,
                c.distance,
                c.witness_a,
                c.witness_b,
                c.threshold,
                self.output_wp,
            ],
            device=m.device,
        )
        return self.output

    def gather(self, indices):
        m = self.model
        c = self.collision
        count = indices.shape[1]
        n = m.data["nd"]
        if count not in self.workspaces:
            selected = torch.empty((m.batch, count), device=m.device, dtype=torch.int32)
            A = wp.empty((m.batch, count, n), device=m.device, dtype=wp.float64)
            lower = wp.empty((m.batch, count), device=m.device, dtype=wp.float64)
            self.workspaces[count] = (
                selected,
                wp.from_torch(selected),
                A,
                lower,
                wp.to_torch(A),
                wp.to_torch(lower),
            )
        selected, selected_wp, A, lower, At, lt = self.workspaces[count]
        selected.copy_(indices)
        wp.launch(
            selected_rows,
            A.shape,
            inputs=[
                selected_wp,
                c.arrays["pairs"],
                m.arrays["geom_body"],
                m.arrays["ancestor"],
                m.joint_axis,
                m.joint_p,
                c.distance,
                c.witness_a,
                c.witness_b,
                c.threshold,
                c.penetration_tolerance,
                A,
                lower,
            ],
            device=m.device,
        )
        return At, lt


class LazyScreenedQp:
    def __init__(self, rows, initial_rows=32, iterations=24, qp_options=None):
        self.rows = rows
        self.initial_rows = initial_rows
        self.iterations = iterations
        self.workspaces = {}
        self.calls = 0
        self.rounds = 0
        self.row_histogram = {}
        self.qp_options = qp_options or {}
        self.backstops = {}
        self.numeric_fallbacks = 0

    def __call__(self, P, c, lo, hi):
        lower = self.rows.collision.lower
        M = lower.shape[1]
        factor, _ = torch.linalg.cholesky_ex(P, check_errors=False)
        prediction = solve_factor(factor, -c[:, :, None]).squeeze(-1).clamp(lo, hi)
        scores = lower - self.rows.project(prediction)
        count = min(self.initial_rows, M)
        indices = scores.topk(count, dim=1).indices
        self.calls += 1
        while True:
            A, selected_lower = self.rows.gather(indices)
            inputs = [P, c, A, selected_lower, lo, hi]
            if count not in self.workspaces:
                options = dict(self.qp_options)
                if count >= 256:
                    # Large all-frame restoration sets otherwise materialize
                    # a batch of quadratic-size dual Gram matrices. The
                    # matrix-free kernel keeps every row and the same KKT gate.
                    options["matrix_free"] = True
                self.workspaces[count] = CapturedQp(
                    inputs, method="cuda_active", iterations=self.iterations, **options
                )
            x, stats = self.workspaces[count](inputs)
            inaccurate = (
                (~torch.isfinite(x).all(-1))
                | (stats["violation"] > 1e-8)
                | (stats["dual"] > 1e-7)
                | (stats["gap"] > 1e-9)
            )
            if bool(inaccurate.any()):
                self.numeric_fallbacks += 1
                if count not in self.backstops:
                    self.backstops[count] = CapturedQp(inputs, iterations=32)
                x, stats = self.backstops[count](inputs)
            self.rounds += 1
            self.row_histogram[count] = self.row_histogram.get(count, 0) + 1
            violations = lower - self.rows.project(x)
            full = violations.clamp_min(0).amax(-1)
            stats = {**stats, "violation": torch.maximum(stats["violation"], full)}
            if not torch.isfinite(x).all() or bool((full <= 1e-8).all()) or count == M:
                return x, stats
            new_count = min(count * 2, M)
            violations = violations.scatter(1, indices, -torch.inf)
            indices = torch.cat([indices, violations.topk(new_count - count, dim=1).indices], dim=1)
            count = new_count
