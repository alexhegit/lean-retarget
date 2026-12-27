# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N803, N806
"""Refine close convex pairs in FP64 with bounded, reusable EPA scratch memory."""

import warp as wp
from mujoco_warp._src.types import MJ_MAX_EPAFACES, MJ_MAX_EPAHORIZON

from .collision import GpuCollision, collision_lower
from .collision_cached import GpuCachedCollision, aabb_signed_lower
from .precision_source import load_precision_module

precision = load_precision_module()
Geom64 = precision.Geom
gjk_phase64 = precision.gjk_phase
epa_phase64 = precision.epa_phase
support64 = precision.support
wp.set_module_options({"enable_backward": False})


@wp.kernel
def select_close(
    distance: wp.array2d(dtype=wp.float64),
    threshold: wp.float64,
    count: wp.array(dtype=wp.int32),
    jobs: wp.array(dtype=wp.vec2i),
):
    pair, env = wp.tid()
    d = distance[env, pair]
    if wp.isnan(d) or d < threshold:
        i = wp.atomic_add(count, 0, 1)
        jobs[i] = wp.vec2i(env, pair)


@wp.func
def geom64(
    g: int,
    R: wp.mat33d,
    p: wp.vec3d,
    vertices: wp.array(dtype=wp.vec3d),
    starts: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    graph: wp.array(dtype=wp.int32),
    graph_start: wp.array(dtype=wp.int32),
    geom_size: wp.array(dtype=wp.vec3d),
):
    out = Geom64()
    out.pos = p
    out.rot = R
    out.size = geom_size[g]
    out.margin = wp.float64(0.0)
    out.vert = vertices
    out.vertadr = starts[g]
    out.vertnum = counts[g]
    out.graph = graph
    out.graphadr = graph_start[g]
    out.index = -1
    return out


@wp.kernel
def certify_pairs(
    body_R: wp.array2d(dtype=wp.mat33d),
    geom_body: wp.array(dtype=wp.int32),
    local_R: wp.array(dtype=wp.mat33d),
    geom_p: wp.array2d(dtype=wp.vec3d),
    vertices: wp.array(dtype=wp.vec3d),
    starts: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    graph: wp.array(dtype=wp.int32),
    graph_start: wp.array(dtype=wp.int32),
    geom_type: wp.array(dtype=wp.int32),
    geom_size: wp.array(dtype=wp.vec3d),
    radius: wp.array(dtype=wp.float64),
    pairs: wp.array(dtype=wp.vec2i),
    support_indices: wp.array2d(dtype=wp.vec2i),
    cached: int,
    hinted: int,
    bounded: int,
    bound_center: wp.array2d(dtype=wp.vec3d),
    bound_half: wp.array2d(dtype=wp.vec3d),
    epsilon: wp.float64,
    distance: wp.array2d(dtype=wp.float64),
    witness_a: wp.array2d(dtype=wp.vec3d),
    witness_b: wp.array2d(dtype=wp.vec3d),
    certificate: wp.array2d(dtype=wp.float64),
    count: wp.array(dtype=wp.int32),
    jobs: wp.array(dtype=wp.vec2i),
):
    pair, env = wp.tid()
    a, b = pairs[pair][0], pairs[pair][1]
    origin = geom_p[env, a]
    delta = geom_p[env, b] - origin
    sphere = wp.length(delta) - radius[a] - radius[b] - wp.float64(1e-12)
    if bounded:
        sphere = wp.max(
            sphere,
            aabb_signed_lower(
                bound_center[env, a], bound_half[env, a], bound_center[env, b], bound_half[env, b]
            ),
        )
    certificate[env, pair] = sphere
    if wp.isnan(distance[env, pair]):
        i = wp.atomic_add(count, 0, 1)
        jobs[i] = wp.vec2i(env, pair)
        return
    if sphere >= -epsilon + wp.float64(1e-10):
        return
    ga = geom64(
        a,
        body_R[env, geom_body[a]] @ local_R[a],
        wp.vec3d(),
        vertices,
        starts,
        counts,
        graph,
        graph_start,
        geom_size,
    )
    gb = geom64(
        b,
        body_R[env, geom_body[b]] @ local_R[b],
        delta,
        vertices,
        starts,
        counts,
        graph,
        graph_start,
        geom_size,
    )
    if cached:
        previous = support_indices[env, pair]
        ga.index = previous[0]
        gb.index = previous[1]
    d = distance[env, pair]
    normal = -delta
    if hinted and d > wp.float64(1e20):
        normal = witness_a[env, pair] - witness_b[env, pair]
    elif wp.abs(d) > wp.float64(1e-12) and d < wp.float64(0.1):
        normal = (witness_a[env, pair] - witness_b[env, pair]) / d
    norm = wp.length(normal)
    if wp.isfinite(norm) and norm > wp.float64(1e-12):
        normal = normal / norm
    else:
        normal = wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
    sa = support64(ga, geom_type[a], -normal)
    sb = support64(gb, geom_type[b], normal)
    if cached:
        support_indices[env, pair] = wp.vec2i(sa.cached_index, sb.cached_index)
    bound = wp.dot(normal, sa.point - sb.point) - wp.float64(1e-12)
    certificate[env, pair] = bound
    # A separating translation along this unit direction has length -bound.
    # Thus bound is a lower bound on the true signed distance. Only an
    # inconclusive certificate needs the full FP64 GJK/EPA computation.
    if bound < -epsilon + wp.float64(1e-10):
        i = wp.atomic_add(count, 0, 1)
        jobs[i] = wp.vec2i(env, pair)


@wp.kernel
def refine_pairs(
    body_R: wp.array2d(dtype=wp.mat33d),
    geom_body: wp.array(dtype=wp.int32),
    local_R: wp.array(dtype=wp.mat33d),
    geom_p: wp.array2d(dtype=wp.vec3d),
    vertices: wp.array(dtype=wp.vec3d),
    starts: wp.array(dtype=wp.int32),
    counts: wp.array(dtype=wp.int32),
    graph: wp.array(dtype=wp.int32),
    graph_start: wp.array(dtype=wp.int32),
    geom_type: wp.array(dtype=wp.int32),
    geom_size: wp.array(dtype=wp.vec3d),
    pairs: wp.array(dtype=wp.vec2i),
    count: wp.array(dtype=wp.int32),
    jobs: wp.array(dtype=wp.vec2i),
    ordered_jobs: wp.array(dtype=wp.vec2i),
    ordered_capacity: int,
    workers: int,
    worker_stride: int,
    iterations: int,
    vert: wp.array2d(dtype=wp.vec3d),
    vert_index: wp.array2d(dtype=wp.int32),
    face: wp.array2d(dtype=wp.int32),
    pr: wp.array2d(dtype=wp.vec3d),
    norm2: wp.array2d(dtype=wp.float64),
    horizon: wp.array2d(dtype=wp.int32),
    overflow: wp.array(dtype=wp.int32),
    distance: wp.array2d(dtype=wp.float64),
    witness_a: wp.array2d(dtype=wp.vec3d),
    witness_b: wp.array2d(dtype=wp.vec3d),
    failures: wp.array2d(dtype=wp.int32),
    certificate: wp.array2d(dtype=wp.float64),
    peak_gap: wp.array(dtype=wp.float64),
    restarts: wp.array(dtype=wp.int32),
):
    thread = wp.tid()
    if thread % worker_stride != 0:
        return
    worker = thread // worker_stride
    job = worker
    while job < count[0]:
        assignment = jobs[job]
        if ordered_capacity > 0 and count[0] <= ordered_capacity:
            assignment = ordered_jobs[job]
        env, pair = assignment[0], assignment[1]
        a, b = pairs[pair][0], pairs[pair][1]
        origin = geom_p[env, a]
        delta = geom_p[env, b] - origin
        ga = geom64(
            a,
            body_R[env, geom_body[a]] @ local_R[a],
            wp.vec3d(),
            vertices,
            starts,
            counts,
            graph,
            graph_start,
            geom_size,
        )
        gb = geom64(
            b,
            body_R[env, geom_body[b]] @ local_R[b],
            delta,
            vertices,
            starts,
            counts,
            graph,
            graph_start,
            geom_size,
        )
        d = wp.float64(0.0)
        n = int(1)
        w1 = wp.vec3d()
        w2 = wp.vec3d()
        lower = certificate[env, pair]
        retry_epa = wp.isnan(distance[env, pair])
        converged = bool(False)
        for attempt in range(3):
            x1, x2 = wp.vec3d(ga.pos), wp.vec3d(gb.pos)
            if attempt > 0:
                # Degenerate initial simplices can return zero for an overlap.
                # Restart only loose queries, from actual current hull vertices.
                direction = wp.vec3d(wp.float64(1.0), wp.float64(0.371), wp.float64(0.123))
                if attempt == 2:
                    direction = wp.vec3d(wp.float64(0.17), wp.float64(1.0), wp.float64(0.631))
                direction = wp.normalize(direction)
                sa = support64(ga, geom_type[a], direction)
                sb = support64(gb, geom_type[b], -direction)
                x1, x2 = wp.vec3d(sa.point), wp.vec3d(sb.point)
                ga.index = sa.cached_index
                gb.index = sb.cached_index
                wp.atomic_add(restarts, 0, 1)
            needs_epa, d, n, w1, w2, result, ga, gb = gjk_phase64(
                wp.float64(1e-11),
                wp.float64(1e30),
                iterations,
                ga,
                gb,
                geom_type[a],
                geom_type[b],
                x1,
                x2,
            )
            if needs_epa:
                d, n, w1, w2, faceid = epa_phase64(
                    wp.float64(1e-11),
                    iterations,
                    result,
                    ga,
                    gb,
                    geom_type[a],
                    geom_type[b],
                    vert[worker],
                    vert_index[worker],
                    face[worker],
                    pr[worker],
                    norm2[worker],
                    horizon[worker],
                    False,
                    env,
                    overflow,
                )
            # GJK may return a capsule shrunk to its center segment after
            # inflating the witnesses. Certificates and retries need the full shape.
            ga.size = geom_size[a]
            gb.size = geom_size[b]
            # A successful EPA return alone is insufficient as a feasibility proof.
            # Recompute a conservative support bound along its returned direction.
            normal = -delta
            if wp.abs(d) > wp.float64(1e-12) and wp.length(w1 - w2) > wp.float64(1e-12):
                normal = (w1 - w2) / d
            norm = wp.length(normal)
            if wp.isfinite(norm) and norm > wp.float64(1e-12):
                normal = normal / norm
            else:
                normal = wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
            sa = support64(ga, geom_type[a], -normal)
            sb = support64(gb, geom_type[b], normal)
            lower = wp.max(lower, wp.dot(normal, sa.point - sb.point) - wp.float64(1e-12))
            converged = n != 0 and wp.abs(d - lower) <= wp.float64(1e-8)
            if retry_epa and converged:
                # The QP consumes the witness points as well as their signed distance.
                converged = wp.abs(wp.length(w1 - w2) - wp.abs(d)) <= wp.float64(1e-8)
            if converged:
                break
        if n == 0 or not wp.isfinite(d) or not wp.isfinite(lower) or (retry_epa and not converged):
            wp.atomic_or(overflow, env, 2)
            failures[env, pair] = 1
        distance[env, pair] = d
        witness_a[env, pair] = origin + w1
        witness_b[env, pair] = origin + w2
        certificate[env, pair] = lower
        wp.atomic_max(peak_gap, 0, wp.abs(d - lower))
        job += workers


class GpuPrecisionCollision(GpuCollision):
    refine_failed_epa = True

    def __init__(
        self,
        *args,
        refine_threshold=0.005,
        precision_workers=16384,
        precision_iterations=128,
        certify=False,
        precision_scratch=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        m = self.model
        B = m.batch
        M = len(m.data["pairs"])
        N = precision_iterations
        self.refine_threshold = refine_threshold
        self.precision_iterations = N
        self.certify = certify
        self.precision_workers = min(precision_workers, B * M)
        workers = self.precision_workers
        self.precision_vertices = wp.array(m.data["vertices"], dtype=wp.vec3d, device=m.device)
        self.precision_count = wp.zeros(1, dtype=wp.int32, device=m.device)
        self.precision_failures = wp.zeros((B, M), dtype=wp.int32, device=m.device)
        self.precision_jobs = wp.empty(B * M, dtype=wp.vec2i, device=m.device)
        self.empty_ordered_jobs = wp.empty(1, dtype=wp.vec2i, device=m.device)
        self.certificates = self._pair_array(wp.float64)
        self.precision_peak_gap = wp.zeros(1, dtype=wp.float64, device=m.device)
        self.precision_restarts = wp.zeros(1, dtype=wp.int32, device=m.device)
        self.empty_support_indices = wp.empty((1, 1), dtype=wp.vec2i, device=m.device)
        self.empty_bounds = wp.empty((1, 1), dtype=wp.vec3d, device=m.device)
        self.precision_scratch = (
            precision_scratch
            if precision_scratch is not None
            else [
                wp.empty((workers, 10 + 2 * N), dtype=wp.vec3d, device=m.device),
                wp.empty((workers, 10 + 2 * N), dtype=wp.int32, device=m.device),
                wp.empty((workers, 6 + MJ_MAX_EPAFACES * N), dtype=wp.int32, device=m.device),
                wp.empty((workers, 6 + MJ_MAX_EPAFACES * N), dtype=wp.vec3d, device=m.device),
                wp.empty((workers, 6 + MJ_MAX_EPAFACES * N), dtype=wp.float64, device=m.device),
                wp.empty((workers, MJ_MAX_EPAHORIZON), dtype=wp.int32, device=m.device),
            ]
        )
        if self.precision_scratch[0].shape[0] < workers:
            raise ValueError("Shared FP64 EPA scratch capacity is too small")

    def query(self):
        super().query()
        self.refine_distances()

    def validate_distances(self, tolerance=0.0):
        """Certify the new pose using old directions only as search hints.

        A certificate is recomputed from the current FP64 convex support points.
        Any direction is valid; an inconclusive one triggers full FP64 geometry.
        The caller's existing acceptance tolerance only controls refinement:
        a fresh lower bound that already passes that criterion needs no EPA.
        Safe pairs retain stale witnesses, so this is an acceptance-only query.
        """
        if not self.certify:
            raise ValueError("Validation-only query requires certificates")
        self.overflow.zero_()
        self.refine_distances(acceptance_tolerance=tolerance)

    def refine_distances(self, acceptance_tolerance=0.0):
        m = self.model
        a = self.arrays
        self.precision_count.zero_()
        self.precision_failures.zero_()
        if self.certify:
            wp.launch(
                certify_pairs,
                (len(m.data["pairs"]), m.batch),
                inputs=[
                    m.body_R,
                    m.arrays["geom_body"],
                    m.arrays["geom_R"],
                    m.geom_p,
                    self.precision_vertices,
                    *[
                        a[k]
                        for k in [
                            "vert_start",
                            "vert_count",
                            "mesh_graph",
                            "graph_start",
                            "geom_type",
                            "geom_size",
                            "radius",
                            "pairs",
                        ]
                    ],
                    getattr(self, "cached", self.empty_support_indices),
                    int(hasattr(self, "cached")),
                    int(getattr(self, "cutoff_hints", False)),
                    0,
                    self.empty_bounds,
                    self.empty_bounds,
                    self.penetration_tolerance + acceptance_tolerance,
                    self.distance,
                    self.witness_a,
                    self.witness_b,
                    self.certificates,
                    self.precision_count,
                    self.precision_jobs,
                ],
                device=m.device,
            )
        else:
            self.certificates.fill_(-1e30)
            wp.launch(
                select_close,
                (len(m.data["pairs"]), m.batch),
                inputs=[
                    self.distance,
                    self.refine_threshold,
                    self.precision_count,
                    self.precision_jobs,
                ],
                device=m.device,
            )
        wp.launch(
            refine_pairs,
            self.precision_workers * self.worker_stride,
            inputs=[
                m.body_R,
                m.arrays["geom_body"],
                m.arrays["geom_R"],
                m.geom_p,
                self.precision_vertices,
                *[a[k] for k in [
                    "vert_start", "vert_count", "mesh_graph", "graph_start",
                    "geom_type", "geom_size", "pairs",
                ]],
                self.precision_count,
                self.precision_jobs,
                self.empty_ordered_jobs,
                0,
                self.precision_workers,
                self.worker_stride,
                self.precision_iterations,
                *self.precision_scratch,
                self.overflow,
                self.distance,
                self.witness_a,
                self.witness_b,
                self.precision_failures,
                self.certificates,
                self.precision_peak_gap,
                self.precision_restarts,
            ],
            device=m.device,
            block_dim=128,
        )
        wp.launch(
            collision_lower,
            self.distance.shape,
            inputs=[self.distance, self.threshold, self.penetration_tolerance, self.lower_wp],
            device=m.device,
        )


class GpuCachedCertifiedCollision(GpuPrecisionCollision, GpuCachedCollision):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, certify=True, **kwargs)
