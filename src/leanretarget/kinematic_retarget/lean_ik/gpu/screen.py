# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N803
"""Cutoff GJK with FP64 support certificates, and the geometric QP failure fallback.

Pairs beyond the detection threshold stop GJK early; a fresh FP64 support bound along the
returned direction still certifies them. The fallback recomputes the complete original
geometry for a step whose QP failed its checks.
"""

import torch
import warp as wp

from .collision import make_geom
from .cutoff_source import load_cutoff_module
from .mjwarp_gjk import Geom, GJKResult
from .precision import GpuCachedCertifiedCollision, geom64, support64

cutoff_phase = load_cutoff_module().gjk_phase

wp.set_module_options({"enable_backward": False})


@wp.kernel
def cutoff_gjk_pairs(
    geom_R: wp.array2d(dtype=wp.mat33),
    geom_p: wp.array2d(dtype=wp.vec3d),
    vertices: wp.array(dtype=wp.vec3),
    vert_start: wp.array(dtype=wp.int32),
    vert_count: wp.array(dtype=wp.int32),
    graph: wp.array(dtype=wp.int32),
    graph_start: wp.array(dtype=wp.int32),
    geom_type: wp.array(dtype=wp.int32),
    geom_size: wp.array(dtype=wp.vec3d),
    radius: wp.array(dtype=wp.float64),
    pairs: wp.array(dtype=wp.vec2i),
    worker_stride: int,
    threshold: float,
    tolerance: float,
    iterations: int,
    cached: wp.array2d(dtype=wp.vec2i),
    prechecked: int,
    skip: wp.array2d(dtype=wp.int32),
    distance: wp.array2d(dtype=wp.float64),
    witness_a: wp.array2d(dtype=wp.vec3d),
    witness_b: wp.array2d(dtype=wp.vec3d),
    epa_count: wp.array(dtype=wp.int32),
    epa_jobs: wp.array(dtype=wp.vec2i),
    epa_results: wp.array(dtype=GJKResult),
    epa_geoma: wp.array(dtype=Geom),
    epa_geomb: wp.array(dtype=Geom),
    overflow: wp.array(dtype=wp.int32),
):
    tid, env = wp.tid()
    if tid % worker_stride != 0:
        return
    pair = tid // worker_stride
    if prechecked and skip[env, pair]:
        return
    a, b = pairs[pair][0], pairs[pair][1]
    origin = geom_p[env, a]
    delta = geom_p[env, b] - origin
    distance[env, pair] = wp.float64(1.0e30)
    if wp.length(delta) - radius[a] - radius[b] > wp.float64(threshold):
        return
    ga = make_geom(
        a, geom_R[env, a], wp.vec3(), vertices, vert_start, vert_count, graph, graph_start,
        geom_size,
    )
    gb = make_geom(
        b, geom_R[env, b], wp.vec3(delta), vertices, vert_start, vert_count, graph, graph_start,
        geom_size,
    )
    previous = cached[env, pair]
    ga.index = previous[0]
    gb.index = previous[1]
    needs_epa, d, n, w1, w2, result, ga, gb = cutoff_phase(
        tolerance,
        threshold,
        iterations,
        ga,
        gb,
        geom_type[a],
        geom_type[b],
        ga.pos,
        gb.pos,
    )
    cached[env, pair] = wp.vec2i(ga.index, gb.index)
    distance[env, pair] = wp.float64(d)
    witness_a[env, pair] = origin + wp.vec3d(w1)
    witness_b[env, pair] = origin + wp.vec3d(w2)
    if needs_epa:
        idx = wp.atomic_add(epa_count, 0, 1)
        if idx >= epa_jobs.shape[0]:
            wp.atomic_or(overflow, env, 1)
            return
        epa_jobs[idx] = wp.vec2i(env, pair)
        epa_results[idx] = result
        epa_geoma[idx] = ga
        epa_geomb[idx] = gb


@wp.kernel
def strengthen_cutoff(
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
    cached: wp.array2d(dtype=wp.vec2i),
    threshold: wp.float64,
    distance: wp.array2d(dtype=wp.float64),
    witness_a: wp.array2d(dtype=wp.vec3d),
    witness_b: wp.array2d(dtype=wp.vec3d),
    certificates: wp.array2d(dtype=wp.float64),
):
    pair, env = wp.tid()
    if distance[env, pair] <= threshold:
        return
    a, b = pairs[pair][0], pairs[pair][1]
    origin = geom_p[env, a]
    delta = geom_p[env, b] - origin
    # Sphere-culled pairs have no current GJK hint. Their fresh sphere lower
    # bound is already larger than the query radius.
    if wp.length(delta) - radius[a] - radius[b] > threshold:
        return
    direction = witness_a[env, pair] - witness_b[env, pair]
    norm = wp.length(direction)
    if not wp.isfinite(norm) or norm < wp.float64(1e-12):
        return
    direction = direction / norm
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
    previous = cached[env, pair]
    ga.index = previous[0]
    gb.index = previous[1]
    sa = support64(ga, geom_type[a], -direction)
    sb = support64(gb, geom_type[b], direction)
    bound = wp.dot(direction, sa.point - sb.point) - wp.float64(1e-12)
    certificates[env, pair] = wp.max(certificates[env, pair], bound)
    cached[env, pair] = wp.vec2i(sa.cached_index, sb.cached_index)


class GpuScreeningCollision(GpuCachedCertifiedCollision):
    def __init__(
        self,
        *args,
        gjk_block=256,
        gjk_stride=1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.cutoff_hints = True
        self.gjk_block = gjk_block
        self.gjk_stride = gjk_stride
        self.no_skip = wp.empty((1, 1), dtype=wp.int32, device=self.model.device)

    def query(self):
        m = self.model
        a = self.arrays
        self.epa_count.zero_()
        self.overflow.zero_()
        wp.launch(
            cutoff_gjk_pairs,
            (len(m.data["pairs"]) * self.gjk_stride, m.batch),
            inputs=[
                m.geom_R,
                m.geom_p,
                *[
                    a[k]
                    for k in [
                        "vertices",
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
                self.gjk_stride,
                self.threshold,
                self.tolerance,
                self.gjk_iterations,
                self.cached,
                0,
                self.no_skip,
                self.distance,
                self.witness_a,
                self.witness_b,
                self.epa_count,
                self.epa_jobs,
                self.epa_results,
                self.epa_geoma,
                self.epa_geomb,
                self.overflow,
            ],
            device=m.device,
            block_dim=self.gjk_block,
        )
        self.launch_epa()
        self.refine_distances()
        wp.launch(
            strengthen_cutoff,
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
                self.cached,
                self.threshold,
                self.distance,
                self.witness_a,
                self.witness_b,
                self.certificates,
            ],
            device=m.device,
        )


class GeometricSubsetFallback:
    """Recompute the original complete geometry only for inconclusive slots."""

    def __init__(self, rows, initial_rows=64, iterations=32, qp_options=None):
        self.rows = rows
        self.initial_rows = initial_rows
        self.iterations = iterations
        self.qp_options = qp_options or {}
        self.cache = {}
        self.calls = 0
        self.total_slots = 0
        self.capacity_histogram = {}

    def __call__(self, P, c, lo, hi, mask, x, stats):
        from .lazy import LazyRows, LazyScreenedQp
        from .model import GpuModel

        original = self.rows.model
        geometry = self.rows.collision
        ids = mask.nonzero().flatten()
        count = len(ids)
        capacity = min(original.batch, 1 << (count - 1).bit_length())
        selected = torch.cat([ids, ids[-1:].expand(capacity - count)])
        self.calls += 1
        self.total_slots += count
        self.capacity_histogram[capacity] = self.capacity_histogram.get(capacity, 0) + 1
        if capacity not in self.cache:
            model = GpuModel(
                original.data,
                capacity,
                original.device,
                geom_soa=original.geom_soa,
            )
            collision = GpuCachedCertifiedCollision(
                model,
                threshold=geometry.threshold,
                penetration_tolerance=geometry.penetration_tolerance,
                pair_major=geometry.pair_major,
                epa_capacity_per_world=geometry.epa_capacity_per_world,
                scratch=geometry.scratch,
                precision_scratch=geometry.precision_scratch,
                precision_workers=geometry.precision_workers,
                worker_stride=geometry.worker_stride,
                pair_storage=geometry.pair_storage,
                epa_workers=geometry.epa_worker_limit,
            )
            solver = LazyScreenedQp(
                LazyRows(collision),
                initial_rows=self.initial_rows,
                iterations=self.iterations,
                qp_options=self.qp_options,
            )
            self.cache[capacity] = (model, collision, solver)
        model, collision, solver = self.cache[capacity]
        model.q.copy_(original.q[selected])
        model.forward(tracking_jacobians=False)
        collision.query()
        collision.check()
        repaired, diagnostics = solver(P[selected], c[selected], lo[selected], hi[selected])
        output = x.clone()
        output[ids] = repaired[:count]
        checked = {k: v.clone() for k, v in stats.items()}
        # Active-set and IPM solvers expose different auxiliary diagnostics.
        # Only these common KKT residuals govern acceptance of the replaced slots.
        for key in ("violation", "dual", "gap"):
            checked[key][ids] = diagnostics[key][:count]
        return output, checked
