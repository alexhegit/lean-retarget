# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N803, N806
"""Original convex GJK/EPA, reusing only support-search starting vertices."""

import warp as wp

from .collision import GpuCollision, collision_lower, make_geom
from .mjwarp_gjk import Geom, GJKResult, gjk_phase

wp.set_module_options({"enable_backward": False})


@wp.func
def aabb_signed_lower(ca: wp.vec3d, ha: wp.vec3d, cb: wp.vec3d, hb: wp.vec3d):
    gap = wp.vec3d(wp.abs(cb[0] - ca[0]), wp.abs(cb[1] - ca[1]), wp.abs(cb[2] - ca[2])) - ha - hb
    axial = wp.max(gap[0], wp.max(gap[1], gap[2]))
    if axial > wp.float64(0.0):
        return wp.length(
            wp.vec3d(
                wp.max(gap[0], wp.float64(0.0)),
                wp.max(gap[1], wp.float64(0.0)),
                wp.max(gap[2], wp.float64(0.0)),
            )
        ) - wp.float64(1e-12)
    return axial - wp.float64(1e-12)


@wp.kernel
def cached_gjk_pairs(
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
    threshold: float,
    tolerance: float,
    iterations: int,
    pair_major: int,
    cached: wp.array2d(dtype=wp.vec2i),
    bounded: int,
    bound_center: wp.array2d(dtype=wp.vec3d),
    bound_half: wp.array2d(dtype=wp.vec3d),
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
    first, second = wp.tid()
    env, pair = first, second
    if pair_major:
        env, pair = second, first
    a, b = pairs[pair][0], pairs[pair][1]
    origin = geom_p[env, a]
    delta = geom_p[env, b] - origin
    distance[env, pair] = wp.float64(1.0e30)
    if wp.length(delta) - radius[a] - radius[b] > wp.float64(threshold):
        return
    if bounded:
        bound = aabb_signed_lower(
            bound_center[env, a], bound_half[env, a], bound_center[env, b], bound_half[env, b]
        )
        if bound > wp.float64(threshold):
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
    needs_epa, d, n, w1, w2, result, ga, gb = gjk_phase(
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


class GpuCachedCollision(GpuCollision):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cached = self._pair_array(wp.vec2i)
        wp.to_torch(self.cached).fill_(-1)
        self.no_bounds = wp.empty((1, 1), dtype=wp.vec3d, device=self.model.device)

    def reset(self):
        wp.to_torch(self.cached).fill_(-1)

    def query(self):
        m = self.model
        a = self.arrays
        self.epa_count.zero_()
        self.overflow.zero_()
        dims = (
            (len(m.data["pairs"]), m.batch) if self.pair_major else (m.batch, len(m.data["pairs"]))
        )
        wp.launch(
            cached_gjk_pairs,
            dims,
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
                self.threshold,
                self.tolerance,
                self.gjk_iterations,
                int(self.pair_major),
                self.cached,
                0,
                self.no_bounds,
                self.no_bounds,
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
        )
        self.launch_epa()
        wp.launch(
            collision_lower,
            self.distance.shape,
            inputs=[self.distance, self.threshold, self.penetration_tolerance, self.lower_wp],
            device=m.device,
        )
