# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N803, N806
"""Batched original convex geometry distances via MJWarp GJK/EPA functions.

Uses the installed implementation through an adapter; no simulator contact list,
shape approximation, collision margin, or physics solver is used.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from mujoco_warp._src.types import MJ_MAX_EPAFACES, MJ_MAX_EPAHORIZON

from .mjwarp_gjk import Geom, GJKResult, epa_phase, gjk_phase

wp.set_module_options({"enable_backward": False})


@wp.func
def make_geom(
    g: int,
    R: wp.mat33,
    p: wp.vec3,
    vertices: wp.array(dtype=wp.vec3),
    vert_start: wp.array(dtype=wp.int32),
    vert_count: wp.array(dtype=wp.int32),
    graph: wp.array(dtype=wp.int32),
    graph_start: wp.array(dtype=wp.int32),
    geom_size: wp.array(dtype=wp.vec3d),
):
    geom = Geom()
    geom.pos = p
    geom.rot = R
    geom.size = wp.vec3(geom_size[g])
    geom.margin = 0.0
    geom.vert = vertices
    geom.vertadr = vert_start[g]
    geom.vertnum = vert_count[g]
    geom.graph = graph
    geom.graphadr = graph_start[g]
    geom.index = -1
    return geom


@wp.kernel
def gjk_pairs(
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
    ga = make_geom(
        a, geom_R[env, a], wp.vec3(), vertices, vert_start, vert_count, graph, graph_start,
        geom_size,
    )
    gb = make_geom(
        b, geom_R[env, b], wp.vec3(delta), vertices, vert_start, vert_count, graph, graph_start,
        geom_size,
    )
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


@wp.func
def epa_distance(d: float, n: int, refine_failed: int, env: int, overflow: wp.array(dtype=wp.int32)):
    if n == 0:
        if refine_failed:
            # Select this pair for FP64 even if a broad-phase bound would pass.
            return wp.float64(wp.nan)
        wp.atomic_or(overflow, env, 2)
    return wp.float64(d)


@wp.kernel
def epa_pairs(
    geom_p: wp.array2d(dtype=wp.vec3d),
    pairs: wp.array(dtype=wp.vec2i),
    geom_type: wp.array(dtype=wp.int32),
    tolerance: float,
    iterations: int,
    epa_count: wp.array(dtype=wp.int32),
    epa_jobs: wp.array(dtype=wp.vec2i),
    epa_results: wp.array(dtype=GJKResult),
    epa_geoma: wp.array(dtype=Geom),
    epa_geomb: wp.array(dtype=Geom),
    vert: wp.array2d(dtype=wp.vec3),
    vert_index: wp.array2d(dtype=wp.int32),
    face: wp.array2d(dtype=wp.int32),
    pr: wp.array2d(dtype=wp.vec3),
    norm2: wp.array2d(dtype=wp.float32),
    horizon: wp.array2d(dtype=wp.int32),
    overflow: wp.array(dtype=wp.int32),
    distance: wp.array2d(dtype=wp.float64),
    witness_a: wp.array2d(dtype=wp.vec3d),
    witness_b: wp.array2d(dtype=wp.vec3d),
    peak_count: wp.array(dtype=wp.int32),
    refine_failed: int,
):
    i = wp.tid()
    if i == 0:
        wp.atomic_max(peak_count, 0, epa_count[0])
    if i >= epa_count[0]:
        return
    env, pair = epa_jobs[i][0], epa_jobs[i][1]
    a, b = pairs[pair][0], pairs[pair][1]
    d, n, w1, w2, faceid = epa_phase(
        tolerance,
        iterations,
        epa_results[i],
        epa_geoma[i],
        epa_geomb[i],
        geom_type[a],
        geom_type[b],
        vert[i],
        vert_index[i],
        face[i],
        pr[i],
        norm2[i],
        horizon[i],
        False,
        env,
        overflow,
    )
    origin = geom_p[env, pairs[pair][0]]
    distance[env, pair] = epa_distance(d, n, refine_failed, env, overflow)
    witness_a[env, pair] = origin + wp.vec3d(w1)
    witness_b[env, pair] = origin + wp.vec3d(w2)


class GpuCollision:
    refine_failed_epa = False

    def __init__(
        self,
        model,
        threshold=0.1,
        penetration_tolerance=0.002,
        gjk_iterations=64,
        epa_iterations=64,
        tolerance=1e-8,
        epa_capacity_per_world=256,
        pair_major=False,
        scratch=None,
        pair_storage=False,
        epa_workers=None,
        worker_stride=1,
    ):
        self.model = model
        d = model.data
        device = model.device
        B = model.batch
        M = len(d["pairs"])
        self.threshold = threshold
        self.penetration_tolerance = penetration_tolerance
        self.gjk_iterations = gjk_iterations
        self.epa_iterations = epa_iterations
        self.tolerance = tolerance
        self.pair_major = pair_major
        self.pair_storage = pair_storage
        types = {
            "vertices": wp.vec3,
            "vert_start": wp.int32,
            "vert_count": wp.int32,
            "mesh_graph": wp.int32,
            "graph_start": wp.int32,
            "geom_type": wp.int32,
            "geom_size": wp.vec3d,
            "radius": wp.float64,
            "pairs": wp.vec2i,
        }
        self.arrays = {k: wp.array(d[k], dtype=v, device=device) for k, v in types.items()}
        self.distance = self._pair_array(wp.float64)
        self.witness_a = self._pair_array(wp.vec3d)
        self.witness_b = self._pair_array(wp.vec3d)
        self.lower_wp = wp.empty((B, M), dtype=wp.float64, device=device)
        self.lower = wp.to_torch(self.lower_wp)
        capacity = B * epa_capacity_per_world
        if epa_workers is not None and epa_workers < 1:
            raise ValueError("Positive EPA worker count required")
        self.epa_worker_limit = epa_workers
        # A stride of 32 places each irregular query in its own warp. Logical
        # workers still visit every job and keep the same per-worker scratch.
        self.worker_stride = worker_stride
        workers = min(capacity, epa_workers or capacity)
        self.epa_workers = workers
        self.epa_capacity_per_world = epa_capacity_per_world
        self.epa_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.epa_peak = wp.zeros(1, dtype=wp.int32, device=device)
        self.epa_jobs = wp.empty(capacity, dtype=wp.vec2i, device=device)
        self.epa_results = wp.empty(capacity, dtype=GJKResult, device=device)
        self.epa_geoma = wp.empty(capacity, dtype=Geom, device=device)
        self.epa_geomb = wp.empty_like(self.epa_geoma)
        self.overflow = wp.zeros(B, dtype=wp.int32, device=device)
        N = epa_iterations
        self.scratch = (
            scratch
            if scratch is not None
            else [
                wp.empty((workers, 10 + 2 * N), dtype=wp.vec3, device=device),
                wp.empty((workers, 10 + 2 * N), dtype=wp.int32, device=device),
                wp.empty((workers, 6 + MJ_MAX_EPAFACES * N), dtype=wp.int32, device=device),
                wp.empty((workers, 6 + MJ_MAX_EPAFACES * N), dtype=wp.vec3, device=device),
                wp.empty((workers, 6 + MJ_MAX_EPAFACES * N), dtype=wp.float32, device=device),
                wp.empty((workers, MJ_MAX_EPAHORIZON), dtype=wp.int32, device=device),
            ]
        )
        if self.scratch[0].shape[0] < workers:
            raise ValueError("Shared EPA scratch capacity is too small")

    def launch_epa(self):
        kernel = epa_pairs
        if self.epa_worker_limit is not None:
            from .epa_bounded import epa_pairs_bounded

            kernel = epa_pairs_bounded
        m = self.model
        inputs = [
            m.geom_p,
            self.arrays["pairs"],
            self.arrays["geom_type"],
            self.tolerance,
            self.epa_iterations,
            self.epa_count,
            self.epa_jobs,
            self.epa_results,
            self.epa_geoma,
            self.epa_geomb,
            *self.scratch,
            self.overflow,
            self.distance,
            self.witness_a,
            self.witness_b,
            self.epa_peak,
            int(self.refine_failed_epa),
        ]
        if self.epa_worker_limit is not None:
            inputs.append(self.epa_workers)
            inputs.append(self.worker_stride)
        wp.launch(
            kernel,
            self.epa_workers * (self.worker_stride if self.epa_worker_limit is not None else 1),
            inputs=inputs,
            device=m.device,
            block_dim=256,
        )

    def _pair_array(self, dtype):
        m = self.model
        B = m.batch
        M = len(m.data["pairs"])
        array = wp.empty((M, B) if self.pair_storage else (B, M), dtype=dtype, device=m.device)
        return array.transpose() if self.pair_storage else array

    def query(self):
        m = self.model
        a = self.arrays
        self.epa_count.zero_()
        self.overflow.zero_()
        dims = (
            (len(m.data["pairs"]), m.batch) if self.pair_major else (m.batch, len(m.data["pairs"]))
        )
        wp.launch(
            gjk_pairs,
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

    def check(self):
        values = self.overflow.numpy()
        if np.any(values):
            raise RuntimeError(f"GPU collision overflow/error: {values}")


@wp.kernel
def collision_lower(
    distance: wp.array2d(dtype=wp.float64),
    threshold: wp.float64,
    tolerance: wp.float64,
    lower: wp.array2d(dtype=wp.float64),
):
    env, pair = wp.tid()
    d = distance[env, pair]
    lower[env, pair] = wp.float64(-1.0) if d > threshold else -d - tolerance
