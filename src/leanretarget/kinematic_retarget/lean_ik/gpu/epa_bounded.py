"""Keep all original EPA jobs while reusing scratch across a bounded worker pool."""

import warp as wp

from .collision import epa_distance
from .mjwarp_gjk import Geom, GJKResult, epa_phase

wp.set_module_options({"enable_backward": False})


@wp.kernel
def epa_pairs_bounded(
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
    workers: int,
    worker_stride: int,
):
    thread = wp.tid()
    if thread % worker_stride != 0:
        return
    worker = thread // worker_stride
    i = worker
    if worker == 0:
        wp.atomic_max(peak_count, 0, epa_count[0])
    # The GJK producer records an overflow before any missing job. Such a query
    # still fails the normal check; clipping here only prevents an invalid read.
    count = wp.min(epa_count[0], epa_jobs.shape[0])
    while i < count:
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
        origin = geom_p[env, pairs[pair][0]]
        distance[env, pair] = epa_distance(d, n, refine_failed, env, overflow)
        witness_a[env, pair] = origin + wp.vec3d(w1)
        witness_b[env, pair] = origin + wp.vec3d(w2)
        i += workers
