# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N806
"""Sequential trajectory SQP with the batched GPU geometry and QP kernels."""

import time

import numpy as np
import torch

from .accept import GpuSolveError, minimum_for_acceptance
from .free_steps import FreeSteps
from .lazy import LazyRows
from .model import GpuModel
from .precision_source import configure_polytope_floor
from .sequential import FramePrediction, SequentialAcceptance
from .step import CapturedIteration, iteration_status, qp_failed


def solve_trajectory(solver, *, model_export=None, geometry_terms=True):
    """Return every optimized pose, retaining the actual preceding output as anchor.

    An optimized free body is solved in steps from the preceding frame's pose. On return its
    poses are the base positions in ``solver.source["locked"]`` and its returned steps are zero.

    ``geometry_terms=False`` leaves the per-frame geometry terms out of the summary, for a caller
    that reports the terms of a later trajectory.
    """
    started = time.perf_counter()
    config = solver.config
    torch.cuda.set_device(config["gpu_device"])
    configure_polytope_floor(1e-22)
    from .screen import GeometricSubsetFallback, GpuScreeningCollision

    exported = model_export if model_export is not None else solver.exported
    source = solver.source
    initial_seed, initialization = None, None
    first_frame_options = config["first_frame_trust_region"]
    first_frame_summary = None
    if config["first_frame_two_stage"]:
        from .initialization import initialize_first_frame

        initial_seed, initialization = initialize_first_frame(solver, exported, source)
    frames = len(source["human"])
    n = exported["nd"]
    model = GpuModel(
        exported,
        1,
        device=config["gpu_device"],
        geom_soa=True,
    )
    collision = GpuScreeningCollision(
        model,
        threshold=config["collision_detection_threshold_m"],
        penetration_tolerance=config["penetration_tolerance_m"],
        pair_major=True,
        pair_storage=True,
        epa_capacity_per_world=max(64, len(exported["pairs"])),
        # One trajectory has few costly contacts. Spread independent queries
        # across SMs instead of serializing divergent jobs in one warp.
        epa_workers=128,
        worker_stride=32,
        gjk_block=32,
        gjk_stride=32,
    )

    def tensor(value, dtype=torch.float64):
        return torch.as_tensor(value, device=model.device, dtype=dtype)

    data = {key: tensor(value) for key, value in source.items()}
    from ..objective import MeshGeometry

    # The sequential pass may weigh motion less than the whole-trajectory joint optimization.
    geometry = MeshGeometry(
        solver, source, model.device, metric=getattr(solver, "sequential_motion_metric", None)
    )
    opt = tensor(exported["optimized_indices"], torch.int64)
    steps = FreeSteps(exported, model.device)
    low, high = tensor(solver.optimized_lower), tensor(solver.optimized_upper)
    model.q.copy_(data["initial"][None])
    reference = model.q[:, opt].clone()
    indices = torch.zeros(1, dtype=torch.int64, device=model.device)
    lam = tensor([config["cost_weights"]["temporal_smoothing"]["first_frame"]])
    rows = LazyRows(collision)
    qp_options = dict(threads=128)
    fallback = GeometricSubsetFallback(
        rows,
        initial_rows=64,
        qp_options=qp_options,
    )
    acceptance = SequentialAcceptance(
        model,
        collision,
        opt,
        low,
        high,
        indices=indices,
        lam=lam,
        reference=reference,
        iterations=config["gpu_feasibility_iterations"],
        tolerance=config["gpu_feasibility_tolerance_m"],
        qp_options=qp_options,
        geometry=geometry,
    )
    model.forward()
    collision.query()
    collision.check()
    initial_minimum = float(minimum_for_acceptance(collision)[0])
    captured = CapturedIteration(
        model,
        collision,
        opt,
        low,
        high,
        reference,
        indices,
        lam,
        rows=48,
        iterations=32,
        lazy_rows=rows,
        advance=True,
        geometry=geometry,
    )
    # Keep these buffers resident and update the smoothing anchor only after a
    # frame is accepted. The captured step can read them without per-step copies.
    reference, indices, lam = captured.reference, captured.indices, captured.lam
    output_device = torch.empty((frames, n), device=model.device, dtype=torch.float64)
    from ..config import frame_motion_weights

    motion_weights = frame_motion_weights(
        config["cost_weights"]["temporal_smoothing"], getattr(solver, "timestamps", None), frames
    )
    prediction = FramePrediction(
        model, opt, low, high, tensor(motion_weights), reference, output_device, geometry=geometry,
        steps=steps, locked=data["locked"],
    )
    torch.cuda.synchronize()
    preparation_s = time.perf_counter() - started
    solve_started = time.perf_counter()
    costs, distances = np.empty(frames), np.empty(frames)
    frame_terms = np.empty((frames, 3))
    iterations = np.empty(frames, dtype=np.int64)
    gpu_recovery_events = []
    projection_frames = 0
    projection_frame_indices = []
    qp_fallbacks = 0
    qp_fallback_frames = set()
    from .recovery import FrameRecovery

    mesh_recovery = FrameRecovery(
        model, collision, rows, geometry, exported, opt, low, high, data,
        indices=indices, lam=lam, reference=reference,
        threshold=-config["penetration_tolerance_m"] - config["gpu_feasibility_tolerance_m"],
    )
    fallback_s = acceptance_s = status_sync_s = 0.0
    # The warm start changes only the first iterate, not its regularization anchor.
    seed = reference.clone() if initial_seed is None else tensor(initial_seed)[None]
    last_report = solve_started
    for frame in range(frames):
        indices.fill_(frame)
        lam.fill_(float(motion_weights[frame]))
        model.q.copy_(data["locked"][frame][None])
        model.q[:, opt] = seed
        last_cost = float("inf")
        limit = config["first_frame_iterations" if frame == 0 else "later_frame_iterations"]
        if frame == 0 and first_frame_options and first_frame_options["enabled"]:
            from .first_frame import solve_first_frame

            distance, cost, completed_iterations, first_frame_summary = solve_first_frame(
                model, collision, geometry, opt, low, high, reference, lam, first_frame_options,
                tolerance=config["gpu_feasibility_tolerance_m"],
            )
        else:
            try:
                for iteration in range(limit):
                    P, c, constant, delta, stats = captured(reference, indices, lam)
                    current = captured.current
                    status_started = time.perf_counter()
                    failed, overflow, cost = stats["host_status"][0].cpu().tolist()
                    status_sync_s += time.perf_counter() - status_started
                    if failed:
                        qp_fallback_frames.add(frame)
                        fallback_started = time.perf_counter()
                        retry = qp_failed(delta, stats)
                        delta, stats = fallback(
                            P,
                            c,
                            low - current,
                            high - current,
                            retry,
                            delta,
                            stats,
                        )
                        qp_fallbacks += 1
                        failed, overflow, cost = iteration_status(
                            P, c, constant, delta, stats, collision,
                        )[0].cpu().tolist()
                        if not failed:
                            model.q[:, opt] = current + delta
                        fallback_s += time.perf_counter() - fallback_started
                    if failed:
                        raise GpuSolveError("original linearized QP failed KKT checks")
                    if overflow:
                        raise RuntimeError(f"GPU collision overflow/error: {overflow}")
                    if np.isclose(cost, last_cost, atol=1e-10):
                        break
                    last_cost = cost
                acceptance_started = time.perf_counter()
                distance, cost, restored = acceptance(P, indices, lam, reference)
                acceptance_s += time.perf_counter() - acceptance_started
                projection_frames += int(restored)
                if restored:
                    projection_frame_indices.append(frame)
                completed_iterations = iteration + 1
            except GpuSolveError as error:
                recovery_started = time.perf_counter()
                # GPU recovery in place, then the ordinary feasibility acceptance.
                previous = None if frame == 0 else output_device[frame - 1]
                try:
                    completed_iterations = mesh_recovery(frame, previous)
                    distance, cost, _ = acceptance(P, indices, lam, reference)
                except GpuSolveError as failure:
                    raise GpuSolveError(f"lean_ik frame {frame}: {failure}", frame=frame) from error
                event = dict(
                    frame=frame, reason=str(error), elastic_steps=completed_iterations,
                    wall_s=time.perf_counter() - recovery_started,
                )
                gpu_recovery_events.append(event)
                print(f"lean_ik GPU recovery: {event}", flush=True)
        if not np.isfinite(cost):
            raise ValueError("lean_ik final geometry query failed")
        if geometry_terms:
            frame_terms[frame] = geometry.cost_terms(
                model.points, geometry.at(indices),
            )[0].cpu().numpy()
        costs[frame], distances[frame], iterations[frame] = cost, distance, completed_iterations
        if 0 < frame < frames - 1:
            # Extrapolate only the initialization, never the smoothing anchor. The same captured
            # graph folds the optimized free bodies, as the branch below does.
            seed = prediction(frame)
        else:
            candidate = model.q[:, opt]
            output_device[frame].copy_(candidate[0])
            seed = candidate
            reference.copy_(candidate)
            if steps:
                # The accepted pose becomes this frame's result and the base of the next frame,
                # whose steps are then again measured from the smoothing anchor.
                columns = steps.columns.flatten()
                seed[:, columns] -= output_device[frame, columns]
                steps.fold(data["locked"][frame : frame + 1], output_device[frame : frame + 1])
                reference[:, columns] = 0
                if frame + 1 < frames:
                    data["locked"][frame + 1, steps.base] = data["locked"][frame, steps.base]
        if time.perf_counter() - last_report > 15:
            print(
                f"lean_ik {frame + 1}/{frames} frames, "
                f"{time.perf_counter() - solve_started:.1f}s",
                flush=True,
            )
            last_report = time.perf_counter()
    torch.cuda.synchronize()
    output = output_device.cpu().numpy()
    if steps:
        base = steps.base.flatten().cpu().numpy()
        source["locked"][:, base] = data["locked"][:, steps.base.flatten()].cpu().numpy()
    summary = dict(
        worker_count=1,
        device=str(model.device),
        frames=frames,
        preparation_s=preparation_s,
        solve_s=time.perf_counter() - solve_started,
        initial_minimum_signed_distance_m=initial_minimum,
        qp_fallbacks=qp_fallbacks,
        qp_fallback_frame_indices=sorted(qp_fallback_frames),
        gpu_recovery_events=gpu_recovery_events,
        projection_frames=projection_frames,
        projection_frame_indices=projection_frame_indices,
        fallback_s=fallback_s,
        acceptance_s=acceptance_s,
        status_sync_s=status_sync_s,
        distance_kind="fp64_convex_support_lower_bound",
        maximum_joint_bound_violation=float(
            max(
                0.0,
                np.max(solver.optimized_lower - output),
                np.max(output - solver.optimized_upper),
            )
        ),
    )
    if first_frame_summary is not None:
        summary["first_frame_trust_region"] = first_frame_summary
    if initialization is not None:
        summary["first_frame_initialization"] = initialization
    summary["mesh_geometry"] = dict(
        geometry="original_object_part_triangles",
        field="minimum_part_signed_distance",
        query_precision="fp32_local_mesh",
        objective_precision="fp64",
        normalization="shared_node_budget_with_normalized_per_finger_term_ratios",
    )
    if geometry_terms:
        summary["geometry_cost_terms"] = {
            name: dict(mean=float(values.mean()), maximum=float(values.max()))
            for name, values in zip(geometry.term_names, frame_terms.T, strict=True)
        }
    return output, costs, iterations, distances, summary
