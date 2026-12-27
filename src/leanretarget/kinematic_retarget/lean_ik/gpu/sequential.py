# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: N803
"""Single-trajectory acceptance, feasibility repair and initial-pose prediction."""

import torch
import warp as wp

from .accept import GpuSolveError, minimum_for_acceptance
from .lazy import LazyRows, LazyScreenedQp


class SequentialAcceptance:
    """Use one status transfer for normal frames; restore feasibility of a violating frame."""

    def __init__(
        self,
        model,
        collision,
        opt,
        low,
        high,
        *,
        indices,
        lam,
        reference,
        iterations=20,
        tolerance=1e-7,
        qp_options=None,
        geometry,
    ):
        if model.batch != 1:
            raise ValueError("Sequential acceptance requires one trajectory")
        self.model = model
        self.geometry = geometry
        self.collision = collision
        self.opt = opt
        self.low = low
        self.high = high
        self.iterations = iterations
        self.tolerance = tolerance
        self.projection_limits = torch.tensor(
            [1e-8, 1e-7, 1e-9], device=model.device, dtype=torch.float64
        )
        self.geometry_graphs = {}
        if not collision.certify:
            raise ValueError("Acceptance requires certified collision distances")
        self.qp = LazyScreenedQp(LazyRows(collision), iterations=32, qp_options=qp_options)
        self.indices = indices.clone()
        self.lam = lam.clone()
        self.reference = reference.clone()
        self.summary_graph = None

    def query(self, validation=False):
        model, collision = self.model, self.collision

        def evaluate():
            model.forward(tracking_jacobians=False)
            if validation:
                collision.validate_distances(tolerance=self.tolerance)
            else:
                collision.query()

        if validation not in self.geometry_graphs:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with (
                torch.cuda.stream(stream),
                wp.ScopedStream(wp.stream_from_torch(stream), sync_enter=False),
            ):
                evaluate()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with wp.ScopedStream(
                    wp.stream_from_torch(torch.cuda.current_stream()), sync_enter=False
                ):
                    evaluate()
            self.geometry_graphs[validation] = graph
        self.geometry_graphs[validation].replay()

    def summarize(self):
        m, at = self.model, self.indices
        minimum = minimum_for_acceptance(self.collision)
        actual = self.geometry.frame_cost(m, at) + self.lam * self.geometry.motion_cost(
            m.q[:, self.opt] - self.reference
        )
        return torch.stack([
            minimum, actual, wp.to_torch(self.collision.overflow).to(actual.dtype),
        ], dim=-1)

    def __call__(self, P, indices, lam, reference):
        self.query(validation=True)
        self.indices.copy_(indices)
        self.lam.copy_(lam)
        self.reference.copy_(reference)
        if self.summary_graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with (
                torch.cuda.stream(stream),
                wp.ScopedStream(wp.stream_from_torch(stream), sync_enter=False),
            ):
                self.status = self.summarize()
            torch.cuda.current_stream().wait_stream(stream)
            self.summary_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.summary_graph):
                with wp.ScopedStream(
                    wp.stream_from_torch(torch.cuda.current_stream()), sync_enter=False,
                ):
                    self.status = self.summarize()
        self.summary_graph.replay()
        minimum, cost, overflow = self.status[0].cpu().tolist()
        if overflow:
            raise RuntimeError(f"GPU collision overflow/error: {overflow}")
        if minimum >= -self.collision.penetration_tolerance - self.tolerance:
            return minimum, cost, False
        # Geometry is still at the exact checked pose, with the same witnesses.
        minimum, actual, restored = self.restore(P, indices, lam, reference)
        values = torch.stack([minimum, actual, restored.to(actual.dtype)], dim=-1)[0].cpu()
        return float(values[0]), float(values[1]), bool(values[2])

    def restore(self, P, indices, lam, reference):
        """Project the frame back onto the feasible set with the original objective metric."""
        model, collision = self.model, self.collision
        collision.check()
        minimum = minimum_for_acceptance(collision)
        restoring = minimum < -collision.penetration_tolerance - self.tolerance
        restored = restoring.clone()
        if bool(restoring.any()):
            # A correction QP needs fresh witnesses for all original nearby pairs,
            # including pairs whose final feasibility was already certified.
            self.query()
            collision.check()
        for _ in range(self.iterations):
            if not bool(restoring.any()):
                break
            current = model.q[:, self.opt]
            repair, stats = self.qp(
                P, torch.zeros_like(current), self.low - current, self.high - current
            )
            residuals = torch.stack([stats[k] for k in ["violation", "dual", "gap"]], dim=1)
            failed = restoring & (
                (~torch.isfinite(repair).all(-1))
                | (~torch.isfinite(residuals).all(-1))
                | (residuals > self.projection_limits).any(-1)
            )
            if bool(failed.any()):
                raise GpuSolveError("Completed-slot feasibility QP failed")
            model.q[:, self.opt] = torch.where(restoring[:, None], current + repair, current)
            self.query(validation=True)
            collision.check()
            minimum = minimum_for_acceptance(collision)
            restoring = minimum < -collision.penetration_tolerance - self.tolerance
            if bool(restoring.any()):
                # Validation leaves witnesses stale for certified safe pairs.
                # Only a further correction needs their original QP rows.
                self.query()
                collision.check()
        if bool(restoring.any()):
            raise GpuSolveError("Completed-slot nonlinear feasibility correction exhausted")
        q = model.q[:, self.opt]
        actual = self.geometry.frame_cost(model, indices)
        actual += lam * self.geometry.motion_cost(q - reference)
        return minimum, actual, restored


class FramePrediction:
    """Save the accepted pose and run the existing extrapolated-initialization test.

    ``smoothing`` holds the motion weight of every frame. With optimized free bodies (``steps``
    and the ``locked`` positions of every frame), the same captured graph also makes the accepted
    pose the base of this frame and the next.
    """

    def __init__(
        self, model, opt, low, high, smoothing, reference, output, geometry=None,
        steps=None, locked=None,
    ):
        self.model, self.opt = model, opt
        self.low, self.high, self.smoothing = low, high, smoothing
        self.reference, self.output = reference, output
        self.geometry = geometry
        self.steps, self.locked = steps, locked
        if steps:
            # A captured graph cannot copy a host scalar to the device.
            self.zero_steps = torch.zeros(
                steps.columns.numel(), device=model.device, dtype=output.dtype
            )
        self.frame = torch.zeros(1, device=model.device, dtype=torch.int64)
        self.graph = None

    def predict(self):
        m, at = self.model, self.frame + 1
        candidate = m.q[:, self.opt]
        self.output[self.frame] = candidate
        predicted = (candidate + candidate - self.reference).clamp(self.low, self.high)
        original_cost = self.geometry.frame_cost(m, at).sum()
        m.q[:, self.opt] = predicted
        m.forward(tracking_jacobians=False, geometry=False)
        predicted_cost = self.geometry.frame_cost(m, at).sum()
        motion = self.geometry.motion_cost(predicted - candidate)
        predicted_cost += (self.smoothing[at] * motion).sum()
        seed = torch.where(
            torch.isfinite(predicted_cost) & (predicted_cost <= original_cost),
            predicted, candidate,
        )
        self.reference.copy_(candidate)
        if self.steps:
            self.fold(seed)
        return seed

    def fold(self, seed):
        """Measure the seed from the accepted pose, which becomes the base of this frame and the
        next; the accepted steps and the smoothing anchor are then zero."""
        steps, at = self.steps, self.frame
        columns = steps.columns.flatten()
        accepted = self.output[at]
        seed[:, columns] -= accepted[:, columns]
        orientation, position = steps.poses(self.locked[at], accepted)
        orientation = orientation / orientation.norm(dim=-1, keepdim=True)
        pose = torch.cat([orientation, position], dim=-1)
        self.locked[at[:, None, None], steps.base] = pose
        self.locked[at[:, None, None] + 1, steps.base] = pose
        self.output[at[:, None], columns] = self.zero_steps
        self.reference[:, columns] = self.zero_steps

    def __call__(self, frame):
        self.frame.fill_(frame)
        if self.graph is None:
            # Warmup changes FK outputs. Restore them before capture and replay so
            # the original-cost comparison always sees the accepted current pose.
            q = self.model.q.clone()
            points = self.model.points.clone()
            reference = self.reference.clone()
            # The fold is not idempotent either: it zeroes the steps it reads.
            folded = [(value, value.clone()) for value in (self.output, self.locked)
                      if self.steps]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with (
                torch.cuda.stream(stream),
                wp.ScopedStream(wp.stream_from_torch(stream), sync_enter=False),
            ):
                self.seed = self.predict()
                self.model.q.copy_(q)
                self.model.points.copy_(points)
                self.reference.copy_(reference)
                for value, saved in folded:
                    value.copy_(saved)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                with wp.ScopedStream(
                    wp.stream_from_torch(torch.cuda.current_stream()), sync_enter=False,
                ):
                    self.seed = self.predict()
        self.graph.replay()
        return self.seed
