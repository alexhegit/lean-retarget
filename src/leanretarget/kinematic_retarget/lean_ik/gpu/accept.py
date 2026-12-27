"""Acceptance distance and the GPU solve failure type."""

import warp as wp


def minimum_for_acceptance(collision):
    distances = wp.to_torch(collision.distance)
    if getattr(collision, "certify", False):
        # Every pair, including refined ones, uses a fresh FP64 support bound.
        # EPA's convergence flag is not a substitute for this certificate.
        distances = wp.to_torch(collision.certificates)
    return distances.amin(-1)


class GpuSolveError(RuntimeError):
    """A finite GPU proposal could not satisfy the QP or nonlinear constraints."""

    def __init__(self, message, *, frame=0):
        super().__init__(message)
        self.frame = frame
