"""Contact rewards used by the training algorithms."""

import numpy as np


def contact_rewards(
    state,
    reference,
    phase,
    distance_std_m,
    *,
    include_event: bool = True,
    include_distance: bool = True,
):
    """Score matched contact events and local points with Contact semantics."""
    actual_contact = np.asarray(state["contact"], dtype=bool)
    actual_valid = np.asarray(state["valid"], dtype=bool)
    reference_contact = np.asarray(reference["contact"], dtype=bool)[phase]
    reference_valid = np.asarray(reference["valid"], dtype=bool)[phase]
    if (
        actual_contact.shape != actual_valid.shape
        or actual_contact.shape != reference_contact.shape
    ):
        raise ValueError("contact arrays must share shape (B, H, P, G)")
    matched = actual_contact & actual_valid & reference_contact & reference_valid
    event = matched.any(axis=2).mean(axis=(1, 2)) if include_event else np.zeros(len(phase))
    if include_distance:
        points = np.asarray(state["point_local"], dtype=np.float64)
        target_points = np.asarray(reference["point_local"], dtype=np.float64)[phase]
        if points.shape != (*actual_contact.shape, 3) or target_points.shape != points.shape:
            raise ValueError("contact point arrays must have shape (B, H, P, G, 3)")
        if not np.isfinite(points).all() or not np.isfinite(target_points).all():
            raise ValueError("contact point arrays must be finite")
        if not np.isfinite(distance_std_m) or distance_std_m <= 0.0:
            raise ValueError("contact distance standard deviation must be positive")
        squared = np.sum((points - target_points) ** 2, axis=-1)
        count = matched.sum(axis=2)
        kernel = np.exp(
            -(squared * matched).sum(axis=2)
            / np.maximum(count, 1)
            / distance_std_m**2
        )
        distance = (
            (kernel * (count > 0)).sum(axis=2)
            / np.maximum((count > 0).sum(axis=2), 1)
        ).mean(axis=1)
    else:
        distance = np.zeros(len(phase))
    return event, distance, matched.mean(axis=(1, 2, 3))
