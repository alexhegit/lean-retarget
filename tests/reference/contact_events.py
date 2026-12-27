"""NumPy reference of the grouped contact events that ``ContactEventScorer`` reads."""

import numpy as np


def read_contact_events(values, bindings, shape):
    """Read only contact presence, grouped by environment, hand, part and group."""
    active = np.zeros(shape, dtype=bool)
    for binding in bindings:
        value = values[binding.name].cpu().numpy()
        if value.ndim != 2 or value.shape[0] != shape[0] or value.shape[1] < 1:
            raise ValueError(f"contact sensor {binding.name!r} has an invalid shape")
        active[:, binding.hand, binding.part, binding.group] |= value[:, 0] > 0
    return {"contact": active, "valid": active.copy()}
