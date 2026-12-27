"""Nominal rigid-part properties in SI units and the part's local axes."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PartPhysics:
    density_kg_m3: float | None = None
    mass_kg: float | None = None
    com_m: tuple[float, float, float] | None = None
    inertia_kg_m2: tuple[tuple[float, float, float], ...] | None = None

    def __post_init__(self):
        for name in ("density_kg_m3", "mass_kg"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
            if value is not None:
                object.__setattr__(self, name, float(value))
        if self.com_m is not None:
            com = np.asarray(self.com_m, dtype=float)
            if com.shape != (3,) or not np.isfinite(com).all():
                raise ValueError("com_m must contain three finite local coordinates")
            object.__setattr__(self, "com_m", tuple(com.tolist()))
        if self.inertia_kg_m2 is not None:
            tensor = np.asarray(self.inertia_kg_m2, dtype=float)
            if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
                raise ValueError("inertia_kg_m2 must be a finite 3x3 tensor about the COM")
            if not np.allclose(tensor, tensor.T, rtol=1e-9, atol=1e-15):
                raise ValueError("inertia_kg_m2 must be symmetric")
            moments = np.linalg.eigvalsh(tensor)
            if moments[0] <= 0 or moments[2] > moments[:2].sum() * (1 + 1e-9):
                raise ValueError("inertia_kg_m2 must have positive, physical principal moments")
            object.__setattr__(self, "inertia_kg_m2", tuple(map(tuple, tensor.tolist())))

    def require_complete(self):
        if any(getattr(self, name) is None for name in ("mass_kg", "com_m", "inertia_kg_m2")):
            raise ValueError(
                "missing nominal object physics; rerun postprocess and downstream stages"
            )
        return self

    def to_mapping(self):
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class JointPhysics:
    """Passive joint properties in canonical SI coordinates; None means absent."""

    limits: tuple[float, float] | None = None
    damping: float | None = None
    friction: float | None = None
    effort: float | None = None
    velocity: float | None = None

    def __post_init__(self):
        if self.limits is not None:
            if (
                len(self.limits) != 2
                or not np.isfinite(self.limits).all()
                or self.limits[0] >= self.limits[1]
            ):
                raise ValueError("joint limits must be finite and increasing")
            object.__setattr__(self, "limits", tuple(map(float, self.limits)))
        for name in ("damping", "friction", "effort", "velocity"):
            value = getattr(self, name)
            if value is not None:
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"joint {name} must be finite and nonnegative")
                object.__setattr__(self, name, float(value))

    def to_mapping(self):
        # An explicit null limit is meaningful in the resolved overlay.
        return asdict(self)


def physics_to_mapping(objects):
    return {
        obj: {part: value.to_mapping() for part, value in parts.items()}
        for obj, parts in objects.items()
    }


def physics_from_mapping(objects):
    return {
        obj: {part: PartPhysics(**value) for part, value in parts.items()}
        for obj, parts in objects.items()
    }
