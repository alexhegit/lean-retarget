"""Licensed MANO helpers for contact segmentation and robot visualization."""

from __future__ import annotations

import inspect
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np


def patch_chumpy_compatibility() -> None:
    """Provide legacy inspect and NumPy aliases required by chumpy 0.70."""
    if not hasattr(inspect, "getargspec"):
        setattr(inspect, "getargspec", inspect.getfullargspec)
    aliases = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for alias, implementation in aliases.items():
        if alias not in np.__dict__:
            setattr(np, alias, implementation)


def stage_mano_models(root: Path, model_paths: Mapping[str, Path]) -> None:
    """Stage licensed MANO pickles under ``root/models`` without mutation."""
    models_dir = root / "models"
    models_dir.mkdir()
    for side, source in model_paths.items():
        destination = models_dir / f"MANO_{side}.pkl"
        try:
            os.symlink(source, destination)
        except OSError:
            shutil.copy2(source, destination)
