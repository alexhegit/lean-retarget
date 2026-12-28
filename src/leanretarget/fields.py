"""Checked values of settings and manifests, JSON files and their hashes."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return value


def string_mapping(value: object, label: str) -> Mapping[str, object]:
    """A mapping whose keys are all strings."""
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{label} must be a string-keyed mapping")
    return value


def text(value: object, label: str) -> str:
    """A non-empty string, stripped; any other type is an error."""
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{label} must be a non-empty string")
    return value.strip()


def non_empty(value: str, label: str) -> str:
    """The stripped string, which must not be empty."""
    result = value.strip()
    if not result:
        raise ValueError(f"{label} must be non-empty")
    return result


def as_text(value: object, label: str) -> str:
    """Any value converted to a non-empty string; None counts as empty."""
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{label} must be non-empty")
    return result


def sha256_digest(value: object, label: str) -> str:
    """A SHA-256 digest in lower-case hex."""
    result = as_text(value, label)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{label} must be lowercase SHA-256")
    return result


def boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be a boolean")
    return value


def integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def finite_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def finite_array(value: object, label: str) -> np.ndarray:
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{label} must be numeric")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite values")
    return array


def as_utc(value: datetime) -> datetime:
    """The time in UTC; a time without a zone is taken as UTC."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: object) -> str:
    """Hash of the canonical JSON with characters outside ASCII kept as they are."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def json_fingerprint(value: Mapping[str, object]) -> str:
    """Hash of the canonical JSON in ASCII; NaN and infinity are errors.

    It differs from ``json_sha256`` for other characters. Saved artifacts contain both.
    """
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, object]:
    """Read one JSON object."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON payload must be an object: {path}")
    return value


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Write deterministic JSON with one trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def is_demo_velocity(value: object) -> bool:
    """The setting ``initial_velocity``: true for ``demo``, false for ``static``."""
    if value not in ("static", "demo"):
        raise ValueError(f"initial_velocity must be static or demo, not {value!r}")
    return value == "demo"


def unit_axis(value: object) -> tuple[float, float, float] | None:
    """A direction in the object frame as a unit vector; None stays None."""
    if value is None:
        return None
    axis = np.asarray(value, dtype=float)
    norm = np.linalg.norm(axis)
    if axis.shape != (3,) or not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("the ignored rotation axis must be a direction [x, y, z]")
    x, y, z = (axis / norm).tolist()
    return x, y, z
