"""Small geometry helpers for a fixed, horizontal tabletop in benchmark world."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from leanretarget.contracts.demo import CanonicalSupportGeometry


def validate_table_height(height: float | None) -> None:
    """Accept a finite surface height, or None to inherit/compute it."""
    if height is not None and (
        isinstance(height, bool) or not isinstance(height, (int, float)) or not np.isfinite(height)
    ):
        raise ValueError("table_height_m must be finite or null")


def table_from_mapping(value: object) -> CanonicalSupportGeometry:
    """Read the resolved box saved by the preceding stage."""
    if not isinstance(value, Mapping) or not {
        "geometry_id",
        "shape",
        "size_m",
        "pose",
        "fixed_to_world",
        "collision_role",
    }.issubset(value):
        raise ValueError(
            "input lacks a tabletop; configure postprocess task.table_mode=custom "
            "or inherit a source tabletop, then regenerate downstream outputs"
        )
    table = CanonicalSupportGeometry(
        geometry_id=str(value["geometry_id"]),
        shape=str(value["shape"]),
        size_m=tuple(value["size_m"]),
        pose=tuple(value["pose"]),
        fixed_to_world=value["fixed_to_world"],
        collision_role=str(value["collision_role"]),
    )
    return resolve_table(table)


def resolve_table(
    table: CanonicalSupportGeometry | None,
    table_height_m: float | None = None,
) -> CanonicalSupportGeometry:
    """Inherit a horizontal box, optionally moving only its world-Z position."""
    validate_table_height(table_height_m)
    if table is None:
        raise ValueError(
            "input lacks a tabletop; configure postprocess task.table_mode=custom "
            "or inherit a source tabletop, then regenerate downstream outputs"
        )
    if not isinstance(table, CanonicalSupportGeometry) or table.shape != "box":
        raise ValueError("tabletop must be a finite box")
    # A yaw rotation is allowed; the local +Z axis must remain world +Z.
    if not np.allclose(table.pose[4:6], 0.0, atol=1e-8):
        raise ValueError("tabletop must be horizontal")
    if table_height_m is None:
        return table
    pose = (*table.pose[:2], float(table_height_m) - table.size_m[2] / 2, *table.pose[3:])
    return replace(table, pose=pose)


def table_height(table: CanonicalSupportGeometry) -> float:
    """Return the world-Z height of a resolved box's upper face."""
    return table.pose[2] + table.size_m[2] / 2
