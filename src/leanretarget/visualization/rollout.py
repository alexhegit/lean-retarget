"""The scene of recorded MuJoCo states, for example of a policy, over their reference."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import mujoco
import numpy as np
from unisim.visualization.mujoco_geom import geom_mesh

from leanretarget.visualization.action import GHOST
from leanretarget.visualization.mjcf import geom_color, geom_poses
from leanretarget.visualization.scene import RigidMesh, Scene

ROLLOUT, REFERENCE = "Rollout", "Reference (cyan)"


def rollout_scene(
    scene_xml: Path,
    timestamps: np.ndarray,
    qpos: np.ndarray,
    reference_qpos: np.ndarray,
    *,
    title: str,
    description: str,
) -> Scene:
    """Show the visual geoms of ``scene_xml``; both ``qpos`` have the shape (T, nq)."""
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    geoms = {
        geom: mesh for geom in range(model.ngeom)
        if model.geom_group[geom] <= 2 and model.geom_rgba[geom][3] > 0
        and (mesh := geom_mesh(model, geom)) is not None
    }
    moving = [geom for geom in geoms if model.body_weldid[model.geom_bodyid[geom]] != 0]

    def meshes(layer: str, states: np.ndarray, shown: list[int], style: Mapping[str, object]):
        for geom, poses in zip(shown, geom_poses(model, states, shown), strict=True):
            vertices, faces = geoms[geom]
            alpha = float(model.geom_rgba[geom][3])
            yield RigidMesh(**{
                "name": f"/{layer.split()[0].lower()}/{model.geom(geom).name or f'geom_{geom}'}",
                "layers": (layer,), "vertices": vertices, "faces": faces, "poses": poses,
                "color": geom_color(model, geom), "opacity": alpha if alpha < 1 else None, **style,
            })

    return Scene(
        title=title,
        description=description,
        timestamps=timestamps,
        tracks=(
            *meshes(ROLLOUT, qpos, list(geoms), {}),
            *meshes(REFERENCE, reference_qpos, moving, GHOST),
        ),
    )
