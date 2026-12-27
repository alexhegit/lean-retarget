"""The scene of an action from the action retargeting, over the kinematic reference it follows."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from unisim.visualization.mujoco_geom import geom_mesh

from leanretarget.contracts.reference import joint_columns
from leanretarget.visualization.demo import COLLISION, OBJECTS, SUPPORT_COLOR, SUPPORTS
from leanretarget.visualization.mjcf import geom_color, geom_poses
from leanretarget.visualization.reference import HUMAN_HANDS, human_hands
from leanretarget.visualization.scene import RigidMesh, Scene

REFERENCE = "Kinematic reference (cyan)"
GHOST = {"color": (80, 205, 235), "opacity": 0.35}
TRAJECTORIES = {"optimized": "qpos", "nominal": "nominal_qpos"}


def load_scene(path: Path, trajectory: str) -> Scene:
    """Play the saved states of the ``optimized`` or the ``nominal`` commands."""
    from leanretarget.artifacts.action_retarget import load_action_retarget_artifact

    if trajectory not in TRAJECTORIES:
        raise ValueError(f"visualization.trajectory must be one of {', '.join(TRAJECTORIES)}")
    artifact = load_action_retarget_artifact(path)
    reference, saved = artifact.source.reference, artifact.product.arrays
    model = mujoco.MjModel.from_xml_path(str(artifact.path / "scene/action_scene.xml"))
    times, qpos = saved["state_timestamps"], saved[TRAJECTORIES[trajectory]]
    object_frames = np.abs(saved["object_timestamps"][:, None] - times).argmin(axis=0)
    if not np.allclose(saved["object_timestamps"][object_frames], times, rtol=0, atol=1e-8):
        raise ValueError("the saved robot and object states have different timestamps")

    # Joints of the reference are stored by name, a wrist pose in seven columns.
    reference_qpos = np.empty_like(qpos)
    columns, _ = joint_columns(saved["reference_robot_joint_units"])
    for name, column in zip(saved["reference_robot_joint_names"], columns, strict=True):
        start = model.joint(name).qposadr[0]
        reference_qpos[:, start : start + column.stop - column.start] = (
            saved["reference_robot_q"][:, column]
        )
    layers = {geom: layer for geom in range(model.ngeom) if (layer := _layer(model, geom))}
    mocap = saved["object_part_pose"][object_frames]
    meshes = []
    for (geom, layer), poses in zip(
        layers.items(), geom_poses(model, qpos, list(layers), mocap), strict=True
    ):
        vertices, faces = geom_mesh(model, geom)
        meshes.append(RigidMesh(
            name=f"/scene/{geom}", layers=(layer,), vertices=vertices, faces=faces, poses=poses,
            color=SUPPORT_COLOR if layer == SUPPORTS else geom_color(model, geom),
            opacity=0.65 if layer == COLLISION else None,
        ))
    robot = [i for i, layer in enumerate(layers.values()) if layer.endswith("robot hand")]
    ghosts = [
        replace(meshes[i], name=f"/reference{meshes[i].name}", layers=(REFERENCE,), poses=poses,
                **GHOST)
        for i, poses in zip(
            robot, geom_poses(model, reference_qpos, [list(layers)[i] for i in robot]), strict=True
        )
    ]
    demo = artifact.source.source.postprocessed.demo
    return Scene(
        title="Action retargeting",
        description=(
            f"`{artifact.path.name}`\n\nRobot: `{reference.robot_id}` · states of the "
            f"**{trajectory}** commands. The objects are moved along the demonstration and do not "
            "touch the robot."
        ),
        timestamps=times,
        tracks=(*meshes, *ghosts, *human_hands(demo, saved["reference_source_timestamps"])),
        hidden=frozenset({COLLISION, HUMAN_HANDS}),
    )


def _layer(model, geom: int) -> str | None:
    """The layer of a geom of the action scene; ``None`` if it is not shown."""
    body = int(model.geom_bodyid[geom])
    name = model.body(body).name
    if model.geom_rgba[geom, 3] == 0 or model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
        return None
    if model.body_mocapid[body] >= 0:
        return COLLISION if model.geom_group[geom] == 3 else OBJECTS
    if name == "table":  # Also holds the other supports of the task.
        return SUPPORTS
    side = name.split("_")[0]
    if side in ("left", "right") and model.geom_group[geom] != 3:
        return f"{side.capitalize()} robot hand"
    return None
