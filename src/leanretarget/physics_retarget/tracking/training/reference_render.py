"""Local mesh-ID adaptation for TRACKING reference snapshot rendering."""

from contextlib import contextmanager

import mujoco
from unisim.visualization import render_many
from unisim.visualization.render_many import init_worker as _unisim_init_worker


def _init_reference_worker(model_path, shape, cam_fov=None, ghost_mesh_map=None):
    """Resolve draw IDs inside each worker, including multiprocessing spawn."""
    _unisim_init_worker(model_path, shape, cam_fov, ghost_mesh_map)
    ctx = render_many._worker_ctx
    if not ctx["ghost_mesh_ids"]:
        return

    model, data = ctx["models"][0], ctx["data_list"][0]
    mujoco.mj_kinematics(model, data)
    option = mujoco.MjvOption()
    option.geomgroup[:] = 1
    ctx["renderer"].update_scene(data, scene_option=option)
    scene = ctx["renderer"].scene
    draw_ids = {
        int(model.geom_dataid[geom.objid]): int(geom.dataid)
        for geom in scene.geoms[:scene.ngeom]
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH
        and geom.objtype == mujoco.mjtObj.mjOBJ_GEOM
    }
    # UniSim 1.4.3 writes this mapping straight into MjvGeom.dataid. MuJoCo
    # 3.11 uses distinct draw IDs (mesh and convex hull), not model mesh IDs.
    # Use native scene bindings for our existing visual meshes. Material IDs
    # have already been resolved by UniSim using the original model mesh IDs.
    ctx["ghost_mesh_ids"] = {
        asset: draw_ids[mesh_id] for asset, mesh_id in ctx["ghost_mesh_ids"].items()
    }


@contextmanager
def reference_mesh_rendering():
    """Scope the worker adapter to synchronous reference-video rendering."""
    previous = render_many.init_worker
    render_many.init_worker = _init_reference_worker
    try:
        yield
    finally:
        render_many.init_worker = previous
