"""Array-only helpers for a mesh task (see scene): BVHs and outputs."""

import hashlib
from collections import OrderedDict
from copy import copy

import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation

from .model import GpuModel

_SURFACES = OrderedDict()


def mesh_surfaces(meshes, device, *, precise):
    """Bounded process-local reuse of immutable BVHs; no targets or solver state."""
    from .mesh_distance import ObjectMeshSurfaces

    digest = hashlib.sha256()
    for label, vertices, faces in meshes:
        digest.update(label.encode())
        for array in (vertices, faces):
            array = np.ascontiguousarray(array)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.data)
    key = (str(device), digest.digest())
    if key not in _SURFACES:
        _SURFACES[key] = ObjectMeshSurfaces(meshes, device)
        if len(_SURFACES) > 2:
            _SURFACES.popitem(last=False)
    _SURFACES.move_to_end(key)
    surfaces = copy(_SURFACES[key])
    # Both paths share the same BVH, but retain their original query precision.
    surfaces.precise = precise
    return surfaces


def robot_outputs(task, q, *, batch_size=1152):
    """Existing worker arrays, with wrist offsets and xyz+wxyz convention intact."""
    device = task.config["gpu_device"]
    model = GpuModel(task.exported, min(batch_size, len(q)), device=device, geom_soa=True)
    result = {}
    for state in task.component_states:
        prefix = f"component__{state['name']}__"
        result[prefix + "robot_joints"] = np.empty((len(q), len(state["joint_indices"])))
        result[prefix + "robot_keypoints"] = np.empty((len(q), 21, 3))
        result[prefix + "robot_wrist_pose"] = np.empty((len(q), 7))
        result[prefix + "joint_lower_limits"] = state["lower"]
        result[prefix + "joint_upper_limits"] = state["upper"]
    for start in range(0, len(q), model.batch):
        end = min(start + model.batch, len(q))
        ids = np.minimum(np.arange(start, start + model.batch), len(q) - 1)
        full = task.source["locked"][ids].copy()
        full[:, task.optimized_indices] = q[ids]
        model.q.copy_(torch.as_tensor(full, device=device))
        model.forward(tracking_jacobians=False, geometry=False)
        points = model.points[: end - start].cpu().numpy()
        bodies = [s["wrist_body"] for s in task.component_states]
        rotations = wp.to_torch(model.body_R)[: end - start, bodies].cpu().numpy()
        translations = wp.to_torch(model.body_p)[: end - start, bodies].cpu().numpy()
        for index, state in enumerate(task.component_states):
            prefix = f"component__{state['name']}__"
            rot = rotations[:, index]
            xyz = translations[:, index] + (rot @ state["wrist_xyz"][:, None]).squeeze(-1)
            quat = Rotation.from_matrix(rot @ state["wrist_rotation"]).as_quat()[:, [3, 0, 1, 2]]
            result[prefix + "robot_joints"][start:end] = full[: end - start, state["joint_indices"]]
            result[prefix + "robot_keypoints"][start:end] = points[:, 21 * index : 21 * (index + 1)]
            result[prefix + "robot_wrist_pose"][start:end] = np.column_stack([xyz, quat])
    return result
