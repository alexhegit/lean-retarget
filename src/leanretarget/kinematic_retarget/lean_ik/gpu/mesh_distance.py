# Matrix symbols follow the QP notation.
# ruff: noqa: N806
"""Local mesh queries and Gauss–Newton terms, independent of convex collision checks."""

import numpy as np
import torch
import trimesh
import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def closest_triangle64(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    """Closest point on the BVH-selected triangle, recomputed in FP64."""
    ab, ac, ap = b-a, c-a, p-a
    d1, d2 = wp.dot(ab, ap), wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a
    bp = p-b
    d3, d4 = wp.dot(ab, bp), wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b
    vc = d1*d4-d3*d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a+(d1/(d1-d3))*ab
    cp = p-c
    d5, d6 = wp.dot(ab, cp), wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c
    vb = d5*d2-d1*d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a+(d2/(d2-d6))*ac
    va = d3*d6-d5*d4
    if va <= 0.0 and d4-d3 >= 0.0 and d5-d6 >= 0.0:
        return b+((d4-d3)/((d4-d3)+(d5-d6)))*(c-b)
    denom = wp.float64(1.0)/(va+vb+vc)
    return a+(vb*denom)*ab+(vc*denom)*ac


@wp.kernel
def query_surfaces(
    mesh_ids: wp.array(dtype=wp.uint64),
    centers: wp.array(dtype=wp.vec3),
    radii: wp.array(dtype=wp.float32),
    points: wp.array2d(dtype=wp.vec3d),
    rotations: wp.array2d(dtype=wp.mat33d),
    translations: wp.array2d(dtype=wp.vec3d),
    precise: int,
    distances: wp.array2d(dtype=wp.float64),
    normals: wp.array2d(dtype=wp.vec3d),
):
    batch, point = wp.tid()
    best = wp.float64(1.0e30)
    normal = wp.vec3d()
    valid = bool(True)
    for part in range(mesh_ids.shape[0]):
        rotation = rotations[batch, part]
        local64 = wp.transpose(rotation) @ (points[batch, point] - translations[batch, part])
        local = wp.vec3(local64)
        bound = wp.length(local - centers[part]) + radii[part] + 1.0
        query = wp.mesh_query_point_sign_winding_number(mesh_ids[part], local, bound)
        if not query.result:
            valid = False
        else:
            closest = wp.mesh_eval_position(mesh_ids[part], query.face, query.u, query.v)
            offset = local - closest
            length = wp.length(offset)
            sign = float(1.0)
            if query.sign < 0.0:
                sign = -1.0
            distance = wp.float64(sign * length)
            direction64 = wp.vec3d(wp.mesh_eval_face_normal(mesh_ids[part], query.face))
            if precise:
                a = wp.vec3d(wp.mesh_eval_position(mesh_ids[part], query.face, 1.0, 0.0))
                b = wp.vec3d(wp.mesh_eval_position(mesh_ids[part], query.face, 0.0, 1.0))
                c = wp.vec3d(wp.mesh_eval_position(mesh_ids[part], query.face, 0.0, 0.0))
                offset64 = local64-closest_triangle64(local64, a, b, c)
                length64 = wp.length(offset64)
                distance = wp.float64(sign)*length64
                if length64 > wp.float64(1e-12):
                    direction64 = wp.float64(sign)*offset64/length64
            if distance < best:
                best = distance
                direction = wp.mesh_eval_face_normal(mesh_ids[part], query.face)
                # Below FP32 surface-query noise, the offset can be tangential.
                if length > 1.0e-7:
                    direction = sign * offset / length
                normal = rotation @ wp.vec3d(direction)
                if precise:
                    normal = rotation @ direction64
    if not valid:
        best = wp.float64(wp.nan)
    distances[batch, point] = best
    normals[batch, point] = normal


def distance_targets(signed_distances, threshold, sigma):
    """Freeze source targets and compactly supported weights, without row normalization."""
    reference = signed_distances.clamp_min(0).detach()
    # exp(-b) * (1-exp(-(a-b))) / (1-exp(-a)) avoids subtracting nearby exponentials.
    threshold = torch.as_tensor(threshold, dtype=reference.dtype, device=reference.device)
    sigma = torch.as_tensor(sigma, dtype=reference.dtype, device=reference.device)
    a = (threshold / sigma).square()
    b = (reference / sigma).square()
    weights = torch.exp(-b) * (-torch.expm1(-(a - b).clamp_min(0))) / (-torch.expm1(-a))
    return reference, weights.detach()


def distance_quadratic(residual, jacobian, weights):
    """Expand sum(weights * (residual + jacobian @ dq)^2) in QP convention."""
    weighted = weights[:, :, None] * jacobian
    quadratic = 2 * (jacobian.transpose(-1, -2) @ weighted)
    linear = 2 * (jacobian.transpose(-1, -2) @ (weights * residual)[:, :, None]).squeeze(-1)
    constant = (weights * residual.square()).sum(-1)
    return quadratic, linear, constant


class ObjectMeshSurfaces:
    """One static BVH per object part; poses and query points are in metres."""

    def __init__(self, meshes, device, *, precise=False):
        self.device = device
        self.precise = precise
        self.meshes = []
        centers, radii = [], []
        for label, vertices, faces in meshes:
            # Merge coincident vertices only for topology checks; never fill or convexify.
            topology = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            topology.merge_vertices()
            if (
                not topology.is_watertight or not topology.is_winding_consistent
                or topology.volume <= 0
            ):
                raise ValueError(
                    f"lean_ik requires a closed, outward-oriented object mesh: {label}"
                )
            vertices = np.asarray(vertices, dtype=np.float32)
            center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
            centers.append(center)
            radii.append(np.linalg.norm(vertices - center, axis=-1).max())
            self.meshes.append(wp.Mesh(
                points=wp.array(vertices, dtype=wp.vec3, device=device),
                indices=wp.array(np.asarray(faces).reshape(-1), dtype=wp.int32, device=device),
                support_winding_number=True,
            ))
        if not self.meshes:
            raise ValueError("lean_ik requires at least one object mesh")
        self.ids = wp.array([mesh.id for mesh in self.meshes], dtype=wp.uint64, device=device)
        self.centers = wp.array(centers, dtype=wp.vec3, device=device)
        self.radii = wp.array(radii, dtype=wp.float32, device=device)

    def query(self, points, rotations, translations):
        """Return minimum part signed distances and their world-space gradients.

        In overlapping solids, this is a part-SDF field, not exact union-boundary distance.
        Invalid queries produce NaN so the caller must reject the objective.
        """
        distances = torch.empty(points.shape[:2], dtype=torch.float64, device=self.device)
        normals = torch.empty_like(points)
        wp.launch(
            query_surfaces, points.shape[:2],
            inputs=[
                self.ids, self.centers, self.radii,
                wp.from_torch(points.contiguous(), dtype=wp.vec3d),
                wp.from_torch(rotations.contiguous(), dtype=wp.mat33d),
                wp.from_torch(translations.contiguous(), dtype=wp.vec3d),
                int(self.precise),
                wp.from_torch(distances), wp.from_torch(normals, dtype=wp.vec3d),
            ],
            device=self.device,
        )
        return distances, normals
