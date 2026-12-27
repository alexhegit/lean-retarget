"""Exact triangle queries with a SciPy broad phase; no optional R-tree dependency."""

import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point


class TriangleSurface:
    def __init__(self, vertices, faces):
        self.triangles = np.asarray(vertices)[np.asarray(faces)]
        self.centers = self.triangles.mean(axis=1)
        self.radii = np.linalg.norm(self.triangles - self.centers[:, None], axis=2).max(axis=1)
        self.maximum_radius = self.radii.max()
        self.bounds = np.array([self.triangles.min(axis=(0, 1)), self.triangles.max(axis=(0, 1))])
        # A few large faces must not inflate every small face's search radius.
        labels = np.floor(np.log2(np.maximum(self.radii, 1e-15))).astype(int)
        self.groups = []
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            self.groups.append((indices, cKDTree(self.centers[indices]), self.radii[indices].max()))
        self.vertex_tree = cKDTree(vertices)

    def _candidates(self, points, bound):
        """Expand each radius group in batches, retaining original face indices."""
        point_groups, triangle_groups = [], []
        for indices, tree, radius in self.groups:
            candidates = tree.query_ball_point(points, bound + radius + 2e-12)
            counts = np.fromiter(map(len, candidates), dtype=np.int64, count=len(points))
            if not counts.any():
                continue
            point_ids = np.repeat(np.arange(len(points)), counts)
            triangle_ids = indices[np.concatenate(candidates).astype(np.int64)]
            center_distance = np.linalg.norm(points[point_ids] - self.centers[triangle_ids], axis=1)
            # Preserve both bounds of the original flat-tree query, including ties.
            keep = (center_distance <= bound[point_ids] + self.maximum_radius) & (
                center_distance <= bound[point_ids] + self.radii[triangle_ids] + 1e-12
            )
            point_groups.append(point_ids[keep])
            triangle_groups.append(triangle_ids[keep])
        if not point_groups:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        return np.concatenate(point_groups), np.concatenate(triangle_groups)

    def closest(self, points, maximum_distance=None):
        """Find exact nearest points within a cutoff, or globally without one.

        Beyond the cutoff, distances may be finite or infinity; callers still
        apply their contact threshold.

        A triangle capable of improving the bound has its centroid within the
        bound plus its enclosing radius. A nearest vertex gives a conservative
        upper bound, tightened further by the optional cutoff.
        """
        points = np.asarray(points)
        nearest = np.zeros_like(points)
        distance = np.full(len(points), np.inf)
        for start in range(0, len(points), 1024):
            chunk = points[start : start + 1024]
            bound = self.vertex_tree.query(chunk)[0] + 1e-12
            if maximum_distance is not None:
                bound = np.minimum(bound, maximum_distance)
            point_ids, triangle_ids = self._candidates(chunk, bound)
            if not len(point_ids):
                continue
            projected = closest_point(self.triangles[triangle_ids], chunk[point_ids])
            distances = np.linalg.norm(projected - chunk[point_ids], axis=1)
            # Stable triangle order resolves ties; source sample order is preserved.
            order = np.lexsort((triangle_ids, distances, point_ids))
            sorted_points = point_ids[order]
            first = np.r_[True, sorted_points[1:] != sorted_points[:-1]]
            winners = order[first]
            output_ids = start + point_ids[winners]
            nearest[output_ids] = projected[winners]
            distance[output_ids] = distances[winners]
        return nearest, distance
