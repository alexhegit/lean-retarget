# Matrix symbols follow the QP notation.
# ruff: noqa: N806
"""One geometry objective for the GPU SQP, the joint solver and actual costs."""

import numpy as np
import torch

from leanretarget.contracts import HAND_KEYPOINT_NAMES

from .config import FINGERS
from .gpu.mesh_distance import distance_quadratic, distance_targets
from .gpu.task import mesh_surfaces
from .kinematics import REVOLUTE


def hand_difference(hand_count):
    """Uniform skeleton-neighbor differences, with independent MANO21 hand blocks."""
    neighbors = [[] for _ in HAND_KEYPOINT_NAMES]
    for finger in FINGERS:
        chain = [0, *[i for i, name in enumerate(HAND_KEYPOINT_NAMES)
                      if name.startswith(f"{finger}_")]]
        for parent, child in zip(chain, chain[1:]):
            neighbors[parent].append(child)
            neighbors[child].append(parent)
    difference = np.eye(21)
    for row, adjacent in enumerate(neighbors):
        difference[row, adjacent] = -1 / len(adjacent)
    return np.kron(np.eye(hand_count), difference)


class MeshGeometry:
    """Frozen source targets with normalized node budgets and per-finger term ratios."""

    term_names = ("hand_hand", "hand_abs_pos", "hand_obj_surface")

    def __init__(self, solver, source, device, *, precise=False, metric=None):
        self.device = device
        if metric is None:
            metric = getattr(solver, "motion_metric", 1.0)
        self.metric = self.tensor(metric)
        self.posture = getattr(solver, "posture", None)
        if self.posture is not None:
            self.posture_weight, self.rest = map(self.tensor, self.posture)
            self.opt = torch.as_tensor(solver.optimized_indices, dtype=torch.long, device=device)
        self.limit_columns = None
        limits = solver.config["joint_limit_penalty"]
        if limits and limits["enabled"]:
            opt = solver.optimized_indices
            low, high = solver.optimized_lower, solver.optimized_upper
            weights = np.array([limits["weights"].get(group, 0.0) for group in solver.joint_groups])
            model = solver.exported
            angular = np.isin(opt, model["qindex"][model["kind"] == REVOLUTE])
            columns = np.flatnonzero((weights > 0) & angular & (high > low)
                                     & (np.isfinite(low) | np.isfinite(high)))
            if len(columns):
                low, high = low[columns], high[columns]
                margin = np.minimum((high - low) * limits["range_fraction"], limits["max_margin_rad"])
                self.limit_columns = torch.as_tensor(columns, dtype=torch.long, device=device)
                self.limit_qpos = torch.as_tensor(opt[columns], dtype=torch.long, device=device)
                self.limit_low, self.limit_high = self.tensor(low + margin), self.tensor(high - margin)
                self.limit_strength = self.tensor(weights[columns] / margin**2)
        self.weight = solver.config["cost_weights"]["geometry"]
        self.options = solver.config["geometry_cost"]
        self.hand_count = len(solver.component_states)
        self.difference = self.tensor(hand_difference(self.hand_count))
        groups = [name.split("_")[0] for name in HAND_KEYPOINT_NAMES] * self.hand_count
        terms = self.options["term_weighting"]
        self.a, self.b, self.c, self.threshold, self.sigma = [
            self.tensor([terms[group][key] for group in groups])
            for key in ("a", "b", "c", "x_thres_m", "sigma_m")
        ]
        self.surface_enabled = self.weight > 0 and any(values["c"] > 0 for values in terms.values())
        nodes = self.options["node_weighting"]
        needs_mesh = self.surface_enabled or (
            self.weight > 0 and nodes["enabled"] and nodes["mode"] == "distance_weighting"
        )
        self.surfaces = None
        if needs_mesh:
            self.surfaces = mesh_surfaces(solver.meshes, device, precise=precise)
        rotations, translations = (
            torch.as_tensor(value, dtype=torch.float64, device=device)
            for value in solver.part_poses
        )
        self.frames = self.prepare(self.tensor(source["human"]), rotations, translations)

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values), dtype=torch.float64, device=self.device)

    def prepare(self, human, rotations, translations):
        """Use actual source/part poses, including interpolated CPU recovery targets."""
        distances = torch.zeros(human.shape[:2], dtype=human.dtype, device=self.device)
        if self.surfaces is not None:
            distances, _ = self.surfaces.query(human, rotations, translations)
            if not bool(torch.isfinite(distances).all()):
                raise ValueError("lean_ik source mesh distance query failed")
        reference, activation = distance_targets(distances, self.threshold, self.sigma)
        options = self.options["node_weighting"]
        nodes = torch.ones_like(reference)
        if options["enabled"]:
            if options["mode"] == "manual":
                nodes = self.tensor([
                    options["manual_weights"][name] for name in HAND_KEYPOINT_NAMES
                ] * self.hand_count).expand_as(reference)
                nodes = nodes / nodes.amax(-1, keepdim=True)
            else:
                floor = options["min_multiplier"]
                nodes = floor + (1 - floor) * torch.exp(-options["decay_per_m"] * reference)
        nodes = self.hand_count * nodes / nodes.sum(-1, keepdim=True)
        # Scale before normalization to avoid overflow for large finite ratios.
        ratios = torch.stack([
            self.a.expand_as(reference), self.b.expand_as(reference), self.c * activation,
        ], dim=-1)
        ratios = ratios / ratios.amax(-1, keepdim=True)
        ratios = ratios / ratios.sum(-1, keepdim=True)
        weights = self.weight * nodes[:, :, None] * ratios
        matrix = torch.diag_embed(weights[:, :, 1]) + (
            self.difference.T @ (weights[:, :, 0, None] * self.difference)
        )
        return dict(
            human=human, reference=reference, weights=weights, matrix=matrix,
            rotations=rotations, translations=translations,
        )

    def at(self, indices):
        return {key: value[indices] for key, value in self.frames.items()}

    def cost_terms(self, points, targets):
        """Return the three weighted geometry contributions, each in m²."""
        error = points - targets["human"]
        relative = self.difference @ error
        weights = targets["weights"]
        hand = (weights[:, :, 0] * relative.square().sum(-1)).sum(-1)
        position = (weights[:, :, 1] * error.square().sum(-1)).sum(-1)
        surface = torch.zeros_like(hand)
        if self.surface_enabled:
            distances, _ = self.surfaces.query(
                points, targets["rotations"], targets["translations"],
            )
            surface = (weights[:, :, 2] * (distances - targets["reference"]).square()).sum(-1)
        return torch.stack([hand, position, surface], dim=-1)

    def cost(self, points, indices):
        return self.cost_terms(points, self.at(indices)).sum(-1)

    def joint_limit_residual(self, model):
        q = model.q[:, self.limit_qpos]
        return q - q.clamp(self.limit_low, self.limit_high)

    def frame_cost(self, model, indices):
        cost = self.cost(model.points, indices)
        if self.posture is not None:
            displacement = model.q[:, self.opt] - self.rest
            cost = cost + (self.posture_weight * displacement.square()).sum(-1)
        if self.limit_columns is not None:
            cost = cost + (self.limit_strength * self.joint_limit_residual(model).square()).sum(-1)
        return cost

    def motion_cost(self, displacement):
        return (self.metric * displacement.square()).sum(-1)

    def linearize(self, points, jacobian, targets):
        """Expand point-space quadratic terms and the surface Gauss–Newton term."""
        batch, count, _, joints = jacobian.shape
        error = points - targets["human"]
        matrix = targets["matrix"]
        flat = jacobian.reshape(batch, count * 3, joints)
        weighted_J = (matrix @ jacobian.reshape(batch, count, 3 * joints)).reshape_as(flat)
        weighted_error = (matrix @ error).reshape(batch, count * 3)
        P = 2 * (flat.transpose(-1, -2) @ weighted_J)
        c = 2 * (flat.transpose(-1, -2) @ weighted_error[:, :, None]).squeeze(-1)
        constant = (error * (matrix @ error)).sum(dim=(1, 2))
        if self.surface_enabled:
            distances, normals = self.surfaces.query(
                points, targets["rotations"], targets["translations"],
            )
            distance_J = (normals[:, :, :, None] * jacobian).sum(-2)
            extra = distance_quadratic(
                distances - targets["reference"], distance_J, targets["weights"][:, :, 2],
            )
            P, c, constant = P + extra[0], c + extra[1], constant + extra[2]
        return P, c, constant

    def quadratic(self, model, indices):
        P, c, constant = self.linearize(model.points, model.J, self.at(indices))
        if self.posture is not None:
            displacement = model.q[:, self.opt] - self.rest
            P = P + torch.diag(2 * self.posture_weight)
            c = c + 2 * self.posture_weight * displacement
            constant = constant + (self.posture_weight * displacement.square()).sum(-1)
        if self.limit_columns is not None:
            residual = self.joint_limit_residual(model)
            cols = self.limit_columns
            P[:, cols, cols] += 2 * self.limit_strength * (residual != 0)
            c[:, cols] += 2 * self.limit_strength * residual
            constant = constant + (self.limit_strength * residual.square()).sum(-1)
        return P, c, constant
