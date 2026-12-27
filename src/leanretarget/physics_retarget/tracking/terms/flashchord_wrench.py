# Portions adapted from FlashCHORD (NVIDIA), Apache-2.0:
#   flash_chord/objectives/wrench.py and flash_chord/objectives/contact.py.
"""FlashCHORD grasp wrench-space support and its three contact objectives (Warp).

Contacts use the layout ``[N, H, P, L]`` (rows, hands, object parts, contact links); a contact
with direction norm ``<= 1e-3`` is inactive. Supports use ``[N, H, P, K]`` (K basis directions).
"""

from __future__ import annotations

import numpy as np
import warp as wp

_ACTIVE = wp.constant(1.0e-3)


def sample_wrench_basis(num_basis: int, rc: float, seed: int = 0) -> np.ndarray:
    """``(num_basis, 6)`` directions on the 6-D unit sphere with torque dims pre-scaled by 1/rc."""
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((num_basis, 6))
    basis[:, 3:] /= rc
    basis /= np.linalg.norm(basis, axis=-1, keepdims=True).clip(min=1e-8)
    return basis.astype(np.float32)


def friction_cone_angles(num_edges: int) -> tuple[np.ndarray, np.ndarray]:
    """cos/sin of ``num_edges`` evenly spaced phase angles in ``[0, 2pi)``."""
    theta = np.linspace(0.0, 2.0 * np.pi, num_edges + 1)[:-1]
    return np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)


@wp.func
def _wrench_support_range(
    contact_pos: wp.array(dtype=wp.vec3),
    contact_normal: wp.array(dtype=wp.vec3),
    contact_start: int,
    num_contacts: int,
    d: wp.spatial_vector,
    cos_t: wp.array(dtype=wp.float32),
    sin_t: wp.array(dtype=wp.float32),
    mu: float,
    rc: float,
    num_edges: int,
) -> float:
    """Support of contacts in one contiguous range along direction ``d``."""
    df = wp.spatial_top(d)
    dt = wp.spatial_bottom(d)
    best = float(0.0)
    for c in range(num_contacts):
        n = contact_normal[contact_start + c]
        if wp.length(n) > 1.0e-3:
            nn = wp.normalize(n)
            p = contact_pos[contact_start + c]
            # Frisvad 2012 tangent basis
            sign = wp.where(nn[2] >= 0.0, 1.0, -1.0)
            a = -1.0 / (sign + nn[2])
            bb = nn[0] * nn[1] * a
            t1 = wp.normalize(wp.vec3(1.0 + sign * nn[0] * nn[0] * a, sign * bb, -sign * nn[0]))
            t2 = wp.normalize(wp.vec3(bb, sign + nn[1] * nn[1] * a, -nn[1]))
            for e in range(num_edges + 1):
                f = nn
                if e < num_edges:
                    f = wp.normalize(nn + mu * (cos_t[e] * t1 + sin_t[e] * t2))
                torque = wp.cross(p, f) / rc
                val = wp.dot(df, f) + wp.dot(dt, torque)
                best = wp.max(best, val)
    return best


@wp.kernel
def wrench_support(
    contact_pos: wp.array(dtype=wp.vec3),  # [N*H*P*L] part-frame points
    contact_normal: wp.array(dtype=wp.vec3),  # [N*H*P*L] directions; ~0 = inactive
    basis: wp.array(dtype=wp.spatial_vector),  # [P*K]
    cos_t: wp.array(dtype=wp.float32),
    sin_t: wp.array(dtype=wp.float32),
    mu: float,
    rc: wp.array(dtype=wp.float32),  # [P]
    num_hands: int,
    num_parts: int,
    num_links: int,
    num_basis: int,
    num_edges: int,
    support: wp.array(dtype=wp.float32),  # [N*H*P*K]
) -> None:
    """Per (row, hand, part, direction): clamp(max over contacts x (edges+normal) of d.w, 0)."""
    tid = wp.tid()
    k = tid % num_basis
    cell = tid // num_basis  # ((n * H + h) * P + p)
    part = cell % num_parts
    support[tid] = _wrench_support_range(
        contact_pos,
        contact_normal,
        cell * num_links,
        num_links,
        basis[part * num_basis + k],
        cos_t,
        sin_t,
        mu,
        rc[part],
        num_edges,
    )


@wp.func
def _idx(w: int, h: int, b: int, k: int, n_hands: int, n_bodies: int, n_basis: int) -> int:
    return ((w * n_hands + h) * n_bodies + b) * n_basis + k


@wp.kernel
def contact_wrench_support_objective(
    cmd_sup: wp.array(dtype=wp.float32),
    cur_sup: wp.array(dtype=wp.float32),
    n_hands: int,
    n_bodies: int,
    n_basis: int,
    tolerance: float,
    var: float,
    objective: wp.array(dtype=wp.float32),
) -> None:
    """Tolerance-band match of cur vs cmd supports, gated by both active; mean over basis dirs /
    bodies / active hands."""
    w = wp.tid()
    hand_sum = float(0.0)
    n_active_hands = float(0.0)
    for h in range(n_hands):
        body_sum = float(0.0)
        n_active_bodies = float(0.0)
        for b in range(n_bodies):
            k_sum = float(0.0)
            cmd_num = float(0.0)
            body_active = int(0)
            for k in range(n_basis):
                i = _idx(w, h, b, k, n_hands, n_bodies, n_basis)
                cs = cmd_sup[i]
                us = cur_sup[i]
                if cs > _ACTIVE:
                    cmd_num += 1.0
                    body_active = 1
                    if us > _ACTIVE:
                        better = wp.max((1.0 - tolerance) * cs - us, 0.0)
                        too_large = wp.max(us - (1.0 + tolerance) * cs, 0.0)
                        loss = better * better + too_large * too_large
                        k_sum += wp.exp(-loss / var)
            if cmd_num > 1.0e-6:
                body_sum += k_sum / cmd_num
            if body_active == 1:
                n_active_bodies += 1.0
        if n_active_bodies > 1.0e-6:
            hand_sum += body_sum / n_active_bodies
            n_active_hands += 1.0
    if n_active_hands > 1.0e-6:
        objective[w] = hand_sum / n_active_hands
    else:
        objective[w] = 0.0


@wp.kernel
def missed_contact_penalty(
    cmd_sup: wp.array(dtype=wp.float32),
    cur_sup: wp.array(dtype=wp.float32),
    n_hands: int,
    n_bodies: int,
    n_basis: int,
    penalty: wp.array(dtype=wp.float32),
) -> None:
    """Per active hand: fraction of commanded basis directions per body that the agent failed to
    cover, averaged over commanded-active bodies; averaged over active hands."""
    w = wp.tid()
    hand_sum = float(0.0)
    n_active_hands = float(0.0)
    for h in range(n_hands):
        body_sum = float(0.0)
        n_active_bodies = float(0.0)
        for b in range(n_bodies):
            n_expected = float(0.0)
            n_missed = float(0.0)
            for k in range(n_basis):
                i = _idx(w, h, b, k, n_hands, n_bodies, n_basis)
                if cmd_sup[i] > _ACTIVE:
                    n_expected += 1.0
                    if cur_sup[i] <= _ACTIVE:
                        n_missed += 1.0
            if n_expected > 0.0:
                body_sum += n_missed / n_expected
                n_active_bodies += 1.0
        if n_active_bodies > 1.0e-6:
            hand_sum += body_sum / n_active_bodies
            n_active_hands += 1.0
    if n_active_hands > 1.0e-6:
        penalty[w] = hand_sum / n_active_hands
    else:
        penalty[w] = 0.0


@wp.kernel
def unintended_contact_penalty(
    cmd_sup: wp.array(dtype=wp.float32),
    cur_sup: wp.array(dtype=wp.float32),
    n_hands: int,
    n_bodies: int,
    n_basis: int,
    penalty: wp.array(dtype=wp.float32),
) -> None:
    """Per hand: fraction of bodies with contact the reference doesn't ask for (binary) + mean
    squared support on those bodies (continuous); summed over hands (no hand normalization)."""
    w = wp.tid()
    total = float(0.0)
    for h in range(n_hands):
        unintended_count = float(0.0)
        support_sum = float(0.0)
        n_inactive = float(0.0)
        for b in range(n_bodies):
            cmd_active = int(0)
            cur_active = int(0)
            sup_sq = float(0.0)
            for k in range(n_basis):
                i = _idx(w, h, b, k, n_hands, n_bodies, n_basis)
                if cmd_sup[i] > _ACTIVE:
                    cmd_active = 1
                if cur_sup[i] > _ACTIVE:
                    cur_active = 1
                u = wp.max(cur_sup[i], 0.0)
                sup_sq += u * u
            if cmd_active == 0:
                n_inactive += 1.0
                support_sum += sup_sq / float(n_basis)
                if cur_active == 1:
                    unintended_count += 1.0
        binary = unintended_count / float(n_bodies)
        cont = support_sum / wp.max(n_inactive, 1.0e-6)
        total += binary + cont
    penalty[w] = total


class WrenchSupport:
    """Device constants of one task: per-part basis, cone angles and radii."""

    def __init__(self, part_radius, num_basis, num_edges, mu, seed, device):
        self.num_parts = len(part_radius)
        self.num_basis = int(num_basis)
        self.num_edges = int(num_edges)
        self.mu = float(mu)
        self.device = wp.get_device(str(device))
        basis = np.concatenate(
            [sample_wrench_basis(num_basis, 1.0, seed + part) for part in range(self.num_parts)]
        )
        cos_t, sin_t = friction_cone_angles(num_edges)
        self.basis = wp.array(basis, dtype=wp.spatial_vector, device=self.device)
        self.cos_t = wp.array(cos_t, dtype=wp.float32, device=self.device)
        self.sin_t = wp.array(sin_t, dtype=wp.float32, device=self.device)
        radius = np.asarray(part_radius, np.float32)
        self.rc = wp.array(radius, dtype=wp.float32, device=self.device)

    def support(self, positions, directions, stream=None):
        """Torch ``(N, H, P, L, 3)`` part-frame contacts -> torch ``(N, H, P, K)`` supports."""
        import torch

        rows, hands, parts, links, _ = positions.shape
        if parts != self.num_parts or directions.shape != positions.shape:
            raise ValueError("wrench support contacts must have shape (N, H, P, L, 3)")
        out = torch.empty(
            (rows, hands, parts, self.num_basis), dtype=torch.float32, device=positions.device
        )
        wp.launch(
            wrench_support,
            dim=out.numel(),
            inputs=[
                wp.from_torch(positions.reshape(-1, 3).contiguous(), dtype=wp.vec3),
                wp.from_torch(directions.reshape(-1, 3).contiguous(), dtype=wp.vec3),
                self.basis, self.cos_t, self.sin_t, self.mu, self.rc,
                hands, parts, links, self.num_basis, self.num_edges,
            ],
            outputs=[wp.from_torch(out.reshape(-1))],
            device=self.device,
            stream=stream,
        )
        return out


def contact_objectives(
    reference, current, tolerance, var, stream=None, *, enabled=(True, True, True)
):
    """Torch ``(B, H, P, K)`` supports -> ``(support, missed, unintended)``, each ``(B,)``.

    A term that is not ``enabled`` is not computed and returned as ``None``.
    """
    import torch

    rows, hands, parts, basis = current.shape
    cmd = wp.from_torch(reference.reshape(-1).contiguous())
    cur = wp.from_torch(current.reshape(-1).contiguous())
    outputs = [
        torch.empty(rows, dtype=torch.float32, device=current.device) if use else None
        for use in enabled
    ]
    device = wp.device_from_torch(current.device)
    for kernel, extra, out in (
        (contact_wrench_support_objective, [float(tolerance), float(var)], outputs[0]),
        (missed_contact_penalty, [], outputs[1]),
        (unintended_contact_penalty, [], outputs[2]),
    ):
        if out is None:
            continue
        wp.launch(
            kernel,
            dim=rows,
            inputs=[cmd, cur, hands, parts, basis, *extra],
            outputs=[wp.from_torch(out)],
            device=device,
            stream=stream,
        )
    return tuple(outputs)
