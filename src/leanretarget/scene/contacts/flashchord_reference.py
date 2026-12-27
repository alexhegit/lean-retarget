# Portions adapted from FlashCHORD / V2D (NVIDIA), Apache-2.0:
#   v2d_task_library_loader/lib/contact_utils.py and flash_chord/h2r/prepare.py::features.
"""FlashCHORD's demo hand-object contact labels, one contact per MANO link.

Per frame: object surface samples within ``threshold`` of the MANO mesh are contacts; each goes
to the nearest MANO link (mean of its joints); a link's contact is the softmax(-distance)-weighted
mean of its hand points, projected to the nearest object sample (position and inward normal),
with the voted part id. Contacts are stored in the frame of their own part.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# robotic_grounding.retarget.params.MANO_HAND_LINKS over MANO21 (wrist, then finger by finger).
MANO_HAND_LINKS = (
    (0, 1, 5, 9, 13, 17),
    (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
)
NUM_MANO_LINKS = len(MANO_HAND_LINKS)
# FlashCHORD replaces the MANO21 tips with its own manotorch surface vertices.
MANO21_TIP_SLOTS = (4, 8, 12, 16, 20)


def native_tip_vertices(side: str) -> tuple[int, ...]:
    return (745, 317, 444 if side == "right" else 445, 556, 673)


@dataclass(frozen=True)
class FlashChordContactReference:
    """``(T, H, L)`` link contacts in their part frame; ``part`` is 1-indexed, 0 = inactive."""

    hand_sides: tuple[str, ...]
    part_names: tuple[str, ...]
    pos_local: np.ndarray  # (T, H, L, 3) float32
    normal_local: np.ndarray  # (T, H, L, 3) float32, inward unit normal
    part: np.ndarray  # (T, H, L) int32
    part_radius: np.ndarray  # (P,) float32, largest mesh vertex norm in the part frame

    def __post_init__(self) -> None:
        t, h, links = self.part.shape
        if (
            h != len(self.hand_sides)
            or links != NUM_MANO_LINKS
            or self.pos_local.shape != (t, h, links, 3)
            or self.normal_local.shape != (t, h, links, 3)
            or self.part_radius.shape != (len(self.part_names),)
        ):
            raise ValueError("FlashCHORD contact reference arrays have inconsistent shapes")
        if np.any(self.part < 0) or np.any(self.part > len(self.part_names)):
            raise ValueError("FlashCHORD contact part ids are out of range")
        if not all(np.isfinite(a).all() for a in (self.pos_local, self.normal_local)):
            raise ValueError("FlashCHORD contact reference must be finite")
        if not np.all(np.isfinite(self.part_radius)) or np.any(self.part_radius <= 0):
            raise ValueError("FlashCHORD part radii must be finite and positive")

    def sampled(self, indices: np.ndarray) -> "FlashChordContactReference":
        return FlashChordContactReference(
            self.hand_sides, self.part_names, self.pos_local[indices],
            self.normal_local[indices], self.part[indices], self.part_radius,
        )


def sample_part_surfaces(meshes, samples_per_part: int):
    """``sample_surface_even(mesh, n, seed=1+i)`` with inward normals, as FlashCHORD."""
    import trimesh

    sampled = []
    for index, mesh in enumerate(meshes):
        surface = trimesh.Trimesh(
            np.asarray(mesh.vertices), np.asarray(mesh.faces), process=False
        )
        points, faces = trimesh.sample.sample_surface_even(
            surface, samples_per_part, seed=1 + index
        )
        sampled.append((np.asarray(points), -np.asarray(surface.face_normals[faces])))
    return sampled


def label_frame(
    joints,
    hand_vertices,
    points_w,
    normals_w,
    part_ids,
    threshold: float,
):
    """One frame of FlashCHORD contact labels (torch float32 in, float32 out).

    Args:
        joints: (21, 3) MANO21 joints with FlashCHORD tips.
        hand_vertices: (778, 3) MANO vertices.
        points_w / normals_w: (N, 3) object samples and inward normals, all parts.
        part_ids: (N,) 1-indexed part id of each sample.
        threshold: contact distance [m].

    Returns:
        ``(pos (L, 3), normal (L, 3), pid (L,))``; inactive links are zero.
    """
    import torch

    links = len(MANO_HAND_LINKS)
    device = points_w.device
    zero3 = torch.zeros((links, 3), dtype=torch.float32, device=device)
    # approximate_contact_with_id: object samples nearest to the hand mesh.
    dists = torch.clamp(torch.cdist(points_w, hand_vertices), min=0.0, max=100.0)
    closest_dist = dists.amin(dim=-1)
    mask = closest_dist < threshold
    if not bool(mask.any()):
        return zero3, zero3.clone(), torch.zeros(links, dtype=torch.float32, device=device)
    hand_points = hand_vertices[dists.argmin(dim=-1)][mask]
    contact_part = part_ids[mask]
    contact_dist = closest_dist[mask]
    # compute_hand_link_contact_positions: assign contacts to the nearest MANO link.
    link_positions = torch.stack([joints[list(index)].mean(dim=0) for index in MANO_HAND_LINKS])
    nearest_link = torch.cdist(hand_points, link_positions).argmin(dim=-1)
    hand_pos = torch.zeros((links, 3), dtype=torch.float32, device=device)
    pid = torch.zeros(links, dtype=torch.float32, device=device)
    for link in range(links):
        selected = nearest_link == link
        if not bool(selected.any()):
            continue
        weights = torch.nn.functional.softmax(-contact_dist[selected], dim=-1)
        hand_pos[link] = (hand_points[selected] * weights[:, None]).sum(dim=0)
        pid[link] = contact_part[selected].mode().values.item()
    # find_object_contact_positions: the nearest object sample of every link position.
    nearest_sample = torch.cdist(hand_pos, points_w).argmin(dim=-1)
    pos = points_w[nearest_sample].clone()
    normal = normals_w[nearest_sample].clone()
    invalid = hand_pos.norm(dim=-1) < 1e-3
    pos[invalid] = 0.0
    normal[invalid] = 0.0
    # FlashCHORD prepare: a failed projection is an inactive slot, never an active zero normal.
    valid = (torch.linalg.vector_norm(normal, dim=-1) > 1e-6) & (pid > 0)
    pid = torch.where(valid, pid, 0)
    normal = torch.where(valid[:, None], torch.nn.functional.normalize(normal, dim=-1), 0)
    pos = torch.where(valid[:, None], pos, 0)
    return pos, normal, pid


def extract_flashchord_contacts(
    demo,
    object_assets,
    object_ids: tuple[str, ...],
    hand_sides: tuple[str, ...],
    *,
    threshold: float,
    samples_per_part: int,
) -> FlashChordContactReference:
    """Label every source frame of ``demo`` for the stacked parts of ``object_ids``."""
    import torch
    from scipy.spatial.transform import Rotation

    from leanretarget.object_kinematics import object_part_world_poses

    multiple = len(object_ids) > 1
    part_names, meshes, poses, valid_object = [], [], [], np.ones(len(demo.timestamps), bool)
    for object_id in object_ids:
        trajectory = demo.objects[object_id]
        asset = object_assets[object_id]
        world = object_part_world_poses(asset, trajectory)
        if trajectory.validity is not None:
            valid_object &= np.asarray(trajectory.validity, dtype=bool)
        for part, mesh in asset.parts.items():
            part_names.append(f"{object_id}/{part}" if multiple else part)
            meshes.append(mesh)
            poses.append(np.asarray(world[part], dtype=np.float64))
    poses = np.stack(poses, axis=1)  # (T, P, 7) xyz + wxyz
    valid_object &= np.isfinite(poses).all(axis=(1, 2))
    radius = np.asarray(
        [np.max(np.linalg.norm(np.asarray(mesh.vertices), axis=-1)) for mesh in meshes],
        dtype=np.float32,
    )
    sampled = sample_part_surfaces(meshes, samples_per_part)
    sample_part = np.concatenate(
        [np.full(len(points), index + 1) for index, (points, _) in enumerate(sampled)]
    )
    frames, parts = poses.shape[:2]
    shape = (frames, len(hand_sides), NUM_MANO_LINKS)
    pos_local = np.zeros((*shape, 3), dtype=np.float32)
    normal_local = np.zeros((*shape, 3), dtype=np.float32)
    part = np.zeros(shape, dtype=np.int32)
    quaternions = poses[..., 3:].copy()
    quaternions[~valid_object] = (1.0, 0.0, 0.0, 0.0)  # never used: those frames stay inactive
    rotations = [Rotation.from_quat(quaternions[:, p][:, [1, 2, 3, 0]]) for p in range(parts)]
    part_ids = torch.as_tensor(sample_part, dtype=torch.float32)
    # As FlashCHORD's preparation: each frame is a few small ops, and parallel trainings with
    # default threads oversubscribe the CPU.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _label_frames(
            demo, hand_sides, valid_object, sampled, rotations, poses, part_ids, threshold,
            pos_local, normal_local, part,
        )
    finally:
        torch.set_num_threads(threads)
    return FlashChordContactReference(
        tuple(hand_sides), tuple(part_names), pos_local, normal_local, part, radius
    )


def _label_frames(
    demo, hand_sides, valid_object, sampled, rotations, poses, part_ids, threshold,
    pos_local, normal_local, part,
):
    import torch

    from leanretarget.postprocess_human_demo.contacts import valid_hand_frames

    for h, side in enumerate(hand_sides):
        surface = demo.hand_surfaces[side]
        if (
            surface.provenance.get("vertex_order") != "licensed_mano_778_native"
            or surface.vertices.shape[1:] != (778, 3)
        ):
            raise ValueError("FlashCHORD contacts require native MANO 778 hand vertices")
        valid = valid_hand_frames(demo, side) & valid_object
        tips = list(native_tip_vertices(side))
        for t in np.flatnonzero(valid):
            joints = np.array(demo.hands[side].keypoints[t], dtype=np.float64, copy=True)
            joints[list(MANO21_TIP_SLOTS)] = surface.vertices[t, tips]
            points_w = np.concatenate(
                [rotations[p][t].apply(points) + poses[t, p, :3]
                 for p, (points, _) in enumerate(sampled)]
            )
            normals_w = np.concatenate(
                [rotations[p][t].apply(normal) for p, (_, normal) in enumerate(sampled)]
            )
            pos, normal, pid = label_frame(
                torch.as_tensor(joints, dtype=torch.float32),
                torch.as_tensor(surface.vertices[t], dtype=torch.float32),
                torch.as_tensor(points_w, dtype=torch.float32),
                torch.as_tensor(normals_w, dtype=torch.float32),
                part_ids,
                threshold,
            )
            pos, normal = pos.numpy().astype(np.float64), normal.numpy().astype(np.float64)
            pid = pid.numpy().astype(np.int32)
            for link in np.flatnonzero(pid > 0):
                p = pid[link] - 1
                inverse = rotations[p][t].inv()
                pos_local[t, h, link] = inverse.apply(pos[link] - poses[t, p, :3])
                normal_local[t, h, link] = inverse.apply(normal[link])
            part[t, h] = pid


def prepare_training_flashchord_contacts(bundle, hand_sides, config) -> FlashChordContactReference:
    """Label the bundle's postprocessed source and sample it on the task query clock."""
    from leanretarget.scene.contacts.reference import nearest_source_indices

    demo = bundle.loaded_artifact.source.postprocessed.demo
    missing = set(hand_sides) - set(demo.hands)
    if missing:
        raise ValueError(f"FlashCHORD contacts lack demo hands {sorted(missing)}")
    labels = extract_flashchord_contacts(
        demo,
        bundle.loaded_artifact.source.object_assets,
        tuple(bundle.objects),
        tuple(hand_sides),
        threshold=config.reference_contact_threshold_m,
        samples_per_part=config.reference_surface_samples_per_part,
    )
    return labels.sampled(nearest_source_indices(demo.timestamps, bundle.query_times))
