"""Canonical MANO segment-to-object proximity for human contact reference input."""

from __future__ import annotations

import hashlib
import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Mapping

import numpy as np

from leanretarget.contracts import object_asset_fingerprint
from leanretarget.contracts.contact_reference import (
    CONTACT_LINK_NAMES,
    ContactReference,
    ObjectContacts,
    SurfacePartition,
)
from leanretarget.object_kinematics import (
    object_part_world_poses as _reconstruct_object_part_world_poses,
)


@dataclass(frozen=True)
class HumanContactConfig:
    mano_assets_root: str
    sample_spacing_m: float = 0.002
    contact_threshold_m: float = 0.005
    workers: int = 1

    def __post_init__(self):
        if not isinstance(self.mano_assets_root, str) or not self.mano_assets_root.strip():
            raise ValueError("human segment contacts require contacts.mano_assets_root")
        for value in (self.sample_spacing_m, self.contact_threshold_m):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("human contact spacing and contact threshold must be positive")
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers < 1:
            raise ValueError("contacts.workers must be a positive integer")


def mano_vertex_segment_ids(weights: np.ndarray) -> np.ndarray:
    """Canonical contact segments from MANO skinning weights; palm is label 15."""
    if weights.shape != (778, 16) or not np.isfinite(weights).all():
        raise ValueError("invalid MANO skinning weights")
    # MANO native joints: wrist, index, middle, pinky, ring, thumb.
    joint_to_segment = np.array([15, 3, 4, 5, 6, 7, 8, 12, 13, 14, 9, 10, 11, 0, 1, 2])
    return joint_to_segment[weights.argmax(axis=1)]


def build_partitions(demo, config: HumanContactConfig) -> dict[str, SurfacePartition]:
    """Read licensed weights once; persist every label and sample used at runtime."""
    from leanretarget.scene.mano_runtime import patch_chumpy_compatibility

    patch_chumpy_compatibility()
    root = Path(config.mano_assets_root).expanduser()
    if (root / "mano").is_dir():
        root = root / "mano"
    paths = {side: root / f"MANO_{side}.pkl" for side in ("LEFT", "RIGHT")}
    partitions = {}
    for side in demo.hands:
        surface = demo.hand_surfaces.get(side)
        if surface is None or not surface.verified:
            raise ValueError(f"human contact requires a verified canonical {side} MANO surface")
        path = paths[side.upper()]
        fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        if fingerprint != surface.source_fingerprint:
            raise ValueError(f"{side} partition model differs from canonical source model")
        with path.open("rb") as stream:
            model = pickle.load(stream, encoding="latin1")  # Licensed local MANO model.
        faces = np.asarray(model["f"], dtype=np.int64)
        if faces.shape != (1538, 3) or not np.array_equal(faces, surface.faces[:1538]):
            raise ValueError(f"{side} native MANO topology/order mismatch")
        weights = np.asarray(model["weights"])
        labels = mano_vertex_segment_ids(weights)
        valid = valid_hand_frames(demo, side)
        if not np.any(valid):
            raise ValueError(f"no valid {side} hand surface frames")
        triangles = surface.vertices[valid][:, faces]
        max_edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=2), axis=3).max(
            axis=(0, 2)
        )
        subdivisions = np.maximum(1, np.ceil(max_edges / config.sample_spacing_m).astype(int))
        face_indices, barycentric = [], []
        for face_index, n in enumerate(subdivisions):
            # Include edges and vertices so mixed-label triangles leave no holes.
            bary = [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)]
            face_indices.extend([face_index] * len(bary))
            barycentric.extend(bary)
        face_indices = np.asarray(face_indices, dtype=np.int64)
        barycentric = np.asarray(barycentric, dtype=np.float64)
        vertex_labels = labels[faces[face_indices]]
        votes = (barycentric[:, :, None] * (vertex_labels[:, :, None] == np.arange(16))).sum(axis=1)
        partition = SurfacePartition(
            topology_fingerprint=surface.topology_fingerprint,
            model_fingerprint=fingerprint,
            vertex_segment_ids=labels,
            face_indices=face_indices,
            barycentric=barycentric,
            sample_segment_ids=votes.argmax(axis=1),
        )
        partition.validate(surface)
        partitions[side] = partition
    return partitions


def valid_hand_frames(demo, side: str) -> np.ndarray:
    hand, surface = demo.hands[side], demo.hand_surfaces[side]
    valid = np.isfinite(hand.keypoints).all(axis=(1, 2)) & np.isfinite(surface.vertices).all(
        axis=(1, 2)
    )
    for mask in (hand.validity, surface.validity):
        if mask is not None:
            valid &= mask
    return valid


def _contact_parameters(config: HumanContactConfig) -> dict:
    return {
        "sample_spacing_m": config.sample_spacing_m,
        "contact_threshold_m": config.contact_threshold_m,
        "partition": "native_mano_skinning_argmax",
        "palm_label": 15,
        "include_palm": True,
        "sample_vote_tie": "segment_order",
        "point_tie": "sample_order",
        "point_rule": "nearest_point_on_canonical_part_triangles",
        "temporal_smoothing": False,
    }


def _extract_hand_chunk(surface, partition, parts, poses, valid, frames, config, label):
    """Process a frame block with one set of read-only object trees."""
    from scipy.spatial.transform import Rotation

    from leanretarget.scene.triangle_surface import TriangleSurface

    started = perf_counter()
    shape = (len(frames), len(parts), len(CONTACT_LINK_NAMES))
    events, points, validity = np.zeros(shape, bool), np.zeros((*shape, 3)), np.zeros(shape, bool)
    meshes = {name: TriangleSurface(mesh.vertices, mesh.faces) for name, mesh in parts.items()}
    faces = surface.faces[partition.face_indices]
    barycentric = partition.barycentric
    labels = partition.sample_segment_ids
    segment_indices = [np.flatnonzero(labels == s) for s in range(len(CONTACT_LINK_NAMES))]
    for row, frame in enumerate(frames):
        if not valid[frame]:
            continue
        world = np.einsum("ni,nij->nj", barycentric, surface.vertices[frame, faces])
        for p, (part, mesh) in enumerate(meshes.items()):
            pose = poses[part][frame]
            if not np.isfinite(pose).all():
                continue
            rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
            local = rotation.inv().apply(world - pose[:3])
            margin = config.contact_threshold_m + 1e-12
            nearby = np.all(
                (local >= mesh.bounds[0] - margin) & (local <= mesh.bounds[1] + margin),
                axis=1,
            )
            closest, distance = np.zeros_like(local), np.full(len(local), np.inf)
            if nearby.any():
                closest[nearby], distance[nearby] = mesh.closest(
                    local[nearby], config.contact_threshold_m
                )
            validity[row, p] = True
            for s, indices in enumerate(segment_indices):
                if not len(indices):
                    validity[row, p, s] = False
                    continue
                nearest = indices[np.argmin(distance[indices])]
                if distance[nearest] < config.contact_threshold_m:
                    events[row, p, s] = True
                    points[row, p, s] = closest[nearest]
        if frame % 30 == 0:
            print(
                f"Human contact extraction: {label} {frame}/{len(valid)} "
                f"block_elapsed={perf_counter() - started:.1f}s",
                flush=True,
            )
    return events, points, validity


def extract_contacts(
    demo,
    assets,
    partitions: Mapping[str, SurfacePartition],
    config: HumanContactConfig,
) -> ContactReference:
    """Query canonical triangles; worker count does not change samples or ties."""
    sides = tuple(demo.hands)
    frame_count = len(demo.timestamps)
    objects = {}
    for side in sides:
        partitions[side].validate(demo.hand_surfaces[side])
    for object_id in sorted(demo.objects):
        trajectory = demo.objects[object_id]
        asset = assets[trajectory.asset_id]
        poses = _reconstruct_object_part_world_poses(asset, trajectory)
        part_names = tuple(asset.parts)
        shape = (frame_count, len(sides), len(part_names), len(CONTACT_LINK_NAMES))
        events = np.zeros(shape, dtype=bool)
        points = np.zeros((*shape, 3))
        validity = np.zeros(shape, dtype=bool)
        workers = min(config.workers, frame_count * len(sides))
        # Spawn avoids inheriting simulator/GPU or native-library thread state.
        pool = (
            ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            )
            if workers > 1
            else nullcontext()
        )
        with pool as executor:
            jobs = []
            for h, side in enumerate(sides):
                valid = valid_hand_frames(demo, side)
                if trajectory.validity is not None:
                    valid &= trajectory.validity
                for frames in np.array_split(np.arange(frame_count), min(workers, frame_count)):
                    args = (
                        demo.hand_surfaces[side],
                        partitions[side],
                        asset.parts,
                        poses,
                        valid,
                        frames,
                        config,
                        f"{object_id} {side}",
                    )
                    job = (
                        executor.submit(_extract_hand_chunk, *args)
                        if executor is not None
                        else _extract_hand_chunk(*args)
                    )
                    jobs.append((h, frames, job))
            for h, frames, job in jobs:
                result = job.result() if executor is not None else job
                events[frames, h], points[frames, h], validity[frames, h] = result
        objects[object_id] = ObjectContacts(
            object_asset_fingerprint(asset), part_names, events, points, validity
        )
    result = ContactReference(
        kind="human_segments",
        timestamps=demo.timestamps.copy(),
        source_frame_indices=np.arange(frame_count, dtype=np.int64),
        hand_sides=sides,
        names=CONTACT_LINK_NAMES,
        objects=objects,
        partitions=partitions,
        parameters=_contact_parameters(config),
    )
    result.validate_source(demo, assets)
    return result
