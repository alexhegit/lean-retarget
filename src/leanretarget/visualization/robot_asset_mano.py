"""The open MANO hands that the robot viewer shows next to the robot."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from leanretarget.scene.mano_keypoints import select_mano_fingertips
from leanretarget.scene.mano_runtime import (
    patch_chumpy_compatibility,
    stage_mano_models,
)
from leanretarget.visualization.scene import SIDE_COLORS


@dataclass(frozen=True, slots=True)
class OpenManoOverlay:
    """One hand mesh in the frame of its wrist, and the pose of the wrist."""

    component_name: str
    hand_side: str
    model_path: Path
    vertices: np.ndarray
    faces: np.ndarray
    pose: np.ndarray
    color: tuple[int, int, int]
    keypoints: np.ndarray


def build_open_mano_overlays(
    mano_assets_root: Path,
    component_frames: Mapping[str, tuple[str, np.ndarray]],
    shape_betas: tuple[float, ...],
    *,
    fingers_together: bool = False,
    fingertip_keypoints: str = "native",
) -> tuple[OpenManoOverlay, ...]:
    """Build open MANO meshes, optionally aligning three fingers with the zero-pose middle."""
    betas = np.asarray(shape_betas, dtype=np.float32)
    if betas.shape != (10,) or not np.isfinite(betas).all():
        raise ValueError("open MANO shape_betas must contain ten finite values")
    model_paths = _find_mano_model_paths(mano_assets_root)
    torch, mano_layer_type = _import_mano_runtime()
    overlays: list[OpenManoOverlay] = []
    with tempfile.TemporaryDirectory(prefix="leanretarget_view_robot_mano_") as temporary_root:
        stage_mano_models(Path(temporary_root), model_paths)
        for component_name, (hand_side, pose) in component_frames.items():
            layer = mano_layer_type(
                mano_assets_root=temporary_root,
                rot_mode="axisang",
                side=hand_side,
                center_idx=0,
                use_pca=False,
                flat_hand_mean=True,
            ).to("cpu")
            with torch.no_grad():
                pose_coeffs = torch.zeros((1, 48), dtype=torch.float32)
                output = layer(
                    pose_coeffs=pose_coeffs,
                    betas=torch.from_numpy(betas[None]),
                )
                if fingers_together:
                    rest = _numpy(output.joints)[0]
                    # Preserve the middle finger's native zero-pose curvature and direction.
                    directions = np.diff(rest[9:13], axis=0)
                    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                    # MANO native joints: index=1, pinky=7, ring=10.
                    # Align corresponding phalanges; middle and thumb coefficients stay zero.
                    for keypoint, joint in ((5, 1), (13, 10), (17, 7)):
                        parent = Rotation.identity()
                        for segment in range(3):
                            direction = directions[segment]
                            finger = rest[keypoint + segment + 1] - rest[keypoint + segment]
                            finger = finger / np.linalg.norm(finger)
                            axis = np.cross(finger, direction)
                            sine = np.linalg.norm(axis)
                            angle = np.arctan2(sine, np.dot(finger, direction))
                            absolute = Rotation.from_rotvec(axis * angle / max(sine, 1e-12))
                            local = (parent.inv() * absolute).as_rotvec()
                            start = (joint + segment) * 3
                            pose_coeffs[0, start:start + 3] = torch.from_numpy(
                                local.astype(np.float32)
                            )
                            parent = absolute
                    output = layer(pose_coeffs=pose_coeffs, betas=torch.from_numpy(betas[None]))
            vertices = _numpy(output.verts)[0]
            joints = _numpy(output.joints)[0]
            joints = select_mano_fingertips(joints, vertices, hand_side, fingertip_keypoints)
            faces = _numpy(layer.th_faces)
            wrist_origin = np.asarray(joints[0], dtype=np.float32)
            overlays.append(
                OpenManoOverlay(
                    component_name=component_name,
                    hand_side=hand_side,
                    model_path=model_paths[hand_side.upper()],
                    vertices=np.ascontiguousarray(
                        vertices - wrist_origin[None, :], dtype=np.float32
                    ),
                    faces=np.ascontiguousarray(faces, dtype=np.int64),
                    pose=np.asarray(pose, dtype=np.float64).copy(),
                    color=SIDE_COLORS[hand_side],
                    keypoints=np.ascontiguousarray(
                        joints - wrist_origin[None, :], dtype=np.float32
                    ),
                )
            )
    return tuple(overlays)


def _find_mano_model_paths(root: Path) -> dict[str, Path]:
    """Resolve both licensed models from supported local MANO layouts."""
    base = root.expanduser().resolve()
    directories = (base / "models", base / "mano", base, base.parent / "mano")
    paths: dict[str, Path] = {}
    for side in ("RIGHT", "LEFT"):
        for directory in directories:
            candidate = directory / f"MANO_{side}.pkl"
            if candidate.is_file():
                paths[side] = candidate.resolve()
                break
        else:
            raise FileNotFoundError(
                f"missing licensed MANO_{side}.pkl near {base}; "
                "set visualization.mano_assets_root or LEANRETARGET_MANO_ASSETS_ROOT"
            )
    return paths


def _import_mano_runtime() -> tuple[Any, Any]:
    """Load the optional, manually installed MANO runtime only when requested."""
    patch_chumpy_compatibility()
    try:
        import torch
        from manotorch.manolayer import ManoLayer  # pyright: ignore[reportMissingImports]
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError(
            "open MANO visualization requires the documented Torch/manotorch/chumpy "
            "runtime and licensed MANO models"
        ) from error
    return torch, ManoLayer


def _numpy(value: object) -> np.ndarray:
    """Detach one MANO runtime tensor into a NumPy array."""
    tensor: Any = value
    return np.asarray(tensor.detach().cpu().numpy())
