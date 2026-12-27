"""The scene of RL tracking: imports, source window, settings and supported objects."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import leanretarget.physics_retarget.tracking.reference as reference
import leanretarget.physics_retarget.tracking.scene as scene


@pytest.mark.parametrize("modules,runtimes", [
    (["rl_tracking"], ("torch", "unilab")),
    ([f"tracking.{name}" for name in (
        "scene", "scene_smoke", "reference", "registry", "training.results",
    )], ("torch", "unilab", "unisim")),
])
def test_launch_modules_import_without_the_training_runtimes(modules, runtimes) -> None:
    """A clean interpreter keeps the check independent of the imports of other tests."""
    names = ", ".join(f"leanretarget.physics_retarget.{name}" for name in modules)
    code = f"import sys, {names}\nprint(*(n for n in {runtimes} if n in sys.modules))"
    completed = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True, timeout=60,
    )
    assert completed.stdout.strip() == ""


def test_source_window_uses_timestamp_search_and_rejects_empty_ranges() -> None:
    """Verify non-grid bounds select enclosed states without index assumptions."""
    timestamps = np.asarray([0.0, 0.5, 1.0, 1.5])
    resolved = reference.resolve_source_window(
        timestamps, reference.SourceWindow(start_s=0.1, end_s=1.1)
    )

    assert resolved.start_index == 1
    assert resolved.stop_index == 3
    assert resolved.start_s == 0.5
    assert resolved.end_s == 1.0
    with pytest.raises(ValueError, match="does not select"):
        reference.resolve_source_window(timestamps, reference.SourceWindow(start_s=0.1, end_s=0.2))


def test_tracking_recipe_rejects_an_unsupported_target_before_materialization() -> None:
    """Reject prismatic coordinates instead of treating them as angle errors."""
    bundle = SimpleNamespace(
        target_object=SimpleNamespace(object_instance_id="mug", asset_id="mug"),
        object_asset=SimpleNamespace(
            asset_id="mug", joints=(SimpleNamespace(joint_type="prismatic"),),
        ),
        collision_resource=None,
        object_point_profile=None,
    )

    with pytest.raises(ValueError, match="requires revolute joints"):
        scene.validate_tracking_object_structure(bundle)  # type: ignore[arg-type]


@pytest.mark.parametrize("joint_count", [0, 1, 2])
def test_tracking_recipe_accepts_rigid_and_multiple_hinge_objects(joint_count):
    from leanretarget.contracts import (
        ObjectAsset,
        ObjectJoint,
        ObjectMesh,
        object_asset_fingerprint,
    )

    mesh = ObjectMesh(
        vertices=np.array([[0., 0., 0.], [0.1, 0., 0.], [0., 0.1, 0.]]),
        faces=np.array([[0, 1, 2]]),
    )
    names = [f"part_{index}" for index in range(joint_count + 1)]
    asset = ObjectAsset(
        asset_id="object",
        root_part=names[0],
        parts=dict.fromkeys(names, mesh),
        joints=tuple(
            ObjectJoint(
                name=f"hinge_{i}", parent=names[i], child=names[i + 1],
                joint_type="revolute", axis=(0., 0., 1.),
                origin_pose=(0., 0., 0., 1., 0., 0., 0.), limits=(-1., 1.),
            )
            for i in range(joint_count)
        ),
    )
    tracking = {
        name: SimpleNamespace(object_part=name, point_names=(f"{name}_tracking",))
        for name in names
    }
    bundle = SimpleNamespace(
        target_object=SimpleNamespace(
            object_instance_id="object", asset_id=asset.asset_id,
            joint_names=asset.joint_names, q=np.zeros((2, joint_count)), tracking_parts=tracking,
        ),
        object_asset=asset,
        object_point_profile=SimpleNamespace(object_instance_id="object", tracking_parts=tracking),
        collision_resource=SimpleNamespace(
            object_asset_fingerprint=object_asset_fingerprint(asset),
            frame="object_part_local", unit="m",
            pieces=tuple(SimpleNamespace(object_part=name) for name in names),
        ),
    )
    scene.validate_tracking_object_structure(bundle)
    bundle.target_object.q = np.zeros((2, joint_count + 1))
    with pytest.raises(ValueError, match="coordinates must match"):
        scene.validate_tracking_object_structure(bundle)
