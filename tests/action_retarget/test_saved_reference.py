"""Saved targets survive persistence without becoming controls or rollout states."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from tests.action_retarget.test_stage import action_fixture

from leanretarget.action_retarget.product import reference_arrays
from leanretarget.artifacts.action_retarget import (
    ActionRetargetArtifactWriter,
    load_action_retarget_artifact,
)
from leanretarget.artifacts.robot_kinematic_reference import load_robot_kinematic_reference_artifact


def saved_fixture(root):
    source, product = action_fixture(root)
    loaded = load_robot_kinematic_reference_artifact(source)
    reference = loaded.reference
    instance, obj = next(iter(reference.objects.items()))
    bundle = SimpleNamespace(
        frame_count=3,
        loaded_artifact=loaded,
        object_asset=loaded.source.object_assets[instance],
        query_times=np.linspace(reference.timestamps[0], reference.timestamps[-1], 3),
        mjcf_joint_order=("joint",),
        robot_components={
            "hand": SimpleNamespace(
                joint_names=("joint",),
                joint_units=("rad",),
                q=np.array([[0.0], [1.2], [2.4]]),
                dq=np.array([[0.0], [12.0], [12.0]]),
            ),
        },
        target_object=SimpleNamespace(
            object_instance_id=instance,
            asset_id=obj.asset_id,
            joint_names=obj.joint_names,
            root_pose=np.repeat(obj.root_pose[:1], 3, axis=0),
            root_twist=np.zeros((3, 6)),
            q=np.repeat(obj.q[:1], 3, axis=0),
            dq=np.zeros((3, len(obj.joint_names))),
        ),
    )
    bundle.objects = {
        instance: SimpleNamespace(asset=bundle.object_asset, target=bundle.target_object)
    }
    arrays = {**product.arrays, **reference_arrays(bundle, 3)}
    return source, replace(product, arrays=arrays, schema_version="2"), bundle


def test_saved_reference_roundtrip_and_prefix(tmp_path):
    root = tmp_path / "store"
    source, product, bundle = saved_fixture(root)
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "action_scene.xml").write_text("<mujoco/>")
    path = ActionRetargetArtifactWriter(root).write(product, source, scene_directory=scene)
    assert json.loads((path / "manifest.json").read_text())["artifact_schema_version"] == "2"
    loaded = load_action_retarget_artifact(path)
    for name, expected in product.arrays.items():
        np.testing.assert_array_equal(loaded.product.arrays[name], expected)
    # The terminal target is retained, even though it is outside the control range.
    assert loaded.product.arrays["reference_robot_q"][-1, 0] == 2.4
    assert len(loaded.product.arrays["controls"]) == 2
    assert not any(name.startswith("reference_contact") for name in loaded.product.arrays)
    # Saving target trajectories needs no contact mapping from the kinematic artifact.
    bundle.loaded_artifact = object()
    prefix = reference_arrays(bundle, 2)
    np.testing.assert_array_equal(prefix["reference_robot_q"], [[0.0], [1.2]])
    np.testing.assert_array_equal(prefix["reference_source_timestamps"], bundle.query_times[:2])


@pytest.mark.parametrize("mismatch", ["missing", "coverage", "names", "time", "pose", "source"])
def test_saved_reference_rejects_invalid_targets(tmp_path, mismatch):
    source, product, _ = saved_fixture(tmp_path / "store")
    arrays = {key: value.copy() for key, value in product.arrays.items()}
    if mismatch == "missing":
        arrays.pop("reference_robot_dq")
    elif mismatch == "coverage":
        arrays["reference_object_q"] = arrays["reference_object_q"][:-1]
    elif mismatch == "names":
        arrays["reference_robot_joint_names"] = np.array(["wrong"])
    elif mismatch == "time":
        arrays["reference_source_timestamps"][1] = arrays["reference_source_timestamps"][0]
    elif mismatch == "pose":
        arrays["reference_object_root_pose"][:, 3:] = 0
    else:
        arrays["reference_source_timestamps"] += 100
    with pytest.raises(ValueError, match="reference"):
        invalid = replace(product, arrays=arrays)
        loaded = load_robot_kinematic_reference_artifact(source)
        invalid.validate_source(loaded.reference, product.source_artifact_fingerprint)
