"""Imported collision resource storage and corruption detection."""

import numpy as np
import pytest

from leanretarget.artifacts import (
    ObjectCollisionResourceArtifactWriter,
    load_object_collision_resource_artifact,
)
from leanretarget.h2r.input import (
    import_human_demo,
    import_object_resources,
    load_task,
)
from tests.fixtures.h2r import h2r_task as h2r_task


def test_imported_resource_round_trip_and_corruption(h2r_task, tmp_path):
    task = load_task(h2r_task)
    demo, assets = import_human_demo(task)
    resources = import_object_resources(task.demo, assets)
    resource = resources["box"].resource
    output = ObjectCollisionResourceArtifactWriter(tmp_path / "store").write(
        resource, demo.dataset_id
    )
    loaded = load_object_collision_resource_artifact(output).resource
    assert loaded.resource_fingerprint == resource.resource_fingerprint
    for actual, expected in zip(loaded.pieces, resource.pieces):
        np.testing.assert_array_equal(actual.mesh.vertices, expected.mesh.vertices)
    mesh = next((output / "meshes").rglob("*.obj"))
    mesh.write_text(mesh.read_text() + "# changed\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_object_collision_resource_artifact(output)
