"""Import and feature-task integration without a dataset runtime."""

import numpy as np
import pytest
from omegaconf import OmegaConf

from leanretarget.artifacts import (
    HumanDemoArtifactWriter,
    load_human_demo_artifact,
    load_postprocessed_human_demo_artifact,
)
from leanretarget.commands.import_h2r import ImportCommand
from leanretarget.commands.postprocess import PostprocessCommand
from tests.fixtures.h2r import h2r_task as h2r_task


def test_import_and_feature_tasks_keep_h2r_reference(h2r_task, tmp_path):
    root = str(tmp_path / "artifacts")
    source = (
        ImportCommand()
        .run(
            OmegaConf.create(
                {
                    "import": {"task": str(h2r_task), "fingertip_keypoints": "native"},
                    "artifact": {"root": root},
                }
            )
        )
        .artifacts[0]
    )
    imported = load_human_demo_artifact(source)
    assert set(imported.object_collision_resources) == {"box"}
    # Feature generation must remain usable after the original task is moved.
    h2r_task.rename(tmp_path / "moved_h2r")
    config = OmegaConf.create(
        {
            "command": "postprocess",
            "artifact_input": {"path": str(source)},
            "artifact": {"root": root},
            "postprocess": {
                "candidate_count_per_part": 16,
                "tracking_count": 2,
                "contacts": {"enabled": False},
            },
        }
    )
    result = PostprocessCommand().run(config)
    loaded = load_postprocessed_human_demo_artifact(result.artifacts[0])
    np.testing.assert_allclose(loaded.postprocessed.demo.timestamps, [0, 1 / 30, 2 / 30])
    assert loaded.postprocessed.source_frame_window is None
    binding = loaded.postprocessed.demo.provenance.configuration["h2r"]
    assert binding["hand_sides"] == ["left", "right"]
    assert loaded.postprocessed.table.size_m == (0.4, 0.6, 0.04)
    assert loaded.postprocessed.object_joint_physics["box"]["top_hinge"].damping == 0.123
    assert loaded.postprocessed.fixed_object_point_profiles["box"].tracking_parts[
        "top"
    ].positions.shape == (2, 3)
    assert loaded.postprocessed.contact_reference is None
    physics = imported.demo.objects["box"].physical_properties
    assert loaded.postprocessed.object_physics == {"box": physics}
    assert loaded.postprocessed.table == imported.demo.support_geometries[0]
    assert loaded.source_path == source
    pieces = imported.object_collision_resources["box"].pieces
    assert len(loaded.object_collision_resources["box"].pieces) == len(pieces)
    # Only an import can be postprocessed, and it must know the collision shapes.
    config.artifact_input.path = str(result.artifacts[0])
    with pytest.raises(ValueError, match="is not the result of leanretarget import"):
        PostprocessCommand().run(config)
    bare = HumanDemoArtifactWriter(tmp_path / "bare").write(imported.demo, imported.object_assets)
    config.artifact_input.path = str(bare)
    with pytest.raises(ValueError, match="no collision shapes; run leanretarget import again"):
        PostprocessCommand().run(config)
