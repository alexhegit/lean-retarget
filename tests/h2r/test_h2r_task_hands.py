"""The task selects the participating hands for the import, the features and the robot."""

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf
from tests.fixtures.h2r import write_task

from leanretarget.artifacts import load_human_demo_artifact, load_postprocessed_human_demo_artifact
from leanretarget.commands.import_h2r import ImportCommand
from leanretarget.commands.postprocess import PostprocessCommand
from leanretarget.h2r.input import h2r_binding, validate_task_robot


@pytest.mark.parametrize("side", ["right", "left"])
def test_single_hand_task_import_features_and_robot_boundary(tmp_path, side):
    other = "left" if side == "right" else "right"
    task = write_task(tmp_path / "task", sides=(side,))
    source = ImportCommand().run(OmegaConf.create({
        "import": {"task": str(task), "fingertip_keypoints": "native"},
        "artifact": {"root": str(tmp_path / "artifacts")},
    })).artifacts[0]
    imported = load_human_demo_artifact(source)
    assert set(imported.demo.hands) == set(imported.demo.hand_surfaces) == {side}
    assert h2r_binding(imported.demo)["hand_sides"] == [side]
    config = OmegaConf.create({
        "command": "postprocess",
        "artifact_input": {"path": str(source)},
        "artifact": {"root": str(tmp_path / "artifacts")},
        "postprocess": {
            "candidate_count_per_part": 16, "tracking_count": 2, "contacts": {"enabled": False},
        },
    })
    path = PostprocessCommand().run(config).artifacts[0]
    processed = load_postprocessed_human_demo_artifact(path).postprocessed
    assert set(processed.demo.hands) == set(processed.demo.hand_surfaces) == {side}
    assert set(processed.fixed_object_point_profiles) == {"box"}
    assert processed.object_physics["box"] == imported.demo.objects["box"].physical_properties
    robot = SimpleNamespace(components={f"{side}_hand": SimpleNamespace(hand_side=side)})
    reference = SimpleNamespace(components={f"{side}_hand": object()})
    validate_task_robot(processed.demo, robot, reference)
    with pytest.raises(ValueError, match="complete task robot"):
        validate_task_robot(processed.demo, robot, SimpleNamespace(components={}))
    # A robot may carry a hand the task does not use; the reference must still cover it.
    robot.components[f"{other}_hand"] = SimpleNamespace(hand_side=other)
    validate_task_robot(processed.demo, robot)
    with pytest.raises(ValueError, match="complete task robot"):
        validate_task_robot(processed.demo, robot, reference)
    del robot.components[f"{side}_hand"]
    with pytest.raises(ValueError, match="must include the task hands"):
        validate_task_robot(processed.demo, robot)
    config.postprocess.hand_sides = ["left", "right"]
    with pytest.raises(ValueError, match="must match the h2r task hands"):
        PostprocessCommand().run(config)
