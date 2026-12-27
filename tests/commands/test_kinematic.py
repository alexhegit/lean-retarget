"""Tests for the kinematic command around the method and the robot that it selects."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import leanretarget.commands.kinematic as command_module
from leanretarget.commands.kinematic import KinematicCommand
from leanretarget.h2r.input import BINDING_FORMAT
from leanretarget.kinematic_retarget import KinematicRetargeterRequirements

RIGHT_HAND = {"right_hand": SimpleNamespace(hand_side="right")}


@dataclass(frozen=True)
class _Provenance:
    retargeter: str = "test_ik"
    configuration: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Reference:
    provenance: _Provenance = _Provenance()
    schema_version: str = ""
    reference_id: str = "reference"
    robot_id: str = "robot"
    components: dict = field(default_factory=lambda: RIGHT_HAND)


def _run(tmp_path: Path, monkeypatch, postprocessor: str) -> dict:
    """Run the command on a right-hand task and return what its parts received."""
    source = tmp_path / "artifacts/postprocessed"
    source.mkdir(parents=True)
    (source / "manifest.json").write_text(json.dumps({"artifact_fingerprint": "source"}))
    binding = {
        "format": BINDING_FORMAT, "task_path": "/suite/tasks/case", "robot_id": "robot-id",
        "hand_sides": ["right"],
    }
    loaded = SimpleNamespace(
        path=source, object_assets={"box": object()}, object_collision_resources={},
        postprocessed=SimpleNamespace(
            postprocessed_demo_id="demo", provenance=SimpleNamespace(postprocessor=postprocessor),
            demo=SimpleNamespace(
                provenance=SimpleNamespace(configuration={"h2r": binding}),
                keypoint_schema="schema",
                hands={"right": SimpleNamespace(keypoints=SimpleNamespace(shape=(3, 21, 3)))},
            ),
        ),
    )
    seen: dict = {}
    method = SimpleNamespace(
        name="test_ik",
        requirements=KinematicRetargeterRequirements(
            hand_keypoint_schema="schema", minimum_landmark_count=21,
            requires_collision_geometry=False,
        ),
        retarget=lambda request: seen.update(request=request) or _Reference(),
    )
    robot = SimpleNamespace(robot_id="robot", components=RIGHT_HAND, source={"mode": "h2r"})
    for name, value in {
        "load_postprocessed_human_demo_artifact": lambda path: loaded,
        "bootstrap_kinematic_registry": lambda: SimpleNamespace(
            create=lambda name, options: seen.update(method=(name, options)) or method),
        "bootstrap_robot_registry": lambda: SimpleNamespace(
            create=lambda name, settings: seen.update(robot=(name, settings)) or robot),
        "RobotKinematicReferenceArtifactWriter": lambda root: SimpleNamespace(
            write=lambda reference, path: seen.update(written=(reference, path)) or root / "out"),
    }.items():
        monkeypatch.setattr(command_module, name, value)
    KinematicCommand().run(OmegaConf.create({
        "command": "kinematic", "seed": 7,
        "artifact_input": {"path": str(source)}, "artifact": {"root": str(tmp_path / "artifacts")},
        "kinematic": {"method": {"name": "test_ik", "target_fps": 90}},
        "robot": {"name": "robot", "contact_mapping": {"robot": "${..name}", "components": {}}},
    }))
    return {**seen, "loaded": loaded}


def test_the_robot_comes_from_the_task_of_the_demo(tmp_path: Path, monkeypatch) -> None:
    seen = _run(tmp_path, monkeypatch, "human_features")
    assert seen["method"] == ("test_ik", {"target_fps": 90})
    # The robot package is not a separate input, and the contact mapping belongs to training.
    assert seen["robot"] == ("robot", {
        "name": "robot", "source": {"task": "/suite/tasks/case", "robot_id": "robot-id"},
    })
    request, (reference, source) = seen["request"], seen["written"]
    assert request.seed == 7 and request.source_artifact_fingerprint == "source"
    assert request.object_assets is seen["loaded"].object_assets
    assert source == seen["loaded"].path
    assert reference.provenance.configuration["robot_asset_source"] == {"mode": "h2r"}


def test_an_older_import_without_postprocessing_is_rejected(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="was not postprocessed"):
        _run(tmp_path, monkeypatch, "h2r_import")
