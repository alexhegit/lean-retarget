"""Focused checks for the reference on the task clock."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import leanretarget.physics_retarget.tracking.reference as reference


def test_task_clock_uses_configured_frequency_and_exact_endpoints() -> None:
    """Verify the task length comes from timestamps and configured frequency."""
    source = np.arange(9, dtype=np.float64) / 8.0
    resolved, timestamps = reference.build_task_timestamps(source, reference.SourceWindow(), 3.0)

    assert resolved.frame_count == 9
    np.testing.assert_allclose(timestamps, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])


def test_task_clock_resolves_non_grid_timestamp_windows() -> None:
    """Verify timestamp bounds select reference states without index semantics."""
    source = np.arange(6, dtype=np.float64) / 10.0
    resolved, timestamps = reference.build_task_timestamps(
        source,
        reference.SourceWindow(start_s=0.11, end_s=0.41),
        4.0,
    )

    assert resolved.start_index == 2
    assert resolved.stop_index == 5
    np.testing.assert_allclose(timestamps, [0.2, 0.4])


def test_reference_velocity_helpers_preserve_dynamic_dimensions() -> None:
    """Verify named joint and pose velocities derive from input dimensions."""
    timestamps = np.asarray([0.0, 0.5], dtype=np.float64)
    joints = np.asarray([[0.0, 1.0, 2.0], [1.0, 2.0, 4.0]])
    poses = np.asarray(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 2**-0.5, 0.0, 0.0, 2**-0.5],
        ]
    )

    joint_velocity = reference._timestamp_derivative(joints, timestamps)
    twist = reference._pose_twist(poses, timestamps)

    assert joint_velocity.shape == joints.shape
    np.testing.assert_allclose(joint_velocity[0], 0.0)
    np.testing.assert_allclose(joint_velocity[1], [2.0, 2.0, 4.0])
    np.testing.assert_allclose(twist[0], 0.0)
    np.testing.assert_allclose(twist[1, :3], [2.0, 0.0, 0.0])
    np.testing.assert_allclose(twist[1, 3:], [0.0, 0.0, np.pi])


def test_target_object_lineage_requires_the_same_objects_in_every_input() -> None:
    """Object ids are arbitrary, but a missing or mismatched one fails before resampling."""
    cup, bottle = {"cup_42": None}, {"bottle": None}
    assert reference._resolve_target_object_instance_ids(cup, cup, cup, cup) == ("cup_42",)
    for sources in ((cup, cup, bottle, cup), ({}, {}, {}, {})):
        with pytest.raises(ValueError, match="identical nonempty object sets"):
            reference._resolve_target_object_instance_ids(*sources)


@pytest.mark.parametrize("current,match", [
    ({"right": {"x": "m"}, "left": {"b": "rad"}}, "joints differ from the named reference"),
    ({"right": {"x": "m", "a": "rad"}, "left": {"a": "rad", "b": "rad"}}, "multiple components"),
    ({"right": {"x": "rad", "a": "rad"}, "left": {"b": "rad"}}, "joint units differ"),
])
def test_reference_to_scene_contract_rejects_joint_and_unit_mismatches(tmp_path, current, match):
    """The robot's MJCF must have the joints and units that the reference names."""
    model = tmp_path / "robot.xml"
    model.write_text(
        '<mujoco><worldbody><body name="link"><joint name="x" type="slide"/><joint name="a"/>'
        '<joint name="b"/></body></worldbody></mujoco>'
    )
    scene = SimpleNamespace(model_path=model, semantics={
        "joint_names": ["x", "a", "b"],
        "rl_wrist_pose": {side: {"tracking_body": "link"} for side in ("right", "left")},
    })

    def components(joints):
        return {
            name: SimpleNamespace(joint_names=tuple(units), joint_units=tuple(units.values()))
            for name, units in joints.items()
        }

    expected = components({"right": {"x": "m", "a": "rad"}, "left": {"b": "rad"}})
    assert reference._validate_reference_to_scene_contract(
        reference_components=expected, current_components=expected, scene_representation=scene,
    ) == ("x", "a", "b")
    with pytest.raises(ValueError, match=match):
        reference._validate_reference_to_scene_contract(
            reference_components=expected, current_components=components(current),
            scene_representation=scene,
        )
