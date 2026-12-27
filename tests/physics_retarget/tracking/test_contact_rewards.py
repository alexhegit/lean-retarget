"""Contact rewards: sensor order, scores and their weights."""

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from leanretarget.physics_retarget.tracking.task_spec import _bool_array
from leanretarget.physics_retarget.tracking.terms.contacts import (
    ContactEventScorer,
    ContactScores,
    ContactSensorBinding,
    append_contact_sensors,
)
from leanretarget.physics_retarget.tracking.terms.reward import (
    reward_extensions_from_mapping,
)
from leanretarget.physics_retarget.tracking.terms.tensor_reward import compute_tracking_reward
from leanretarget.scene.contacts.rewards import contact_rewards
from tests.reference.contact_events import read_contact_events


def test_sensor_indices_follow_reference_names_not_mapping_order():
    mapping = {
        "components": {
            side: {
                "hand_side": side,
                "groups": {
                    group: {"robot_links": [f"{side}_{group}"]} for group in ("index", "thumb")
                },
            }
            for side in ("left", "right")
        }
    }
    hands, groups, parts = ("right", "left"), ("thumb", "index"), ("top", "bottom")
    root = ET.Element("mujoco")
    bindings = append_contact_sensors(
        root,
        mapping=mapping,
        hand_sides=hands,
        group_names=groups,
        part_names=parts,
        part_bodies={"bottom": "object_bottom", "top": "object_top"},
    )
    assert len(bindings) == 8
    for binding, sensor in zip(bindings, root.find("sensor"), strict=True):
        assert sensor.get("body1") == f"{hands[binding.hand]}_{groups[binding.group]}"
        assert sensor.get("body2") == f"object_{parts[binding.part]}"


@pytest.mark.parametrize("active", ["contact_event", "contact_distance"])
def test_contact_terms_gate_scoring_and_density_independently(active, native_reward_weights):
    state = {"contact": np.ones((1, 1, 1, 1), bool), "valid": np.ones((1, 1, 1, 1), bool)}
    if active == "contact_distance":
        state["point_local"] = np.zeros((1, 1, 1, 1, 3))
    event, distance, _ = contact_rewards(
        state,
        state,
        np.array([0]),
        0.03,
        include_event=active == "contact_event",
        include_distance=active == "contact_distance",
    )
    assert event[0] == (active == "contact_event")
    assert distance[0] == (active == "contact_distance")
    inputs = dict(
        keypoint_residuals=np.zeros((1, 1, 3)),
        object_joint_error_rad=np.zeros((1, 1)),
        object_orientation_error_rad=np.zeros((1, 2)),
        object_linear_velocity_error=np.zeros((1, 3)),
        object_angular_velocity_error=np.zeros((1, 3)),
        raw_action=np.zeros((1, 2)),
        failed=np.zeros(1, bool),
    )
    inputs = {name: torch.as_tensor(value) for name, value in inputs.items()}
    inputs["weights"] = native_reward_weights
    baseline = compute_tracking_reward(**inputs)
    result = compute_tracking_reward(
        **inputs,
        reward_extensions=reward_extensions_from_mapping(
            {"contact": {active.removeprefix("contact_"): {"weight": 0.2}}}
        ),
        **{f"{active}_score": torch.ones(1)},
    )
    np.testing.assert_allclose(result.total - baseline.total, 0.2)
    other = {"contact_event": "contact_distance", "contact_distance": "contact_event"}[active]
    assert getattr(result, active)[0] == 1 and getattr(result, other) is None


def test_contact_masks_reject_numeric_labels():
    assert _bool_array({"mask": np.array([False, True])}, "mask").dtype == np.bool_
    with pytest.raises(ValueError, match="boolean dtype"):
        _bool_array({"mask": np.array([0.0, 1.0])}, "mask")


def test_tensor_event_matches_numpy_with_duplicate_links_parts_and_invalid_targets():
    rng = np.random.default_rng(7)
    shape = (4, 2, 2, 3)
    bindings = tuple(
        ContactSensorBinding(f"sensor_{i}", hand, part, group)
        for i, (hand, part, group) in enumerate(
            [(0, 0, 1), (0, 0, 1), (0, 1, 1), (1, 0, 2), (1, 1, 0)]
        )
    )
    columns = {b.name: 2 + 4 * i for i, b in enumerate(bindings)}
    data = torch.zeros((shape[0], 2 + 4 * len(bindings)))
    # Published sensor values alias one packet, as the task reader's values do.
    reader = SimpleNamespace(
        device=torch.device("cpu"),
        values={b.name: data[:, columns[b.name]:columns[b.name] + 4] for b in bindings},
    )
    reference = {
        "contact": rng.random((7, *shape[1:])) > 0.4,
        "valid": rng.random((7, *shape[1:])) > 0.3,
    }
    scorer = ContactEventScorer(reader, bindings, reference, shape[0])
    indices = torch.tensor([6, 0, 3, 2])
    # Mutating the same storage checks live views and clearing reused group counts.
    for values in (rng.integers(0, 3, size=data.shape), np.zeros(data.shape)):
        data.copy_(torch.as_tensor(values))
        expected_state = read_contact_events(reader.values, bindings, shape)
        active = scorer.read()
        np.testing.assert_array_equal(active.numpy(), expected_state["contact"])
        expected_score = contact_rewards(
            expected_state, reference, indices.numpy(), 0.03, include_distance=False
        )[0]
        torch.testing.assert_close(
            scorer.score(active, indices), torch.tensor(expected_score, dtype=torch.float32),
            rtol=0, atol=1e-7,
        )


@pytest.mark.parametrize("event_weight", [0.0, 1.0])
def test_contact_scores_read_the_distance_in_part_frames(event_weight):
    bindings = (ContactSensorBinding("a", 0, 0, 0), ContactSensorBinding("b", 0, 1, 1))
    # Part 1 is turned by 90 degrees about z and shifted; the sensors report world points.
    half = 0.5**0.5
    positions = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]).repeat(2, 1, 1)
    quaternions = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [half, 0.0, 0.0, half]]]).repeat(2, 1, 1)
    reader = SimpleNamespace(
        device=torch.device("cpu"), body_pose=lambda names: (positions, quaternions),
        values={"a": torch.tensor([[1.0, 0.01, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
                "b": torch.tensor([[1.0, 1.0, 0.02, 0.0], [1.0, 1.0, 0.02, 0.0]])},
    )
    reference = {
        "part_names": ("base", "lid"), "contact": np.ones((3, 1, 2, 2), dtype=bool),
        "valid": np.ones((3, 1, 2, 2), dtype=bool), "point_local": np.zeros((3, 1, 2, 2, 3)),
    }
    program = SimpleNamespace(
        contact_reference=reference,
        tracking_parts={name: SimpleNamespace(body_name=name) for name in ("base", "lid")},
        reward_extensions=SimpleNamespace(
            contact_event_weight=event_weight, contact_distance_weight=1.0,
            contact_distance_std_m=0.02,
        ),
    )
    numerics = SimpleNamespace(clean=lambda name, value: value)
    timing = {"forward_ms": 0.0}
    event, distance = ContactScores(reader, program, bindings, 2)(
        torch.tensor([0, 2]), numerics, timing,
    )
    if event_weight:
        torch.testing.assert_close(event, torch.tensor([1.0, 0.5]))
    else:
        assert event is None
    first, second = np.exp(-0.25), np.exp(-1.0)  # 1 cm and 2 cm at a 2 cm scale.
    torch.testing.assert_close(
        distance, torch.tensor([(first + second) / 2, second], dtype=torch.float32),
    )
    assert timing["total_ms"] > 0
