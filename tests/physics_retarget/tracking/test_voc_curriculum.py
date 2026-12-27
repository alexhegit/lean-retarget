"""FlashCHORD-style VOC curriculum: option resolution and the scaled assistance wrench."""

import copy
from types import SimpleNamespace

import pytest
import torch

from leanretarget.physics_retarget.rl_tracking import RLTracking
from leanretarget.physics_retarget.tracking.terms.object_recovery import (
    ObjectRecovery,
    voc_schedule_scale,
)
from tests.fixtures.rl_tracking_config import resolved_options

_SETTINGS = resolved_options()


def settings(**curriculum) -> dict:
    """The composed options with the curriculum on and some of its settings replaced."""
    value = copy.deepcopy(_SETTINGS)
    value["curriculum"]["voc"].update(enabled=True, **curriculum)
    return value


def reset_hold(*, enabled=True, finger_opening=False) -> dict:
    return {"enabled": enabled, "duration_s": 0.5,
            "finger_opening": {"enabled": finger_opening, "openness": 0.6}}


def critic_terms(method):
    return method.robot_profile["observation"]["critic_privileged_terms"]


def test_disabled_curriculum_leaves_the_recipe_unchanged():
    value = settings()
    value["curriculum"]["voc"]["enabled"] = False
    method = RLTracking.from_mapping(value)
    del value["curriculum"]  # as saved before the curriculum existed
    saved = RLTracking.from_mapping(value)
    assert method.collector["voc_curriculum"] is None
    assert "voc_scale" not in critic_terms(method)
    assert (saved.collector, saved.lifecycle) == (method.collector, method.lifecycle)


def test_schedule_fractions_follow_the_iteration_budget():
    value = settings(schedule=[[0.0, 1.0], [0.08, 0.75], [0.5, 0.0]])
    for budget, starts in ((20000, [0, 1600, 10000]), (10000, [0, 800, 5000])):
        value["training"]["max_iterations"] = budget
        method = RLTracking.from_mapping(value)
        schedule = method.collector["voc_curriculum"]["schedule"]
        assert schedule == [[start, scale] for start, scale in zip(starts, (1.0, 0.75, 0.0))]
    assert method.collector["reset_stabilization"] is None
    assert method.lifecycle["recovery_observation"] is None
    for iteration, expected in (
        (-1, (0, 1.0)), (799, (0, 1.0)), (800, (1, 0.75)), (4999, (1, 0.75)), (10000, (2, 0.0)),
    ):
        assert voc_schedule_scale(schedule, iteration) == expected


def test_critic_observation_switch():
    assert critic_terms(RLTracking.from_mapping(settings()))[-1] == "voc_scale"
    off = RLTracking.from_mapping(settings(critic_observation=False))
    assert "voc_scale" not in critic_terms(off)
    value = settings()
    value["task"]["observation"]["critic_privileged_terms"] = ["voc_scale"]
    assert critic_terms(RLTracking.from_mapping(value)) == ["voc_scale"]


def test_reset_hold_reuses_frozen_stabilization_with_the_curriculum_gains():
    method = RLTracking.from_mapping(settings(reset_hold=reset_hold(finger_opening=True)))
    hold = method.collector["reset_stabilization"]
    assert hold["mode"] == "frozen_reference"
    assert hold["duration_s"] == 0.5
    assert hold["disable_object_tracking_reward"] is False
    assert hold["voc"] == method.collector["voc_curriculum"]["voc"]
    assert method.collector["voc_curriculum"]["finger_openness"] == 0.6
    assert method.lifecycle["recovery_observation"] == "recovery_remaining"


@pytest.mark.parametrize("curriculum,match", [
    ({"schedule": [[0.1, 1.0], [0.5, 0.0]]}, "start at 0.0"),
    ({"schedule": [[0.0, 1.0], [0.5, 0.5], [0.4, 0.0]]}, "strictly increase"),
    ({"schedule": [[0.0, 1.0], [0.5, 0.5], [0.500001, 0.0]]}, "collide"),
    ({"reset_hold": reset_hold(enabled=False, finger_opening=True)}, "requires reset_hold"),
])
def test_invalid_curriculum_options_are_rejected(curriculum, match):
    with pytest.raises(ValueError, match=match):
        RLTracking.from_mapping(settings(**curriculum))


def test_curriculum_excludes_the_other_reset_assistance():
    value = settings()
    value["reset"]["state_initialization"]["stabilization"]["enabled"] = True
    with pytest.raises(ValueError, match="stabilization.enabled=false"):
        RLTracking.from_mapping(value)


BOX = """
<mujoco>
  <worldbody>
    <body name="box" pos="0 0 0">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" mass="2"/>
    </body>
  </worldbody>
</mujoco>
"""


def recovery(max_force_n=None, batch=3):
    import mujoco

    model = mujoco.MjModel.from_xml_string(BOX)
    body = model.body("box").id
    randomization = SimpleNamespace(
        _object_model={
            "body_mass": torch.full((batch, 1), float(model.body_mass[body])),
            "body_inertia": torch.as_tensor(
                model.body_inertia[[body]], dtype=torch.float32,
            ).expand(batch, 1, 3).clone(),
            "body_ipos": torch.zeros(batch, 1, 3),
        },
        _object_iquat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    )
    gains = {"kp_pos": 400.0, "kd_pos": 40.0, "kp_rot": 400.0, "kd_rot": 40.0,
             "max_force_n": max_force_n, "max_torque_nm": None}
    controller = ObjectRecovery(
        {"voc": gains}, randomization, [body], [body], model,
        SimpleNamespace(object_joint_names=()),
    )
    return controller, batch


def wrench(controller, batch, scale, **kwargs):
    pose = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).expand(batch, 1, 7)
    target = pose.clone()
    target[..., 0] = 0.01
    return controller.wrench(
        pose, torch.zeros(batch, 1, 6), (pose[..., :3], pose[..., 3:]),
        torch.zeros(batch, 0), torch.as_tensor(scale), frames=torch.zeros(batch, dtype=torch.long),
        target_pose=target, target_twist=torch.zeros(batch, 1, 6), **kwargs,
    )


def test_scale_multiplies_the_wrench_before_the_limits():
    controller, batch = recovery()
    result = wrench(controller, batch, [0.0, 1.0, 0.5])
    full = torch.tensor([2.0 * 400.0 * 0.01, 0.0, 2.0 * 9.81])
    torch.testing.assert_close(result[0, 0], torch.zeros(6))
    torch.testing.assert_close(result[1, 0, :3], full, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(result[2, 0, :3], 0.5 * full, atol=1e-4, rtol=1e-5)
    # A boolean mask is the special case of scales 0 and 1.
    torch.testing.assert_close(
        wrench(controller, batch, [False, True, False])[1], result[1],
    )

    clamped, batch = recovery(max_force_n=15.0)
    result = wrench(clamped, batch, [0.0, 1.0, 0.5])
    assert float(result[1, 0, 2]) == pytest.approx(15.0)  # 19.6 N clamped
    assert float(result[2, 0, 2]) == pytest.approx(9.81, rel=1e-5)  # scaled first, unclamped
    assert clamped.log["Recovery/force_saturation_fraction"] == pytest.approx(1 / 6)


def test_frozen_rows_track_the_stored_reset_pose_at_rest():
    controller, batch = recovery()
    stored = torch.tensor([0.0, 0.02, 0.0, 1.0, 0.0, 0.0, 0.0]).expand(batch, 1, 7)
    controller.reset(torch.arange(batch), stored, torch.zeros(batch, dtype=torch.long))
    frozen = torch.tensor([True, False, False])
    result = wrench(controller, batch, [1.0, 1.0, 1.0], frozen=frozen)
    torch.testing.assert_close(
        result[0, 0, :2], torch.tensor([0.0, 2.0 * 400.0 * 0.02]), atol=1e-4, rtol=1e-5,
    )
    torch.testing.assert_close(
        result[1, 0, :2], torch.tensor([2.0 * 400.0 * 0.01, 0.0]), atol=1e-4, rtol=1e-5,
    )
