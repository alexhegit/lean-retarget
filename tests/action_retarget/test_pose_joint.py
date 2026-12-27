"""A servo-driven free (pose) joint in the action layout, native rollout and derivatives."""

import shutil

import mujoco
import numpy as np
import pytest

from leanretarget.action_retarget.layout import Layout
from leanretarget.action_retarget.objective import TrackingWeights
from leanretarget.action_retarget.problem import ActionProblem

SERVOS = {
    "wrist": {
        "kp_translation": 300.0,
        "kd_translation": 62.0,
        "kp_rotation": 20.0,
        "kd_rotation": 4.0,
    }
}
XML = """<mujoco>
  <option timestep="0.008333333333333333" integrator="implicitfast" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <body name="carriage" pos="0 0 1" gravcomp="1">
      <inertial pos="0 0 0" mass="2" diaginertia=".2 .2 .2"/>
      <joint name="wrist" type="free"/>
      <body name="finger" pos=".05 0 .02" gravcomp="1">
        <inertial pos=".02 .01 0" mass=".1" diaginertia="2e-4 1e-4 1e-4"/>
        <joint name="finger_joint" axis="0 0 1" range="-1 1" damping=".01" armature=".001"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="finger_ctrl" joint="finger_joint" kp="5" dampratio="1" ctrlrange="-1 1"/>
  </actuator>
</mujoco>"""


@pytest.fixture
def scene(tmp_path):
    path = tmp_path / "action_scene.xml"
    path.write_text(XML)
    model = mujoco.MjModel.from_xml_path(str(path))
    count, steps = 24, 4
    qpos0 = model.qpos0.copy()
    qpos0[3:7] = [0.9, 0.1, -0.3, 0.2]
    qpos0[3:7] /= np.linalg.norm(qpos0[3:7])
    layout = Layout(model, SERVOS)
    # A smooth motion of every dof from rest over 0.8 s: up to 6 cm, 0.8 rad and 0.6 rad.
    times = np.arange(count + 1) * steps * model.opt.timestep
    amplitude = np.array([0.03, -0.02, 0.015, 0.25, -0.15, 0.2, 0.3])
    profile = 1 - np.cos(2 * np.pi * times / times[-1])
    reference = layout.integrate(qpos0, profile[:, None] * amplitude)
    velocity = np.zeros((count + 1, model.nv))
    velocity[1:] = layout.difference(reference[1:], reference[:-1]) / np.diff(times)[:, None]
    ranges = np.tile([-np.inf, np.inf], (model.nq, 1))
    ranges[7] = [-1, 1]
    return ActionProblem(
        model=model,
        scene_xml=path,
        timestamps=times,
        reference_q=reference,
        reference_dq=velocity,
        nominal_controls=reference[1:],
        control_substeps=np.full(count, steps),
        component_indices=(np.arange(7),),
        action_names=("wrist", "finger_ctrl"),
        action_units=("pose_wxyz", "rad"),
        action_ranges=ranges,
        part_names=(),
        part_pose=np.zeros((count * steps + 1, 0, 7)),
        action_joint_names=("wrist", "finger_joint"),
        layout=layout,
        joint_position_scales=np.ones(model.nv),
        # The former weights: 1/3 per wrist translation, 0.01 per wrist rotation, 0.02 on the
        # finger.
        tracking_scales=np.sqrt(
            TrackingWeights().joint_position / np.array([1 / 3] * 3 + [0.01] * 3 + [0.02])
        ),
        velocity_scales=np.full(7, np.sqrt(TrackingWeights().joint_velocity / (1e-5 / 7))),
        finger_dofs=np.array([False] * 6 + [True]),
    )


def test_layout_matches_mujoco_position_difference_and_integration(scene):
    model, layout = scene.model, scene.layout
    a, b = scene.reference_q[1], scene.reference_q[4]
    expected = np.empty(model.nv)
    mujoco.mj_differentiatePos(model, expected, 1.0, b, a)
    np.testing.assert_allclose(layout.difference(a, b), expected, atol=1e-12)
    step = np.array([0.1, -0.2, 0.3, 1.0, -2.0, 0.5, 0.4])
    integrated = b.copy()
    mujoco.mj_integratePos(model, integrated, step, 1.0)
    np.testing.assert_allclose(layout.integrate(b, step), integrated, atol=1e-12)
    np.testing.assert_allclose(layout.difference(layout.integrate(b, step), b), step, atol=1e-12)
    # Local coordinates keep scalar values and chart poses at the anchor.
    local = layout.local(a, b)
    assert local[6] == a[7]
    np.testing.assert_allclose(local[:6], expected[:6], atol=1e-12)


@pytest.mark.skipif(shutil.which("g++") is None, reason="native solver requires g++")
def test_native_rollout_replay_and_captured_derivatives(scene):
    from tests.action_retarget.scenes import METHOD

    from leanretarget.action_retarget.api import build_method
    from leanretarget.action_retarget.evaluate import replay
    from leanretarget.action_retarget.world import MujocoWorld

    planner = build_method(METHOD, scene)
    world = MujocoWorld(scene)
    start = world.snapshot()
    nq, nv = scene.model.nq, scene.model.nv

    def tracking(controls):
        rolled = planner.rollout.simulate(scene, world, start, controls)
        states = rolled.states
        error = scene.layout.difference(states[1:, :nq], scene.reference_q[1:])
        return np.abs(error[:, 3:6]).max(), states, rolled.dynamics

    # The inverse seed leads the reference, so the servo lags it far less than with the
    # reference itself as the target.
    lagging, _, _ = tracking(scene.nominal_controls)
    controls = planner.seed.generate(scene, world)
    leading, states, dynamics = tracking(controls)
    assert leading < 0.2 * lagging

    # An independent servo implementation replays the planner's rollout.
    replayed = replay(scene, controls, planner.objective)
    np.testing.assert_allclose(replayed.qpos[1:], states[1:, :nq], atol=1e-9)
    np.testing.assert_allclose(replayed.qvel[1:], states[1:, nq : nq + nv], atol=1e-9)
    assert "arm_rotation_rmse_rad" in replayed.diagnostics

    # Captured frozen-inertia derivatives against tangent finite differences of the rollout.
    block = planner.linearizer.linearize(scene, dynamics).blocks[0]
    a, b = block.a[0], block.b[0]

    def next_state(values, action):
        result = planner.rollout.simulate(scene, world, values, action[None]).states
        return result[1, :nq], result[1, nq : nq + nv]

    q0, v0 = next_state(start, controls[0])
    epsilon = 1e-6
    fd_b = np.empty((2 * nv, nv))
    for i in range(nv):
        action = scene.layout.integrate(controls[0], epsilon * np.eye(nv)[i])
        q, v = next_state(start, action)
        fd_b[:, i] = np.r_[scene.layout.difference(q, q0), v - v0] / epsilon
    fd_a = np.empty((2 * nv, 2 * nv))
    for i in range(2 * nv):
        values = {key: value.copy() for key, value in start.items()}
        if i < nv:
            values["qpos"] = scene.layout.integrate(values["qpos"], epsilon * np.eye(nv)[i])
        else:
            values["qvel"][i - nv] += epsilon
        q, v = next_state(values, controls[0])
        fd_a[:, i] = np.r_[scene.layout.difference(q, q0), v - v0] / epsilon
    # Frozen inertia and the scalar rotation stiffness at a nonzero target lead are first-order
    # approximations; translation and finger columns stay close.
    assert np.abs(b - fd_b).max() < 0.05 * np.abs(fd_b).max()
    assert np.abs(a - fd_a).max() < 0.05 * np.abs(fd_a).max()

    # Exercise the tangent backward sweep and the optimized feedback rollout together.
    world.restore(start)
    result = planner.plan(scene, world)
    verified = replay(scene, result.controls, planner.objective)
    np.testing.assert_allclose(verified.qpos, result.qpos, atol=1e-9)
    assert result.diagnostics["accepted_updates"] > 0
