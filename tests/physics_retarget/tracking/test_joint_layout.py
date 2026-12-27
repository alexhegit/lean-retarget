import mujoco
import numpy as np
import pytest
import torch

from leanretarget.action_retarget.layout import Layout
from leanretarget.physics_retarget.tracking.terms.joint_layout import JointLayout, dof_names

XML = """
<mujoco>
  <worldbody>
    <body name="slider"><joint name="slide" type="slide"/><geom size="0.1"/></body>
    <body name="hand"><freejoint name="wrist"/><geom size="0.1"/>
      <body name="finger"><joint name="hinge"/><geom size="0.05" pos="0.1 0 0"/></body>
    </body>
  </worldbody>
</mujoco>
"""
UNITS = ("m", "pose_wxyz", "rad")
GAINS = {"wrist": dict(kp_translation=1, kd_translation=1, kp_rotation=1, kd_rotation=1)}


def _states(rng, count):
    q = rng.normal(size=(count, 9))
    q[:, 4:8] /= np.linalg.norm(q[:, 4:8], axis=1, keepdims=True)
    return q


def test_operators_match_the_action_layout():
    reference = Layout(mujoco.MjModel.from_xml_string(XML), GAINS)
    layout = JointLayout(UNITS)
    rng = np.random.default_rng(0)
    a, b = _states(rng, 64), _states(rng, 64)
    step = rng.normal(size=(64, 8))
    difference = layout.difference(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    integrated = layout.integrate(torch.from_numpy(a), torch.from_numpy(step)).numpy()
    np.testing.assert_allclose(difference, reference.difference(a, b), atol=1e-12)
    np.testing.assert_allclose(integrated, reference.integrate(a, step), atol=1e-12)
    assert (layout.nq, layout.nv, layout.encoded_width) == (9, 8, 11)
    pose = ("w/x", "w/y", "w/z", "w/rx", "w/ry", "w/rz")
    assert dof_names(("s", "w", "h"), UNITS) == ("s", *pose, "h")


def test_pose_sign_does_not_change_differences_or_observations():
    layout = JointLayout(UNITS)
    rng = np.random.default_rng(1)
    a, b = (torch.from_numpy(_states(rng, 16)) for _ in range(2))
    flipped = a.clone()
    flipped[:, 4:8] *= -1
    torch.testing.assert_close(layout.difference(flipped, b), layout.difference(a, b))
    torch.testing.assert_close(layout.difference(b, flipped), layout.difference(b, a))
    torch.testing.assert_close(layout.encode(flipped), layout.encode(a))
    assert layout.encode(a)[:, [0, 10]].equal(a[:, [0, 8]])


def test_scalar_joints_are_plain_arithmetic():
    layout = JointLayout(("m", "rad"))
    a, b = torch.rand(3, 2), torch.rand(3, 2)
    assert layout.difference(a, b).equal(a - b)
    assert layout.integrate(a, b).equal(a + b)
    assert layout.encode(a) is a


def test_encode_can_defer_the_wrist_quaternion_check():
    """``check=False`` is for captured callers, which own the deferred verdict."""
    layout = JointLayout(UNITS)
    q = torch.from_numpy(_states(np.random.default_rng(2), 16))
    q[3, 4:8] = 0.0
    with pytest.raises(ValueError, match="nonzero norm"):
        layout.encode(q)
    encoded = layout.encode(q, check=False)
    assert torch.isnan(encoded[3, 4:10]).all()
    assert not encoded[torch.arange(16) != 3].isnan().any()
