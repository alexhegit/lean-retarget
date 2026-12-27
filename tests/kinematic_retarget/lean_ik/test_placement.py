"""The scaled joint metric and contact half-space must act in the same joint coordinates."""

import numpy as np
import pytest

from leanretarget.kinematic_retarget.lean_ik.placement import _step_qp


@pytest.mark.parametrize("arm_limit, expected", [(1.0, [0.01, 0.16]), (0.10, [0.07, 0.10])])
def test_contact_correction_prefers_arm_until_joint_limit(arm_limit, expected):
    # A 0.25 torso scale gives a 16:1 motion penalty for two equal Jacobian columns.
    delta = _step_qp(
        np.diag([16.0, 1.0]), np.zeros(2), np.array([-1.0, -1.0]),
        np.array([1.0, arm_limit]), np.array([[1.0, 1.0]]), np.array([0.17]),
    )
    np.testing.assert_allclose(delta, expected, atol=1e-7)
