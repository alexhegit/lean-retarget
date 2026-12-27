"""An optimized free body steps from its base pose by a translation and a rotation vector."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def _model(torch, batch):
    from leanretarget.kinematic_retarget.lean_ik.gpu.model import (
        GpuModel,
        assemble_model,
    )

    # world -> free hand (base q0..6, steps q7..12) -> hinge finger (q13); one point on each body.
    exported = assemble_model(
        body_names=["world", "hand", "finger"],
        parent=[-1, 0, 1],
        kind=[0, 3, 1],
        qindex=[0, 0, 13],
        axis=[np.zeros(3), np.zeros(3), np.array([0.0, 1.0, 0.0])],
        pre_R=[np.eye(3)] * 3,
        pre_p=[np.zeros(3), np.zeros(3), np.array([0.05, 0.02, 0.1])],
        post_R=[np.eye(3)] * 3,
        post_p=[np.zeros(3)] * 3,
        nq=14,
        optimized_indices=np.array([13, 7, 8, 9, 10, 11, 12]),
        geometries=[],
        pairs=[],
        point_body=[1, 2],
        point_local=[[0.03, -0.01, 0.02], [0.0, 0.01, 0.04]],
        free_steps={1: 7},
    )
    return exported, GpuModel(exported, batch, device="cuda:0")


def _points(model, torch, q):
    model.q.copy_(torch.as_tensor(q, device=model.device))
    model.forward(tracking_jacobians=True, geometry=False)
    return model.points.cpu().numpy(), model.J.cpu().numpy()


@pytest.mark.parametrize("step", [np.zeros(6), [0.02, -0.01, 0.03, 0.7, -0.4, 1.1]])
def test_free_body_steps_and_their_jacobian(step):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the Lean IK model")
    pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    exported, model = _model(torch, 1)
    assert exported["column_kind"].tolist() == [1, 2, 2, 2, 1, 1, 1]
    base = Rotation.from_rotvec([0.3, -0.8, 0.5])
    q = np.zeros((1, 14))
    q[0, :4] = base.as_quat(scalar_first=True)
    q[0, 4:7] = [0.2, -0.1, 0.4]
    q[0, 7:13] = step
    q[0, 13] = 0.6
    points, jacobian = _points(model, torch, q)

    # The pose is the base moved by the world translation and turned by Exp(r) in its own frame.
    rotation = base * Rotation.from_rotvec(q[0, 10:13])
    origin = q[0, 4:7] + q[0, 7:10]
    finger = rotation * Rotation.from_rotvec([0.0, 0.6, 0.0])
    expected = [
        origin + rotation.apply([0.03, -0.01, 0.02]),
        origin + rotation.apply([0.05, 0.02, 0.1]) + finger.apply([0.0, 0.01, 0.04]),
    ]
    np.testing.assert_allclose(points[0], expected, atol=1e-12)

    numeric = np.empty_like(jacobian[0])
    for column, index in enumerate(exported["optimized_indices"]):
        ahead, behind = q.copy(), q.copy()
        ahead[0, index] += 1e-6
        behind[0, index] -= 1e-6
        change = _points(model, torch, ahead)[0] - _points(model, torch, behind)[0]
        numeric[:, :, column] = change[0] / 2e-6
    np.testing.assert_allclose(jacobian[0], numeric, atol=1e-8)


def test_free_steps_fold_into_the_base_and_measure_displacements():
    torch = pytest.importorskip("torch")
    from leanretarget.kinematic_retarget.lean_ik.gpu.free_steps import FreeSteps

    # One free body: base positions 0..6 (wxyz, xyz), steps in optimized columns 1..6.
    exported = dict(
        stepindex=np.array([-1, 7]), qindex=np.array([0, 0]), optindex=np.array([-1, 1])
    )
    steps = FreeSteps(exported, "cpu")
    base = Rotation.from_rotvec([0.4, -0.2, 0.9])
    locked = torch.zeros(2, 13, dtype=torch.float64)
    locked[:, :4] = torch.as_tensor(base.as_quat(scalar_first=True))
    locked[:, 4:7] = torch.tensor([0.3, 0.1, -0.2], dtype=torch.float64)
    x = torch.zeros(2, 7, dtype=torch.float64)
    x[1, 1:] = torch.tensor([0.05, -0.02, 0.01, 0.6, 0.1, -0.3], dtype=torch.float64)

    # The motion from the unstepped pose to the stepped one is the step itself.
    moved = steps.replace(torch.zeros(7, dtype=torch.float64), locked[1], x[1], locked[0], x[0])
    np.testing.assert_allclose(moved.numpy(), x[1].numpy(), atol=1e-12)

    steps.fold(locked, x)
    assert not x.any()
    turned = base * Rotation.from_rotvec([0.6, 0.1, -0.3])
    np.testing.assert_allclose(locked[1, :4].numpy(), turned.as_quat(scalar_first=True), atol=1e-12)
    np.testing.assert_allclose(locked[1, 4:7].numpy(), [0.35, 0.08, -0.19], atol=1e-12)
    unmoved = [*base.as_quat(scalar_first=True), 0.3, 0.1, -0.2]
    np.testing.assert_allclose(locked[0, :7].numpy(), unmoved)


def test_pose_joint_velocity_is_the_free_joint_twist():
    from leanretarget.kinematic_retarget.lean_ik.inputs import timestamp_derivative

    # A body turning at 0.5 rad/s about its own z axis while moving at 0.2 m/s along world x.
    time = np.array([0.0, 0.1, 0.2])
    start = Rotation.from_rotvec([0.3, 0.0, 0.0])
    rotation = start * Rotation.from_rotvec(np.outer(0.5 * time, [0.0, 0.0, 1.0]))
    q = np.column_stack([
        0.2 * time, np.zeros(3), np.zeros(3), rotation.as_quat(scalar_first=True), 2.0 * time,
    ])
    dq = timestamp_derivative(q, time, ("pose_wxyz", "rad"))
    assert dq.shape == (3, 7)
    np.testing.assert_allclose(dq, np.tile([0.2, 0, 0, 0, 0, 0.5, 2.0], (3, 1)), atol=1e-12)
