"""Compare native Capsule GPU distances, certificates and rows with Drake."""

import itertools

import numpy as np
import pytest


def _scene(shape, pose):
    drake = pytest.importorskip("pydrake.all")
    builder = drake.DiagramBuilder()
    plant, scene_graph = drake.AddMultibodyPlantSceneGraph(builder, time_step=0.0)
    robot = plant.AddModelInstance("robot")
    inertia = drake.SpatialInertia(1.0, np.zeros(3), drake.UnitInertia.SolidBox(0.04, 0.06, 0.05))
    slider = plant.AddRigidBody("slider", robot, inertia)
    body = plant.AddRigidBody("hand", robot, inertia)
    plant.AddJoint(drake.PrismaticJoint("x", plant.world_frame(), slider.body_frame(), [1, 0, 0]))
    plant.AddJoint(drake.RevoluteJoint("yaw", slider.body_frame(), body.body_frame(), [0, 0, 1]))
    plant.RegisterCollisionGeometry(
        body, drake.RigidTransform(), drake.Box(0.04, 0.06, 0.05), "hand",
        drake.CoulombFriction(0.5, 0.5),
    )
    plant.RegisterCollisionGeometry(
        plant.world_body(), pose, shape, "object", drake.CoulombFriction(0.5, 0.5),
    )
    plant.Finalize()
    diagram = builder.Build()
    context = diagram.CreateDefaultContext()
    plant_context = plant.GetMyMutableContextFromRoot(context)

    def distance(q):
        plant.SetPositions(plant_context, q)
        query = scene_graph.get_query_output_port().Eval(
            scene_graph.GetMyContextFromRoot(context)
        )
        pair, = query.ComputeSignedDistancePairwiseClosestPoints(1.0)
        return pair

    return distance


def _model_arrays(shape, pose):
    """The same slider-yaw hand box and world object in the mesh IK model layout."""
    from leanretarget.kinematic_retarget.lean_ik.gpu.model import assemble_model

    def corners(size):
        return np.array(list(itertools.product([-1, 1], repeat=3))) * np.array(size) / 2

    if hasattr(shape, "radius"):
        obj = ("capsule", shape.radius(), shape.length() / 2)
    else:
        obj = ("convex", corners([shape.width(), shape.depth(), shape.height()]))
    identity, zeros = np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3))
    return assemble_model(
        body_names=["world", "slider", "hand"], parent=[-1, 0, 1], kind=[0, 2, 1],
        qindex=[0, 0, 1], axis=[[0, 0, 0], [1, 0, 0], [0, 0, 1]],
        pre_R=identity, pre_p=zeros, post_R=identity, post_p=zeros,
        nq=2, optimized_indices=np.array([0, 1]),
        geometries=[
            (2, np.eye(3), np.zeros(3), ("convex", corners([0.04, 0.06, 0.05]))),
            (0, pose.rotation().matrix(), pose.translation(), obj),
        ],
        pairs=[[0, 1]], point_body=[2], point_local=[[0.0, 0.0, 0.0]],
    )


@pytest.mark.parametrize("kind", ["side", "end", "rotated", "mesh"])
@pytest.mark.parametrize("mode", ["precise", "screened", "cached"])
def test_capsule_gpu_distance_and_constraints(kind, mode):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Lean IK collision queries")
    wp = pytest.importorskip("warp")
    drake = pytest.importorskip("pydrake.all")
    pytest.importorskip("mujoco_warp")
    from leanretarget.kinematic_retarget.lean_ik.gpu.lazy import LazyRows
    from leanretarget.kinematic_retarget.lean_ik.gpu.model import GpuModel
    from leanretarget.kinematic_retarget.lean_ik.gpu.precision import (
        GpuCachedCertifiedCollision,
        GpuPrecisionCollision,
    )
    from leanretarget.kinematic_retarget.lean_ik.gpu.screen import (
        GpuScreeningCollision,
    )

    shape = drake.Capsule(0.0033, 0.1852)
    pose = drake.RigidTransform([0.0225, 0.008, 0.0])
    if kind == "end":
        pose = drake.RigidTransform([0.0225, 0.008, 0.1196])
    elif kind == "rotated":
        pose = drake.RigidTransform(drake.RollPitchYaw(0.23, 0.41, -0.17), [0.04, 0.035, 0.08])
    elif kind == "mesh":
        shape = drake.Box(0.0066, 0.0066, 0.1918)
    distance = _scene(shape, pose)
    data = _model_arrays(shape, pose)
    # Moving and rotating the hand covers separated, shallow and deep contacts.
    q = np.array([[-0.008, 0.13], [0.0, 0.13], [0.001, 0.13], [0.004, 0.13]])

    def reference(row):
        if kind not in ("side", "end"):
            return distance(row).distance
        # These axis-aligned capsules have an exact segment-to-box reduction.
        # Drake's generic GJK can differ by ~1 um near contact; use the analytic
        # answer for the tighter distance, certificate and derivative checks.
        center = pose.translation() - [row[0], 0.0, 0.0]
        center[2] = 0.0 if kind == "side" else center[2] - 0.0926
        local = drake.RotationMatrix.MakeZRotation(-row[1]).matrix() @ center
        gap = np.abs(local) - [0.02, 0.03, 0.025]
        return np.linalg.norm(np.maximum(gap, 0)) + min(max(gap), 0) - 0.0033

    model = GpuModel(data, len(q), device="cuda:0", geom_soa=True)
    model.q.copy_(torch.as_tensor(q, device=model.device))
    model.forward()
    options = dict(epa_workers=4, precision_workers=4, pair_storage=True)
    if mode == "precise":
        collision = GpuPrecisionCollision(model, refine_threshold=1.0, **options)
    elif mode == "cached":
        collision = GpuCachedCertifiedCollision(model, **options)
    else:
        collision = GpuScreeningCollision(model, **options)
    collision.query()
    collision.check()
    actual = wp.to_torch(collision.distance).cpu().numpy()[:, 0]
    pairs = [distance(row) for row in q]
    expected = np.array([reference(row) for row in q])
    np.testing.assert_allclose(actual, [p.distance for p in pairs], atol=2e-6, rtol=0)
    if kind in ("side", "end"):
        np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)
    # Closest points can be nonunique on flat faces. Check the actual surfaces
    # and separation instead of requiring Drake to select the same points.
    wa = wp.to_torch(collision.witness_a).cpu().numpy()[:, 0]
    wb = wp.to_torch(collision.witness_b).cpu().numpy()[:, 0]
    np.testing.assert_allclose(np.linalg.norm(wa - wb, axis=1), np.abs(actual), atol=2e-7)
    object_points, hand_points = (
        (wa, wb) if data["geom_body"][data["pairs"][0, 0]] == 0 else (wb, wa)
    )
    for row, obj, hand in zip(q, object_points, hand_points):
        local = pose.inverse().multiply(obj)
        if kind != "mesh":
            local[2] -= np.clip(local[2], -0.0926, 0.0926)
            assert abs(np.linalg.norm(local) - 0.0033) < 2e-7
        hand = drake.RotationMatrix.MakeZRotation(-row[1]).matrix() @ (hand - [row[0], 0, 0])
        assert abs(max(np.abs(hand) - [0.02, 0.03, 0.025])) < 2e-7
    derivatives = np.empty_like(q)
    for i, row in enumerate(q):
        for j in range(2):
            delta = np.eye(2)[j] * 1e-6
            derivatives[i, j] = (
                reference(row + delta) - reference(row - delta)
            ) / 2e-6
    pair = torch.zeros((len(q), 1), dtype=torch.int64, device=model.device)
    rows, _ = LazyRows(collision).gather(pair)
    np.testing.assert_allclose(rows.cpu().numpy()[:, 0], derivatives, atol=2e-4, rtol=0)
    bound_tolerance = 1e-9 if kind in ("side", "end") else 2e-6
    if mode == "screened":
        # Far pairs may return a cutoff sentinel; their safety still requires
        # a conservative support bound using the capsule's full radius.
        collision.threshold = 0.001
        collision.query()
        collision.check()
        bounds = wp.to_torch(collision.certificates).cpu().numpy()[:, 0]
        assert np.all(bounds <= expected + bound_tolerance)
    if mode != "precise":
        # Reuse old directions after a motion.
        model.q[:, 0] += 0.0003
        model.forward()
        collision.validate_distances()
        collision.check()
        expected = np.array([reference(row + [0.0003, 0.0]) for row in q])
        bounds = wp.to_torch(collision.certificates).cpu().numpy()[:, 0]
        assert np.all(bounds <= expected + bound_tolerance)
    else:
        bounds = wp.to_torch(collision.certificates).cpu().numpy()[:, 0]
        np.testing.assert_allclose(bounds, actual, atol=1e-8, rtol=0)
