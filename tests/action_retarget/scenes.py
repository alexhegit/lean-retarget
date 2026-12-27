"""Synthetic two-hand scene for action-retarget tests.

Each hand is one kinematic tree with a six-DOF wrist (three slides, three
hinges) and two hinge fingers, driven by scalar position actuators. The object
is a mocap body. The layout mirrors what ``materialize_action_problem`` produces
so the derived scenes and the native kernels can be exercised without an h2r
task.
"""

from pathlib import Path

import numpy as np

from leanretarget.action_retarget.problem import ActionProblem

SUBSTEPS = 4
TIMESTEP = 0.005
JOINTS_PER_HAND = 8
UNITS_PER_HAND = ("m", "m", "m", "rad", "rad", "rad", "rad", "rad")


def wrist_tracking(component_indices, nv):
    """Tracking scales of six-DOF wrists followed by fingers.

    The scales give the default per-finger weights the former virtual-wrist weights: 1/3 per
    wrist translation, 0.01 per wrist rotation and 0.02 over a hand's fingers in position, and
    1e-5 averaged over all DOFs in velocity.
    """
    from leanretarget.action_retarget.objective import TrackingWeights

    former = np.ones(nv)
    for ids in component_indices:
        former[ids[:3]], former[ids[3:6]], former[ids[6:]] = 1 / 3, 0.01, 0.02 / len(ids[6:])
    scales = np.sqrt(TrackingWeights().joint_position / former)
    velocity = np.full(nv, np.sqrt(TrackingWeights().joint_velocity / (1e-5 / nv)))
    return dict(tracking_scales=scales, velocity_scales=velocity)


def hand_xml(prefix):
    """A wrist body with six DOFs and two one-DOF finger children (MuJoCo allows six per body)."""
    slides = "".join(
        f'<joint name="{prefix}{i}" type="slide" axis="{axis}" range="-0.5 0.5"/>'
        for i, axis in enumerate(("1 0 0", "0 1 0", "0 0 1"))
    )
    hinges = "".join(
        f'<joint name="{prefix}{i}" type="hinge" axis="{axis}" range="-1.5 1.5"/>'
        for i, axis in zip((3, 4, 5), ("1 0 0", "0 1 0", "0 0 1"))
    )
    fingers = "".join(
        f"""<body name="{prefix}finger{i - 6}" pos="{0.02 if i == 6 else -0.02} 0 0">
          <joint name="{prefix}{i}" type="hinge" axis="0 0 1" range="-1.5 1.5"/>
          <geom type="capsule" fromto="0 0 0 0.04 0 0" size="0.01" mass="0.05"/>
        </body>"""
        for i in (6, 7)
    )
    return f"""
    <body name="{prefix}hand" pos="{"-0.2" if prefix == "l" else "0.2"} 0 0.1">
      {slides}{hinges}
      <geom type="sphere" size="0.03" mass="0.5"/>
      {fingers}
    </body>"""


def scene_xml(collision_enabled: bool) -> str:
    contact = "enable" if collision_enabled else "disable"
    actuators = "".join(
        f'<position joint="{side}{i}" kp="60" kv="4" ctrlrange="-1 1"/>'
        for side in "lr"
        for i in range(JOINTS_PER_HAND)
    )
    return f"""<mujoco>
  <option timestep="{TIMESTEP}" gravity="0 0 0" integrator="implicitfast">
    <flag contact="{contact}"/>
  </option>
  <worldbody>{hand_xml("l")}{hand_xml("r")}
    <body name="object" mocap="true" pos="0 0 0.3"><geom type="sphere" size="0.05"/></body>
  </worldbody>
  <actuator>{actuators}</actuator>
</mujoco>"""


def joint_names():
    return tuple(f"{side}{i}" for side in "lr" for i in range(JOINTS_PER_HAND))


def reference(ticks: int, seed: int = 0):
    """Smooth wrist/finger reference and the lagging nominal targets that track it."""
    rng = np.random.default_rng(seed)
    count = JOINTS_PER_HAND * 2
    time = np.arange(ticks + 1) * SUBSTEPS * TIMESTEP
    amplitude = np.where(np.tile([1, 1, 1, 0, 0, 0, 0, 0], 2) == 1, 0.03, 0.25)
    frequency = rng.uniform(0.3, 1.0, count)
    phase = rng.uniform(0, 2 * np.pi, count)
    q = amplitude * np.sin(2 * np.pi * frequency * time[:, None] + phase)
    dq = amplitude * 2 * np.pi * frequency * np.cos(2 * np.pi * frequency * time[:, None] + phase)
    nominal = q[1:] + 0.3 * (q[1:] - q[:-1])
    return q, dq, nominal


def make_problem(directory: Path, ticks: int = 12, *, collision_enabled=False, seed=0):
    """Write the scene and assemble an ActionProblem with its reference."""
    import mujoco

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "action_scene.xml"
    path.write_text(scene_xml(collision_enabled))
    model = mujoco.MjModel.from_xml_path(str(path))
    q, dq, nominal = reference(ticks, seed)
    substeps = ticks * SUBSTEPS + 1
    part_pose = np.zeros((substeps, 1, 7))
    part_pose[:, 0, 0] = 0.01 * np.arange(substeps) * TIMESTEP
    part_pose[:, 0, 3] = 1.0
    components = tuple(np.arange(JOINTS_PER_HAND) + h * JOINTS_PER_HAND for h in range(2))
    fingers = np.zeros(2 * JOINTS_PER_HAND, dtype=bool)
    for ids in components:
        fingers[ids[6:]] = True
    return ActionProblem(
        model=model,
        scene_xml=path,
        timestamps=np.r_[0, np.cumsum([SUBSTEPS * TIMESTEP] * ticks)],
        reference_q=q,
        reference_dq=dq,
        nominal_controls=nominal,
        control_substeps=np.full(ticks, SUBSTEPS),
        component_indices=components,
        action_names=tuple(f"{side}{i}_position" for side in "lr" for i in range(JOINTS_PER_HAND)),
        action_units=UNITS_PER_HAND * 2,
        action_ranges=np.tile([-1.0, 1.0], (JOINTS_PER_HAND * 2, 1)),
        part_names=("object",),
        part_pose=part_pose,
        action_joint_names=joint_names(),
        joint_position_scales=np.full(JOINTS_PER_HAND * 2, 0.1),
        finger_dofs=fingers,
        **wrist_tracking(components, 2 * JOINTS_PER_HAND),
    )


ILQR_OPTIONS = dict(
    iterations=2,
    control_acceleration_weight=2.5e-10,
    regularization=1e-4,
    regularization_retries=6,
    line_search_steps=8,
)
METHOD = {"name": "ilqr", **ILQR_OPTIONS}
