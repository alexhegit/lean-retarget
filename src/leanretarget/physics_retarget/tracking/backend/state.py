"""Task views over UniLab's scene read plan and reset-row writes for TRACKING."""

from contextlib import contextmanager

import torch
from unilab.base.entity import SceneTensorReadSpec
from unilab.base.reset_selection import is_reset_selection

from leanretarget.physics_retarget.tracking.backend.numerics import physics_fallbacks


def merge_rows_(tensor: torch.Tensor, rows, value) -> torch.Tensor:
    """Write ``value`` into the reset rows of ``tensor``, in place.

    ``rows`` is either int64 environment ids, with one ``value`` row per id, or
    UniLab's fixed-shape ``ResetSelection``, with a full-width ``value`` that
    merges through the selection mask. The masked form has a fixed shape and
    reads nothing on the host, so it runs inside a captured reset.
    """
    if is_reset_selection(rows):
        tensor.copy_(torch.where(rows.row_mask(tensor.ndim), value, tensor))
    else:
        tensor[rows] = value
    return tensor


def root_state_valid(root_state: torch.Tensor) -> torch.Tensor:
    """0-d verdict of UniLab's root payload rule: finite, with unit quaternions."""
    norm = torch.linalg.vector_norm(root_state[:, 3:7], dim=-1)
    return torch.isfinite(root_state).all() & torch.isclose(
        norm, torch.ones_like(norm), rtol=1e-5, atol=1e-6,
    ).all()


def tracking_body_names(program):
    """Use one ordered tracking selection for scene injection and packed state reads."""
    return tuple(dict.fromkeys((
        *program.object_root_bodies,
        *program.wrist_body_names,
        *program.fingertip_bodies,
        *(part.body_name for part in program.tracking_parts.values()),
    )))


class TaskStateReader:
    """Publish one read phase of entity state, body poses and named sensors.

    The scene compiles one packed read plan from public entity selectors. Each
    ``read()`` refreshes it; ``values`` then holds this phase's tensors:

    * ``robot_q`` / ``robot_dq``: robot joint state in the task's joint order, in the q and
      tangent layouts (a pose joint is its free body's qpos / qvel);
    * ``object_q`` / ``object_dq``: object joint state in the task's joint order;
    * ``object_root_pose`` / ``object_root_twist``: per-object world-frame root
      pose ``(pos, wxyz quat)`` and origin twist ``(linear, angular)``, in the
      reference layout ``(B, nobj, 7|6)`` without the object axis for one object;
    * ``track_pos_w_<body>`` / ``track_quat_w_<body>``: world body poses;
    * ``track_lin_vel_w_<body>`` / ``track_ang_vel_w_<body>``: world velocities of the body
      origins in ``velocity_bodies``;
    * one entry per named sensor.
    """

    def __init__(
        self, backend, scene, robot, objects, body_names, sensor_names, *, device,
        robot_columns=None, velocity_bodies=(),
    ):
        """``robot_columns``: qpos and qvel addresses and the rest q of a robot with pose
        joints, whose robot state then comes from the generalized state instead of joint views.
        """
        self.backend = backend
        self._robot_columns = None
        if robot_columns is not None:
            qpos, qvel, rest = robot_columns
            self._robot_columns = (
                torch.as_tensor(qpos, dtype=torch.long, device=device),
                torch.as_tensor(qvel, dtype=torch.long, device=device),
                torch.as_tensor(rest, dtype=torch.float32, device=device),
            )
        self.device = torch.device(device)
        self.body_names = tuple(dict.fromkeys(body_names))
        self.sensor_names = tuple(dict.fromkeys(sensor_names))
        self._velocity_bodies = frozenset(velocity_bodies)
        self._robot = robot
        self._objects = tuple(objects)
        self._single_object = len(self._objects) == 1
        self.values = {}
        self._fallback = None
        self._using_values = False
        self._entity_bodies = {}
        declared = {}
        for entity in (robot, *self._objects):
            owned = tuple(name for name in self.body_names if name in entity.body_names)
            self._entity_bodies[entity.name] = owned
            declared.update(dict.fromkeys(owned))
        missing = [name for name in self.body_names if name not in declared]
        if missing:
            raise ValueError(f"tracked bodies are not declared by a scene entity: {missing}")
        # UniLab's host-bridge body view gathers the full four-field body-state set.
        specs = [
            SceneTensorReadSpec(
                entity=robot.name, sensor_names=self.sensor_names,
                body_names=self._entity_bodies[robot.name],
            ),
            *(
                SceneTensorReadSpec(entity=entity.name, body_names=entity.body_names)
                for entity in self._objects
            ),
        ]
        self.plan = scene.compile_tensor_reads(self.device, specs)
        scene.read_plan = self.plan

    def read(self):
        """Refresh the read plan and republish this phase's tensors."""
        if self._using_values:
            return self.values
        if not self.plan.ready:
            self.plan.refresh()
        plan = self.plan
        joints = plan.joint_tensor_view(self._robot)
        batch = joints.joint_pos.shape[0]
        values = {"robot_q": joints.joint_pos, "robot_dq": joints.joint_vel}
        if self._robot_columns is not None:
            qpos_columns, qvel_columns, _ = self._robot_columns
            state = self.backend.get_state_views(("qpos", "qvel"), device=self.device)
            dtype = joints.joint_pos.dtype
            values = {
                "robot_q": state["qpos"][:, qpos_columns].to(dtype),
                "robot_dq": state["qvel"][:, qvel_columns].to(dtype),
            }
        object_q, object_dq, pose, twist = [], [], [], []
        for entity in self._objects:
            if entity.joint_names:
                joints = plan.joint_tensor_view(entity)
                object_q.append(joints.joint_pos)
                object_dq.append(joints.joint_vel)
            root = plan.body_tensor_view(entity, (entity.root_body_name,))
            pose.append(torch.cat((root.pos_w[:, 0], root.quat_w[:, 0]), dim=-1))
            twist.append(torch.cat((root.lin_vel_w[:, 0], root.ang_vel_w[:, 0]), dim=-1))
            self._publish_poses(values, plan.body_tensor_view(
                entity, self._entity_bodies[entity.name]
            ))
        if self._entity_bodies[self._robot.name]:
            self._publish_poses(values, plan.body_tensor_view(
                self._robot, self._entity_bodies[self._robot.name]
            ))
        if self.sensor_names:
            values.update(plan.sensor_tensor_views(self._robot, self.sensor_names).values)
        empty = (batch, 0)
        values["object_q"] = (
            torch.cat(object_q, dim=1) if object_q
            else torch.zeros(empty, device=self.device)
        )
        values["object_dq"] = (
            torch.cat(object_dq, dim=1) if object_dq
            else torch.zeros(empty, device=self.device)
        )
        pose, twist = self._pack_roots(pose, twist)
        values["object_root_pose"] = pose
        values["object_root_twist"] = twist
        self.values = values
        return values

    def _pack_roots(self, poses, twists):
        """Root tables in the reference layout: no object axis for a single object."""
        if not self._objects:
            return (torch.zeros((self.backend.num_envs, 0, width), device=self.device)
                    for width in (7, 6))
        pose, twist = torch.stack(poses, dim=1), torch.stack(twists, dim=1)
        if self._single_object:
            pose, twist = pose[:, 0], twist[:, 0]
        return pose, twist

    def _publish_poses(self, values, view):
        for index, name in enumerate(view.body_names):
            values[f"track_pos_w_{name}"] = view.pos_w[:, index]
            values[f"track_quat_w_{name}"] = view.quat_w[:, index]
            if name in self._velocity_bodies:
                values[f"track_lin_vel_w_{name}"] = view.lin_vel_w[:, index]
                values[f"track_ang_vel_w_{name}"] = view.ang_vel_w[:, index]

    def generalized_state(self):
        """Return the scene's generalized ``qpos`` / ``qvel`` through public state views.

        For consumers defined in scene coordinates, such as a world model whose
        layout follows the MJCF. Both backends publish the same MuJoCo layout.
        """
        return dict(self.backend.get_state_views(("qpos", "qvel"), device=self.device))

    def fallback(self):
        """Legal temporary values for every read name of rows with invalid physics.

        Entity defaults, unit quaternions or zero. They are static scene
        defaults, so the complete table is built once at the first read.
        """
        if self._fallback is None:
            self._fallback = physics_fallbacks(self.read(), self._entity_fallback())
        return self._fallback

    def _entity_fallback(self):
        robot = self._robot.data
        jointed = [entity for entity in self._objects if entity.joint_names]
        empty = (self.backend.num_envs, 0)
        object_q = [entity.data.default_joint_pos(self.device) for entity in jointed]
        object_dq = [entity.data.default_joint_vel(self.device) for entity in jointed]
        root_state = [entity.data.default_root_state(self.device) for entity in self._objects]
        pose, twist = self._pack_roots(
            [state[..., :7] for state in root_state],
            [state[..., 7:] for state in root_state],
        )
        robot_q = robot.default_joint_pos(self.device)
        robot_dq = robot.default_joint_vel(self.device)
        if self._robot_columns is not None:
            _, qvel_columns, rest = self._robot_columns
            robot_q = rest.expand(self.backend.num_envs, -1)
            robot_dq = torch.zeros((self.backend.num_envs, len(qvel_columns)), device=self.device)
        return {
            "robot_q": robot_q,
            "robot_dq": robot_dq,
            "object_q": (
                torch.cat(object_q, dim=1) if object_q
                else torch.zeros(empty, device=self.device)
            ),
            "object_dq": (
                torch.cat(object_dq, dim=1) if object_dq
                else torch.zeros(empty, device=self.device)
            ),
            "object_root_pose": pose,
            "object_root_twist": twist,
        }

    def invalidate(self):
        """Drop phase values after a simulation mutation or a new physics step."""
        if not self._using_values:
            self.plan.invalidate()

    @contextmanager
    def use_values(self, values):
        """Keep every task read on one temporary snapshot, including helper reads."""
        original = self.values
        self.values = values
        self._using_values = True
        try:
            yield
        finally:
            self.values = original
            self._using_values = False

    def body_pose(self, names):
        return self._stacked(names, ("pos", "quat"))

    def body_twist(self, names):
        """World linear and angular velocity of the origins of ``velocity_bodies``."""
        return self._stacked(names, ("lin_vel", "ang_vel"))

    def _stacked(self, names, fields):
        return tuple(
            torch.stack([self.values[f"track_{field}_w_{name}"] for name in names], dim=1)
            for field in fields
        )
