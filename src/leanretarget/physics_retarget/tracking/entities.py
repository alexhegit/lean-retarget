"""UniLab scene entities for one materialized TRACKING scene.

The scene MJCF owns every name. Entities declare the named bodies, joints and
geoms the task reads or randomizes; UniLab resolves them against each backend's
tables, so the task never handles backend body, geom or joint ids.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
from unilab.base.entity import EntityCfg

from leanretarget.contracts.reference import POSE_UNIT
from leanretarget.physics_retarget.tracking.terms.contacts import is_static_support

ROBOT = "robot"
SUPPORTS = "supports"


def pose_entity_names(program) -> tuple[str, ...]:
    """The entity rooted at each pose joint's free body, which reset writes like an object root.

    UniLab needs a rooted ``robot`` entity, so it takes the first pose joint's body (also the
    backend's base); every further pose joint has an entity of its own.
    """
    return tuple(
        ROBOT if index == 0 else f"pose_{joint}"
        for index, joint in enumerate(pose_joints(program))
    )


def pose_joints(program) -> tuple[str, ...]:
    """Robot joints commanded by pose through a floating-root servo, in joint order."""
    return tuple(name for name in program.robot_joint_names if name in program.pose_servos)


PARKED = "parked"


def parked_pose_joints(program) -> tuple[str, ...]:
    """Pose joints of a parked hand (one the task does not use), in joint order."""
    return tuple(
        name for name, unit in zip(
            program.parked_joint_names, program.parked_joint_units, strict=True
        ) if unit == POSE_UNIT
    )


def parked_scalar_joints(program) -> tuple[str, ...]:
    """Actuated joints of a parked hand, in joint order."""
    return tuple(
        name for name, unit in zip(
            program.parked_joint_names, program.parked_joint_units, strict=True
        ) if unit != POSE_UNIT
    )


def scalar_joints(program) -> tuple[str, ...]:
    """Robot joints driven by one position actuator each, in joint order."""
    return tuple(name for name in program.robot_joint_names if name not in program.pose_servos)


@cache
def read_joint_limits_by_name():
    """Give each entity the limits of its own named joints.

    The pinned UniLab indexes the per-joint table of ``get_joint_range()`` with qpos columns,
    so a free joint (an object root, a pose wrist) ahead of a scalar joint makes entity
    construction fail or read another joint's limits (Motphys/UniLab#2679). Patch only that
    in-process lookup; remove this adapter when the pinned UniLab looks limits up by name.
    """
    from unilab.base.entity import Entity

    def by_name(self, backend, joint_pos_ids):
        if joint_pos_ids is None:
            return None
        result = np.asarray(backend.get_joint_range(names=self._joint_names)).copy()
        result.setflags(write=False)
        return result

    Entity._materialize_soft_joint_pos_limits = by_name


def object_entity_name(index: int, count: int) -> str:
    """Return the entity name of the ``index``-th object."""
    return "object" if count == 1 else f"object{index}"


def object_bindings(program) -> tuple[Mapping[str, object], ...]:
    """Return the scene bindings of every object, in the task's root order."""
    scene = json.loads(Path(program.scene_manifest).read_text())
    objects = scene.get("objects") or {program.object_instance_id: scene["object_bindings"]}
    roots = program.object_roots or (
        (program.object_instance_id, program.object_root_body, program.object_root_joint),
    )
    return tuple(objects[instance] for instance, _, _ in roots)


class SceneNames:
    """Cold-path names and groups compiled from the task's scene MJCF."""

    def __init__(self, program) -> None:
        model = mujoco.MjModel.from_xml_path(str(program.scene_xml))
        self.model = model
        self.bindings = object_bindings(program)
        # A fixed-mount robot has one root; each pose joint hangs its own free body.
        robot_roots = (
            [self.body_id(program.robot_root_body)] if program.robot_root_body is not None
            else [self.body_id(str(program.pose_servos[name]["body"]))
                  for name in pose_joints(program)]
        )
        object_roots = [self.body_id(str(binding["root_body"])) for binding in self.bindings]
        # A parked hand is neither the robot nor a support: it is held where it is.
        parked_roots = [
            self.body_id(str(program.pose_servos[name]["body"]))
            for name in parked_pose_joints(program)
        ]
        support_roots = []
        claimed = {*robot_roots, *object_roots, *parked_roots}
        for body in range(1, model.nbody):
            if int(model.body_rootid[body]) != body or body in claimed:
                continue
            # A top-level body outside the robot and the objects belongs to the
            # robot unless the scene names it a world-fixed support.
            name = self.body_name(body)
            (support_roots if is_static_support(name) else robot_roots).append(body)
        self.robot_roots = tuple(robot_roots)
        self.parked_roots = tuple(parked_roots)
        self.object_roots = tuple(object_roots)
        self.support_roots = tuple(support_roots)

    def body_id(self, name: str) -> int:
        return int(self.model.body(name).id)

    def joint_actuators(self, joints) -> tuple[str, ...]:
        """The actuator driving each named joint, in the given order; names vary by robot."""
        model = self.model
        by_joint = {
            model.joint(int(model.actuator_trnid[i, 0])).name: model.actuator(i).name
            for i in range(model.nu)
        }
        return tuple(by_joint[name] for name in joints)

    def body_name(self, body: int) -> str:
        return str(self.model.body(int(body)).name)

    def bodies(self, roots: Sequence[int]) -> tuple[str, ...]:
        """Return the body names below the given root bodies, in body order."""
        owners = {int(self.model.body_rootid[root]) for root in roots}
        return tuple(
            self.body_name(body)
            for body in range(self.model.nbody)
            if int(self.model.body_rootid[body]) in owners
        )

    def collision_geoms(self, roots: Sequence[int]) -> tuple[str, ...]:
        """Return the named colliding geoms below the given root bodies, in geom order.

        Unnamed colliding geoms are left out: UniLab selects geoms by name, and
        the scene builder names every robot collision geom it authors.
        """
        owners = {int(self.model.body_rootid[root]) for root in roots}
        return tuple(
            str(self.model.geom(geom).name)
            for geom in range(self.model.ngeom)
            if (self.model.geom_contype[geom] or self.model.geom_conaffinity[geom])
            and int(self.model.body_rootid[self.model.geom_bodyid[geom]]) in owners
            and self.model.geom(geom).name
        )

    def object_joints(self, joint_names: Sequence[str]) -> tuple[tuple[str, ...], ...]:
        """Group the task's object joints by owning object, keeping the task order."""
        groups = []
        for root in self.object_roots:
            owner = int(self.model.body_rootid[root])
            groups.append(tuple(
                str(name)
                for name in joint_names
                if int(self.model.body_rootid[
                    int(self.model.jnt_bodyid[self.model.joint(str(name)).id])
                ]) == owner
            ))
        return tuple(groups)

    def object_body_groups(self) -> tuple[tuple[str, ...], ...]:
        """Return the body names of each object's tree, in the task's root order."""
        return tuple(self.bodies((root,)) for root in self.object_roots)

    def object_bodies(self) -> tuple[str, ...]:
        """Return every object body across all objects, in body order."""
        return self.bodies(self.object_roots)

    def robot_bodies(self, program) -> tuple[str, ...]:
        """Return the robot bodies whose state the task reads, in a stable order."""
        wanted = [*program.wrist_body_names, *program.fingertip_bodies]
        owners = {int(self.model.body_rootid[root]) for root in self.robot_roots}
        return tuple(dict.fromkeys(
            name for name in wanted
            if int(self.model.body_rootid[self.body_id(name)]) in owners
        ))


def tracking_entities(program, names: SceneNames) -> dict[str, EntityCfg]:
    """Declare the robot, every object and the static supports of one scene."""
    joints = names.object_joints(program.object_joint_names)
    count = len(names.bindings)
    actuated = scalar_joints(program)
    poses = pose_joints(program)
    bodies = [str(program.pose_servos[joint]["body"]) for joint in poses]
    entities: dict[str, EntityCfg] = {
        # The first rooted entity is the backend's base: the fixed root, or the first pose
        # joint's body.
        ROBOT: EntityCfg(
            root_body_name=bodies[0] if bodies else program.robot_root_body,
            joint_names=actuated,
            actuator_names=names.joint_actuators(actuated),
            body_names=names.robot_bodies(program),
            geom_names=names.collision_geoms(names.robot_roots),
        )
    }
    for name, body in zip(pose_entity_names(program), bodies):
        if name != ROBOT:
            entities[name] = EntityCfg(root_body_name=body)
    for index, binding in enumerate(names.bindings):
        root = names.object_roots[index]
        entities[object_entity_name(index, count)] = EntityCfg(
            root_body_name=str(binding["root_body"]),
            joint_names=joints[index],
            body_names=names.bodies((root,)),
            geom_names=names.collision_geoms((root,)),
        )
    entities[SUPPORTS] = EntityCfg(geom_names=names.collision_geoms(names.support_roots))
    parked = parked_pose_joints(program)
    if program.parked_joint_names:
        if len(parked) != 1:
            raise NotImplementedError("a parked hand must hang from one pose joint")
        # Reset writes the parked hand's root pose and finger joints, like an object.
        entities[PARKED] = EntityCfg(
            root_body_name=str(program.pose_servos[parked[0]]["body"]),
            joint_names=parked_scalar_joints(program),
        )
    return entities
