"""Dynamics-only derivatives of the action scene, compiled in memory."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from leanretarget.action_retarget.problem import ActionProblem
from leanretarget.action_retarget.scene.topology import independent_coordinates
from leanretarget.action_retarget.scene.xml import (
    compile_model,
    freeze_inertias,
    parent_map,
    remove_visuals,
    resolve_files,
    strip_assets,
)


def _dynamics_only(tree, problem, keep_names) -> mujoco.MjModel:
    """Retain the kept bodies, freeze their inertias and drop everything visual."""
    root = tree.getroot()
    world = root.find("worldbody")
    parents = parent_map(root)
    for element in list(world.iter("body")):
        if element.get("name") not in keep_names:
            parents[element].remove(element)
    # Freeze compiled inertias before removing geometry; fixed descendants
    # retain their mass and transforms this way.
    freeze_inertias(world, problem.model)
    remove_visuals(world)
    for name in ("contact", "sensor", "keyframe"):
        element = root.find(name)
        if element is not None:
            root.remove(element)
    # Inertias are explicit and all geometry is gone; unused mesh and texture
    # assets would otherwise be allocated for every scratch model.
    strip_assets(root)
    resolve_files(root, problem.scene_xml.parent)
    return compile_model(root)


def _detach_objects(problem, model):
    return replace(
        problem,
        model=model,
        scene_xml=None,
        part_names=(),
        part_pose=np.zeros((len(problem.part_pose), 0, 7)),
    )


def _bodies_with_dofs_and_their_relatives(model):
    keep = set()
    for body_id in range(1, model.nbody):
        if model.body_dofnum[body_id]:
            ancestor = body_id
            while ancestor:
                keep.add(ancestor)
                ancestor = int(model.body_parentid[ancestor])
    for body_id in range(1, model.nbody):
        ancestor = body_id
        while ancestor:
            if model.body_dofnum[ancestor]:
                keep.add(body_id)
                break
            ancestor = int(model.body_parentid[ancestor])
    return keep


def dynamics_scene(problem: ActionProblem) -> ActionProblem:
    """Remove visual and environment data while retaining the compiled robot dynamics.

    Contacts must be disabled: prescribed objects then cannot affect the robot.
    """
    independent_coordinates(problem)
    model = problem.model
    reduced = _dynamics_only(
        ET.parse(problem.scene_xml),
        problem,
        {model.body(i).name for i in _bodies_with_dofs_and_their_relatives(model)},
    )
    if [reduced.joint(i).name for i in range(reduced.njnt)] != [
        model.joint(i).name for i in range(model.njnt)
    ]:
        raise ValueError("dynamics-only scene changed joint ordering")
    return _detach_objects(problem, reduced)


@dataclass(frozen=True)
class TreeScene:
    """One independent robot tree of the action scene, reduced to its own dynamics."""

    dofs: np.ndarray  # Tangent state and control coordinates in the full model.
    model: mujoco.MjModel


def split_scenes(problem: ActionProblem) -> tuple[TreeScene, ...]:
    """One dynamics-only model per independent robot tree.

    With contact disabled, fixed environment branches outside a tree do not
    contribute to its dynamics. Each tree keeps its fixed ancestors and all
    descendants and must retain a whole robot component.
    """
    model = problem.model
    trees = []
    for q, _ in independent_coordinates(problem):
        tree = ET.parse(problem.scene_xml)
        root = tree.getroot()
        joint_ids = np.unique(model.dof_jntid[q])
        kept_joints = {model.joint(int(i)).name for i in joint_ids}
        actuator = root.find("actuator")
        for element in list(actuator):
            if element.get("joint") not in kept_joints:
                actuator.remove(element)
        dynamic_root = int(model.dof_bodyid[q[0]])
        ancestors = set()
        body_id = dynamic_root
        while body_id:
            ancestors.add(body_id)
            body_id = int(model.body_parentid[body_id])
        keep = set(ancestors)
        for body_id in range(1, model.nbody):
            parent_id = body_id
            while parent_id and parent_id != dynamic_root:
                parent_id = int(model.body_parentid[parent_id])
            if parent_id == dynamic_root:
                keep.add(body_id)
        world = root.find("worldbody")
        for element in list(world):
            # Mocap objects cannot affect dynamics once contacts are disabled.
            if element.tag == "body" and element.get("mocap") == "true":
                world.remove(element)
        reduced = _dynamics_only(tree, problem, {model.body(i).name for i in keep})
        if [reduced.joint(i).name for i in range(reduced.njnt)] != [
            model.joint(int(i)).name for i in joint_ids
        ]:
            raise ValueError("split scene does not retain its tree in joint order")
        if not kept_joints.issubset(problem.parked_joint_names) and not any(
            set(indices) <= set(q) for indices in problem.component_indices
        ):
            raise ValueError("split scene does not retain a whole robot component")
        trees.append(TreeScene(q, reduced))
    return tuple(trees)
