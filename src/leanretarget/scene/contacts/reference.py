"""Robot contact group mapping and source-clock sampling, independent of training."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from leanretarget.contracts.contact_reference import (
    CONTACT_LINK_NAMES,
    SEGMENT_NAMES,
    ContactReference,
    ObjectContacts,
)


def validate_mapping(mapping: dict, robot, collision_links: set[str]) -> tuple[str, ...]:
    """Validate human coverage and link existence; robot link sets may overlap or be empty."""
    if mapping["robot"] != robot.robot_id or set(mapping["components"]) != set(robot.components):
        raise ValueError("Contact mapping robot/component identity mismatch")
    ordered_groups = None
    for name, component in mapping["components"].items():
        if component["hand_side"] != robot.components[name].hand_side:
            raise ValueError("Contact mapping hand side mismatch")
        groups = component["groups"]
        if ordered_groups is None:
            ordered_groups = tuple(groups)
        elif set(groups) != set(ordered_groups):
            raise ValueError("Contact paired-hand group names must agree")
        segments = []
        for group in groups.values():
            if not group["human_segments"]:
                raise ValueError("Contact group must name a human link")
            segments.extend(group["human_segments"])
            links = group["robot_links"]
            if len(set(links)) != len(links):
                raise ValueError("Each human link's robot_links must have no repeated entries")
            unknown = set(links) - collision_links
            if unknown:
                raise ValueError(f"Unknown robot collision links: {sorted(unknown)}")
        if Counter(segments) not in (Counter(SEGMENT_NAMES), Counter(CONTACT_LINK_NAMES)):
            raise ValueError("Contact mapping must cover each human link once (palm optional)")
    # Keep old 15-finger references readable; new mappings can include palm at index 15.
    groups = next(iter(mapping["components"].values()))["groups"]
    return tuple(
        sorted(
            ordered_groups,
            key=lambda name: min(
                CONTACT_LINK_NAMES.index(s) for s in groups[name]["human_segments"]
            ),
        )
    )


def nearest_source_indices(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Nearest frame on the same absolute clock; an exact tie chooses the earlier frame."""
    if (
        not len(source)
        or np.any(np.diff(source) <= 0)
        or not np.isfinite(target).all()
        or np.any(target < source[0] - 1e-10)
        or np.any(target > source[-1] + 1e-10)
    ):
        raise ValueError("Contact target timestamps lie outside the source clock")
    right = np.clip(np.searchsorted(source, target, side="left"), 0, len(source) - 1)
    left = np.maximum(right - 1, 0)
    # Roundoff must not flip mathematical half-frame ties at 30/120 Hz.
    choose_left = target - source[left] <= source[right] - target + 1e-12
    return np.where(choose_left, left, right)


def group_contacts(
    human: ContactReference, timestamps: np.ndarray, mapping: dict, robot, collision_links: set[str]
) -> ContactReference:
    names = validate_mapping(mapping, robot, collision_links)
    if human.kind != "human_segments":
        raise ValueError("Contact groups must be sampled directly from human source contacts")
    by_side = {c["hand_side"]: c for c in mapping["components"].values()}
    if set(by_side) != set(human.hand_sides):
        raise ValueError("Contact source and mapped hand sides differ")
    indices = nearest_source_indices(human.timestamps, timestamps)
    objects = _group_objects(human, indices, mapping, names)
    return ContactReference(
        kind="robot_groups",
        timestamps=timestamps.copy(),
        source_frame_indices=human.source_frame_indices[indices],
        hand_sides=human.hand_sides,
        names=names,
        objects=objects,
        parameters={
            "sampling": "nearest_source_frame_earlier_tie",
            "time_frame": "source_absolute_seconds",
            "aggregation": "event_union_active_point_mean_all_inputs_valid",
        },
        mapping_snapshot=deepcopy(mapping),
        robot_id=robot.robot_id,
        robot_asset_fingerprint=robot.asset_fingerprint,
    )


def _group_objects(human, indices, mapping, names):
    by_side = {c["hand_side"]: c for c in mapping["components"].values()}
    objects = {}
    for object_id, contact in human.objects.items():
        shape = (len(indices), len(human.hand_sides), len(contact.part_names), len(names))
        events, valid = np.zeros(shape, bool), np.zeros(shape, bool)
        points = np.zeros((*shape, 3))
        for h, side in enumerate(human.hand_sides):
            for g, name in enumerate(names):
                group = by_side[side]["groups"][name]
                if not group["robot_links"]:
                    continue
                missing = set(group["human_segments"]) - set(human.names)
                if missing:
                    raise ValueError(
                        f"Human contacts lack {sorted(missing)}; regenerate human contact features "
                        "with palm before binding this mapping."
                    )
                segments = [human.names.index(s) for s in group["human_segments"]]
                active = contact.is_contact[indices, h][:, :, segments]
                group_valid = contact.valid[indices, h][:, :, segments].all(axis=-1)
                count = active.sum(axis=-1)
                valid[:, h, :, g] = group_valid
                events[:, h, :, g] = (count > 0) & group_valid
                local = contact.point_local[indices, h][:, :, segments]
                average = (local * active[..., None]).sum(axis=-2) / np.maximum(count, 1)[..., None]
                points[:, h, :, g] = np.where(events[:, h, :, g, None], average, 0)
        objects[object_id] = ObjectContacts(
            contact.asset_fingerprint, contact.part_names, events, points, valid
        )
    return objects


def prepare_training_contacts(bundle, robot_configuration):
    """Bind this training run's Hydra mapping directly to human source-clock contacts."""
    from leanretarget.scene.contacts.robot_geometry import collision_link_names

    if not isinstance(robot_configuration, Mapping):
        raise ValueError("contact rewards require a Hydra robot configuration")
    if robot_configuration.get("name") != bundle.robot_asset.robot_id:
        raise ValueError("Hydra robot.name differs from the input reference robot")
    mapping = robot_configuration.get("contact_mapping")
    if not isinstance(mapping, Mapping):
        raise ValueError("contact rewards require robot.contact_mapping in the training config")
    human = bundle.loaded_artifact.source.postprocessed.contact_reference
    if human is None:
        raise ValueError(
            "contact rewards require persisted human contacts; run postprocessing with "
            "postprocess.contacts.enabled=true"
        )
    # The mapping of a hand model covers both hands; the reference robot may hold only one,
    # and a task may use only one of them (the bundle's robot components).
    components = bundle.robot_components
    mapping = {**mapping, "components": {
        name: value for name, value in mapping["components"].items() if name in components
    }}
    if set(components) != set(mapping["components"]):
        raise ValueError("contact mapping lacks a component of the input reference")
    robot = bundle.robot_asset
    used = SimpleNamespace(
        robot_id=robot.robot_id, asset_fingerprint=robot.asset_fingerprint,
        components={name: robot.components[name] for name in components},
    )
    # query_times also preserves action reference time scaling and source-window cropping.
    return group_contacts(
        human, bundle.query_times, mapping, used, collision_link_names(robot),
    )


def stack_object_contacts(contacts, instance_ids):
    """Join selected objects on the part axis used by TRACKING sensors and rewards."""
    objects = [contacts.objects[name] for name in instance_ids]
    multiple = len(objects) > 1
    return SimpleNamespace(
        hand_sides=contacts.hand_sides,
        group_names=contacts.names,
        part_names=tuple(
            f"{name}/{part}" if multiple else part
            for name, obj in zip(instance_ids, objects, strict=True) for part in obj.part_names
        ),
        **{
            field: np.concatenate([getattr(obj, field) for obj in objects], axis=2)
            for field in ("is_contact", "valid", "point_local")
        },
    )


