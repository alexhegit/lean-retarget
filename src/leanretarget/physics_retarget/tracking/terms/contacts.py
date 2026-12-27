"""Authored contact sensors and the contact event and distance scores read from them.

Sensors are read from the task reader's published values, so the same code serves every
backend. The event score alone runs on the device; the distance score is computed in NumPy
by ``scene.contacts.rewards``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True, slots=True)
class ContactSensorBinding:
    """One link/part sensor and its ordered H/P/G indices."""

    name: str
    hand: int
    part: int
    group: int


def contact_sensor_extra_forward_from_mapping(value: Mapping[str, object]) -> bool:
    """Parse the task-wide sensor refresh choice, independently of rewards."""
    if not isinstance(value, Mapping) or set(value) - {"extra_forward"}:
        raise ValueError("contact_sensor must be a mapping with only extra_forward")
    enabled = value.get("extra_forward", False)
    if not isinstance(enabled, bool):
        raise TypeError("contact_sensor.extra_forward must be boolean")
    return enabled


def has_contact_sensors(backend: object) -> bool:
    """Inspect the public sensor inventory, including table-force sensors."""
    return any(sensor.category == "contact" for sensor in backend.get_sensor_inventory())


class ContactEventScorer:
    """Score grouped contact events from the task reader's published sensor values."""

    def __init__(self, reader, bindings, reference, num_envs):
        import torch

        self._reader = reader
        self._names = tuple(binding.name for binding in bindings)
        device = reader.device
        self._reference_contact = torch.as_tensor(reference["contact"], device=device)
        self._reference_valid = torch.as_tensor(reference["valid"], device=device)
        if (
            self._reference_contact.ndim != 4
            or self._reference_contact.shape != self._reference_valid.shape
            or self._reference_contact.dtype != torch.bool
            or self._reference_valid.dtype != torch.bool
        ):
            raise ValueError("contact reference must contain matching bool (T, H, P, G) arrays")
        self._shape = (num_envs, *self._reference_contact.shape[1:])
        _, hands, parts, groups = self._shape
        group_indices = []
        for binding in bindings:
            if not (
                0 <= binding.hand < hands
                and 0 <= binding.part < parts
                and 0 <= binding.group < groups
            ):
                raise ValueError(f"contact sensor {binding.name!r} has invalid group indices")
            group_indices.append((binding.hand * parts + binding.part) * groups + binding.group)
        self._groups = torch.tensor(group_indices, device=device, dtype=torch.int64).expand(
            num_envs, -1
        )
        self._counts = torch.zeros(
            (num_envs, hands * parts * groups), device=device, dtype=torch.int32
        )

    def read(self):
        """OR the found values of all link sensors belonging to each group."""
        import torch

        values = self._reader.values
        found = torch.stack([values[name][:, 0] for name in self._names], dim=1) > 0
        self._counts.zero_().scatter_add_(1, self._groups, found.to(self._counts.dtype))
        return self._counts.reshape(self._shape) > 0

    def score(self, active, indices):
        """Match reference contacts; actual valid equals active in the event reader."""
        matched = active & self._reference_contact[indices] & self._reference_valid[indices]
        return matched.any(dim=2).float().mean(dim=(1, 2))


def is_static_support(body_name: str) -> bool:
    """World-fixed supports authored by the scene: the table and environment entities."""
    return body_name == "table" or body_name.startswith("environment_")


def static_support_bodies(root: ET.Element) -> list[str]:
    """Top-level static support bodies in authored order."""
    return [
        str(body.get("name")) for body in root.find("worldbody").findall("body")
        if is_static_support(str(body.get("name")))
    ]


def append_object_support_sensors(
    root: ET.Element, object_root_bodies: Sequence[str]
) -> list[list[str]]:
    """Count contacts between each object's subtree and each static support body.

    Lift-gated disturbance reads these; a nonzero count means the object rests on
    or touches the table or another fixed support.
    """
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    supports = static_support_bodies(root)
    names = []
    for index, body in enumerate(object_root_bodies):
        names.append([])
        for support in supports:
            name = f"object_{index}_support_{support}"
            ET.SubElement(
                sensor, "contact",
                {"name": name, "subtree1": body, "body2": support, "data": "found"},
            )
            names[-1].append(name)
    return names


def append_contact_sensors(
    root: ET.Element,
    *,
    mapping: Mapping[str, object],
    part_bodies: Mapping[str, str],
    part_names: Sequence[str],
    hand_sides: Sequence[str],
    group_names: Sequence[str],
    prefix: str = "tracking_contact",
) -> tuple[ContactSensorBinding, ...]:
    """Author deepest-point sensors using an explicit ConTrack-style mapping."""
    components = mapping.get("components")
    if not isinstance(components, Mapping):
        raise TypeError("contact mapping components must be a mapping")
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    bindings: list[ContactSensorBinding] = []
    authored = set()
    by_side = {component["hand_side"]: component for component in components.values()}
    if len(by_side) != len(components) or set(by_side) != set(hand_sides):
        raise ValueError("contact mapping hand sides do not match the reference order")
    for hand, side in enumerate(hand_sides):
        component = by_side[side]
        groups = component.get("groups")
        if not isinstance(groups, Mapping):
            raise TypeError("contact mapping groups must be a mapping")
        if set(groups) != set(group_names):
            raise ValueError("contact mapping groups do not match the reference order")
        for group, group_name in enumerate(group_names):
            group_value = groups[group_name]
            links = group_value.get("robot_links") if isinstance(group_value, Mapping) else None
            if not isinstance(links, Sequence) or isinstance(links, (str, bytes)):
                raise TypeError("contact mapping robot_links must be a sequence")
            for link in links:
                for part, part_name in enumerate(part_names):
                    if part_name not in part_bodies:
                        raise KeyError(f"contact mapping refers to unknown part {part_name!r}")
                    name = f"{prefix}_{link}_{part_name}"
                    if name not in authored:
                        ET.SubElement(
                            sensor,
                            "contact",
                            {
                                "name": name,
                                "body1": str(link),
                                "body2": str(part_bodies[part_name]),
                                "data": "found pos",
                                "reduce": "mindist",
                            },
                        )
                        authored.add(name)
                    bindings.append(ContactSensorBinding(name, hand, part, group))
    return tuple(bindings)


def read_contact_state(
    values: Mapping[str, object],
    bindings: Sequence[ContactSensorBinding],
    part_poses: np.ndarray,
    *,
    hand_count: int,
    part_count: int,
    group_count: int,
) -> dict[str, np.ndarray]:
    """Read sensor contacts and convert world points to object-part-local points."""
    poses = np.asarray(part_poses, dtype=np.float64)
    if poses.shape != (poses.shape[0], part_count, 7) or not np.isfinite(poses).all():
        raise ValueError("part_poses must have shape (B, P, 7) and be finite")
    shape = (poses.shape[0], hand_count, part_count, group_count)
    counts = np.zeros(shape, dtype=np.int32)
    points = np.zeros((*shape, 3), dtype=np.float64)
    if bindings:
        # All link sensors for a part share its inverse rotation. Compute the
        # matrices once, preserving SciPy's quaternion normalization and float64.
        world_to_part = (
            Rotation.from_quat(poses[:, :, [4, 5, 6, 3]].reshape(-1, 4))
            .inv()
            .as_matrix()
            .reshape(poses.shape[0], part_count, 3, 3)
        )
    for binding in bindings:
        value = values[binding.name].cpu().numpy().astype(np.float64)
        if value.ndim != 2 or value.shape[0] != poses.shape[0] or value.shape[1] < 4:
            raise ValueError(f"contact sensor {binding.name!r} has an invalid shape")
        active = value[:, 0] > 0
        local = np.einsum(
            "bij,bj->bi",
            world_to_part[:, binding.part],
            value[:, 1:4] - poses[:, binding.part, :3],
        )
        counts[:, binding.hand, binding.part, binding.group] += active
        points[:, binding.hand, binding.part, binding.group] += np.where(
            active[:, None], local, 0.0
        )
    points /= np.maximum(counts, 1)[..., None]
    active = counts > 0
    return {"contact": active, "point_local": points, "valid": active.copy()}


def refresh_contact_sensors(backend: object) -> dict[str, float]:
    """Refresh authored sensors at the current physical state without stepping time."""
    start = perf_counter()
    backend.refresh_sensors()
    return {"forward_ms": (perf_counter() - start) * 1000.0}


class ContactScores:
    """The enabled contact event and distance scores of one vectorized task."""

    def __init__(self, reader, program, bindings, num_envs):
        extensions = program.reward_extensions
        self._reader, self._bindings, self._reference = reader, bindings, program.contact_reference
        if self._reference is None:
            raise ValueError("active contact reward has no reference")
        self._include_event = extensions.contact_event_weight > 0.0
        self._distance_std_m = extensions.contact_distance_std_m
        self._part_bodies = tuple(
            program.tracking_parts[name].body_name for name in self._reference["part_names"]
        ) if extensions.contact_distance_weight > 0.0 else ()
        self._events = None if self._part_bodies else ContactEventScorer(
            reader, bindings, self._reference, num_envs,
        )

    def __call__(self, indices, numerics, timing):
        """Event and distance score per environment (``None``: not enabled); adds to ``timing``."""
        start = perf_counter()
        if self._events is not None:
            active = self._events.read()
            read = perf_counter()
            score = self._events.score(active, indices)
            # GPU operations are asynchronous: these are submission times.
            timing["read_state_enqueue_ms"] = (read - start) * 1000.0
            timing["score_enqueue_ms"] = (perf_counter() - read) * 1000.0
            return score, None
        import torch

        from leanretarget.scene.contacts.rewards import contact_rewards

        device = self._reader.device
        _, hands, parts, groups = self._reference["contact"].shape
        state = read_contact_state(
            self._reader.values,
            self._bindings,
            np.concatenate(
                [value.cpu().numpy() for value in self._reader.body_pose(self._part_bodies)],
                axis=-1,
            ),
            hand_count=hands, part_count=parts, group_count=groups,
        )
        state = {
            name: numerics.clean(
                f"contact_{name}", torch.as_tensor(value, device=device)
            ).cpu().numpy()
            for name, value in state.items()
        }
        read = perf_counter()
        event, distance, _ = contact_rewards(
            state, self._reference, indices.cpu().numpy(), self._distance_std_m,
            include_event=self._include_event,
        )
        event, distance = (
            torch.as_tensor(value, device=device, dtype=torch.float32)
            for value in (event, distance)
        )
        timing["read_state_ms"] = (read - start) * 1000.0
        timing["score_ms"] = (perf_counter() - read) * 1000.0
        timing["total_ms"] = timing["forward_ms"] + (perf_counter() - start) * 1000.0
        return event if self._include_event else None, distance
