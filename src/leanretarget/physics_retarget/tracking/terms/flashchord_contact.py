"""FlashCHORD contact reward for TRACKING: scene sensors, task arrays and the per-step objective.

Simulated contacts follow FlashCHORD's ``ContactTracker``: one slot per (hand, Sharpa contact
link, object part) holding the unweighted mean contact point and the direction of the summed
force on the object, both in the part frame. UniSim's ordered body-pair contact sensors give
exactly these aggregates on MJWarp: raw contact count, arithmetic mean of the points on the
first body (the part) and the summed world contact force.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# flash_chord/embodiments/sharpa_collision.py::_OBJECT_CONTACT_LINKS. Other hand links, such
# as *_MCP_VL, are not contact links upstream, so their object contacts are ignored.
FLASHCHORD_SHARPA_LINKS = (
    "hand_C_MC",
    "thumb_MC", "thumb_PP", "thumb_DP",
    "index_PP", "index_MP", "index_DP",
    "middle_PP", "middle_MP", "middle_DP",
    "ring_PP", "ring_MP", "ring_DP",
    "pinky_MC", "pinky_PP", "pinky_MP", "pinky_DP",
)
# Diagnostics need host syncs; sample them once per this many objective calls.
LOG_INTERVAL = 24
# UniSim 2.12 MJWarp ``force_w`` of a (part, link) sensor is the force on the part: a 2 kg
# sphere resting on a box reads -19.6 N in z. FlashCHORD uses the force on the object.
FORCE_ON_OBJECT_SIGN = 1.0
ARRAY_KEYS = {
    "pos_key": "flashchord_contact_pos_local",
    "normal_key": "flashchord_contact_normal_local",
    "part_key": "flashchord_contact_part",
    "radius_key": "flashchord_part_radius",
}


def _has_joint(body: ET.Element) -> bool:
    return body.find("joint") is not None or body.find("freejoint") is not None


def resolve_link_bodies(root: ET.Element, hand_sides: Sequence[str]) -> list[list[list[str]]]:
    """Per side and contact link: the link body plus descendants fixed to it, as upstream folds
    shapes across fixed joints. Bodies without geoms cannot touch the object and are left out:
    MJWarp evaluates every contact sensor at every substep."""
    bodies = {body.get("name"): body for body in root.iter("body")}
    result = []
    for side in hand_sides:
        links = []
        for name in FLASHCHORD_SHARPA_LINKS:
            body = bodies.get(f"{side}_{name}")
            if body is None:
                raise ValueError(f"FlashCHORD contact link {side}_{name} is not in the scene")
            folded, stack = [], [body]
            while stack:
                current = stack.pop()
                if current.find("geom") is not None:
                    folded.append(str(current.get("name")))
                stack.extend(child for child in current.findall("body") if not _has_joint(child))
            if not folded:
                raise ValueError(f"FlashCHORD contact link {side}_{name} has no geoms")
            links.append(folded)
        flat = [name for link in links for name in link]
        if len(set(flat)) != len(flat):
            raise ValueError(f"FlashCHORD {side} contact links overlap")
        result.append(links)
    return result


def append_flashchord_contact_sensors(
    root: ET.Element,
    *,
    hand_sides: Sequence[str],
    part_names: Sequence[str],
    part_bodies: Mapping[str, str],
) -> list[dict[str, object]]:
    """Author one UniSim body-pair contact sensor (part first, link second) per pair."""
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    bindings = []
    for hand, links in enumerate(resolve_link_bodies(root, hand_sides)):
        for link, bodies in enumerate(links):
            for part, part_name in enumerate(part_names):
                for body in bodies:
                    name = f"flashchord_{body}_{part_name}"
                    ET.SubElement(sensor, "contact", {
                        "name": name, "body1": str(part_bodies[part_name]), "body2": body,
                        "data": "found force pos", "reduce": "none", "num": "1",
                    })
                    bindings.append({"name": name, "hand": hand, "link": link, "part": part})
    return bindings


def store_flashchord_reference(reference, part_bodies, arrays) -> dict[str, object]:
    """Write the sampled reference into the task arrays; return its task-spec record."""
    arrays[ARRAY_KEYS["pos_key"]] = reference.pos_local
    arrays[ARRAY_KEYS["normal_key"]] = reference.normal_local
    arrays[ARRAY_KEYS["part_key"]] = reference.part
    arrays[ARRAY_KEYS["radius_key"]] = reference.part_radius
    return {
        **ARRAY_KEYS,
        "hand_sides": list(reference.hand_sides),
        "part_names": list(reference.part_names),
        "part_bodies": [str(part_bodies[name]) for name in reference.part_names],
    }


@dataclass(frozen=True)
class FlashChordContactProgram:
    """Reference link contacts on the task clock and the scene sensor bindings."""

    hand_sides: tuple[str, ...]
    part_names: tuple[str, ...]
    part_bodies: tuple[str, ...]
    pos_local: np.ndarray  # (T, H, L, 3)
    normal_local: np.ndarray  # (T, H, L, 3)
    part: np.ndarray  # (T, H, L), 1-indexed, 0 = inactive
    part_radius: np.ndarray  # (P,)
    sensors: tuple[Mapping[str, object], ...]

    @property
    def sensor_names(self) -> tuple[str, ...]:
        return tuple(str(item["name"]) for item in self.sensors)


def flashchord_program_from_spec(record, sensors, arrays, frame_count):
    """Load the task-spec record written by :func:`store_flashchord_reference`."""
    if not isinstance(record, Mapping):
        raise ValueError(
            "active FlashCHORD contact reward requires target_object.flashchord_contact"
        )
    expected = {*ARRAY_KEYS, "hand_sides", "part_names", "part_bodies"}
    if set(record) != expected:
        raise ValueError("target_object.flashchord_contact fields changed")
    pos = np.asarray(arrays[record["pos_key"]], dtype=np.float32)
    normal = np.asarray(arrays[record["normal_key"]], dtype=np.float32)
    part = np.asarray(arrays[record["part_key"]], dtype=np.int32)
    radius = np.asarray(arrays[record["radius_key"]], dtype=np.float32)
    hand_sides = tuple(str(name) for name in record["hand_sides"])
    part_names = tuple(str(name) for name in record["part_names"])
    part_bodies = tuple(str(name) for name in record["part_bodies"])
    shape = (frame_count, len(hand_sides))
    if (
        part.ndim != 3 or part.shape[:2] != shape
        or pos.shape != (*part.shape, 3) or normal.shape != pos.shape
        or radius.shape != (len(part_names),) or len(part_bodies) != len(part_names)
        or np.any(part < 0) or np.any(part > len(part_names))
        or not np.isfinite(pos).all() or not np.isfinite(normal).all()
        or not np.all(radius > 0)
    ):
        raise ValueError("FlashCHORD contact arrays do not match the task")
    sensors = tuple(dict(item) for item in sensors)
    for item in sensors:
        if set(item) != {"name", "hand", "link", "part"} or not (
            0 <= item["hand"] < len(hand_sides)
            and 0 <= item["link"] < len(FLASHCHORD_SHARPA_LINKS)
            and 0 <= item["part"] < len(part_names)
        ):
            raise ValueError("invalid FlashCHORD contact sensor binding")
    if not sensors:
        raise ValueError("active FlashCHORD contact reward requires its contact sensors")
    return FlashChordContactProgram(
        hand_sides, part_names, part_bodies, pos, normal, part, radius, sensors
    )


class FlashChordContactObjective:
    """Per-step FlashCHORD contact terms; contacts from UniSim, part poses from the reader."""

    def __init__(self, program, config, backend, reader, num_envs, device):
        import torch

        from leanretarget.physics_retarget.tracking.terms.flashchord_wrench import WrenchSupport

        self._program = program
        self._config = config
        self._reader = reader
        self._device = torch.device(device)
        self._hands = len(program.hand_sides)
        self._parts = len(program.part_names)
        self._links = len(FLASHCHORD_SHARPA_LINKS)
        self._num_envs = int(num_envs)
        self._wrench = WrenchSupport(
            program.part_radius,
            config.num_wrench_basis,
            config.num_friction_cone_edges,
            config.friction_coefficient,
            config.wrench_basis_seed,
            self._device,
        )
        # Reference supports: contacts of other parts are inactive for each part, as upstream.
        part = torch.as_tensor(program.part, device=self._device, dtype=torch.int64)
        own = part[:, :, None, :] == torch.arange(1, self._parts + 1, device=self._device)[
            None, None, :, None
        ]
        pos = torch.as_tensor(program.pos_local, device=self._device)[:, :, None]
        normal = torch.as_tensor(program.normal_local, device=self._device)[:, :, None]
        own = own[..., None]
        self._reference_support = self._run(
            lambda stream: self._wrench.support(
                torch.where(own, pos, 0.0).contiguous(),
                torch.where(own, normal, 0.0).contiguous(),
                stream,
            )
        )
        self._backend = backend
        self._sensor_names = program.sensor_names
        self._contacts = backend.bind_body_pair_contact_views(self._sensor_names, self._device)
        self._slots = torch.as_tensor(
            [
                (item["hand"] * self._parts + item["part"]) * self._links + item["link"]
                for item in program.sensors
            ],
            device=self._device,
            dtype=torch.int64,
        )
        self._slot_count = self._hands * self._parts * self._links
        self.log: dict[str, float] = {}
        self._calls = 0

    def _run(self, function):
        import torch
        import warp as wp

        stream = wp.stream_from_torch(torch.cuda.current_stream(self._device)) if (
            self._device.type == "cuda"
        ) else None
        return function(stream)

    def contacts(self):
        """Current ``(B, H, P, L, 3)`` part-frame positions and force directions."""
        import torch

        from leanretarget.physics_retarget.tracking.terms.tensor_math import rotate_vectors_wxyz

        # Bodies folded into one logical link: raw counts and forces add, the mean point is
        # the count-weighted mean of the per-body means.
        self._backend.refresh_body_pair_contact_views(self._sensor_names)
        rows = self._num_envs
        found = self._contacts.count.float()
        shape = (rows, self._slot_count)
        count = torch.zeros(shape, device=self._device).index_add_(1, self._slots, found)
        force_sum = torch.zeros((*shape, 3), device=self._device).index_add_(
            1, self._slots, self._contacts.force_w.float()
        )
        position_sum = torch.zeros((*shape, 3), device=self._device).index_add_(
            1, self._slots, self._contacts.position_w.float() * found[..., None]
        )
        active = count > 0
        position_w = position_sum / count.clamp_min(1.0)[..., None]
        norm = torch.linalg.vector_norm(force_sum, dim=-1, keepdim=True)
        direction_w = torch.where(
            norm > 1.0e-8, FORCE_ON_OBJECT_SIGN * force_sum / norm.clamp_min(1.0e-8), 0.0
        )
        cells = (rows, self._hands, self._parts, self._links, 3)
        position_w = position_w.reshape(cells)
        direction_w = direction_w.reshape(cells)
        active = active.reshape(cells[:-1])[..., None]
        part_pos, part_quat = self._reader.body_pose(self._program.part_bodies)
        part_pos = part_pos.float()[:, None, :, None]
        inverse = torch.cat((part_quat[..., :1], -part_quat[..., 1:]), dim=-1).float()
        inverse = inverse[:, None, :, None].expand(*cells[:-1], 4)
        position_o = torch.where(active, rotate_vectors_wxyz(inverse, position_w - part_pos), 0.0)
        direction_o = torch.where(active, rotate_vectors_wxyz(inverse, direction_w), 0.0)
        self._active = active
        return position_o.contiguous(), direction_o.contiguous()

    def __call__(self, indices):
        """``(wrench_support, missed_contact, unintended_contact)`` for reference frames.

        ``None`` for a term with weight 0.
        """
        from leanretarget.physics_retarget.tracking.terms.flashchord_wrench import (
            contact_objectives,
        )

        position, direction = self.contacts()
        reference = self._reference_support[indices.to(self._device)].contiguous()
        current = self._run(lambda stream: self._wrench.support(position, direction, stream))
        terms = self._run(
            lambda stream: contact_objectives(
                reference,
                current,
                self._config.wrench_support_tolerance,
                self._config.wrench_support_var,
                stream,
                enabled=[weight != 0 for weight in self._config.weights],
            )
        )
        if self._calls % LOG_INTERVAL == 0:
            active_reference = reference > 1.0e-3
            self.log = {
                "ContactFlashChord/sim_active_slot_fraction": float(self._active.float().mean()),
                "ContactFlashChord/reference_active_direction_fraction": float(
                    active_reference.float().mean()
                ),
                "ContactFlashChord/covered_direction_fraction": float(
                    (active_reference & (current > 1.0e-3)).sum()
                    / active_reference.sum().clamp_min(1)
                ),
            }
        self._calls += 1
        return terms
