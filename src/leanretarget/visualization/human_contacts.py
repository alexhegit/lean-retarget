"""The contacts of the human hands, drawn over a postprocessed demonstration."""

from __future__ import annotations

import colorsys
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from leanretarget.contracts import HandSurface, HumanDemo
from leanretarget.contracts.contact_reference import CONTACT_LINK_NAMES, ContactReference
from leanretarget.scene.poses import transform_points
from leanretarget.visualization.demo import OBJECTS, side_layer


def group_color(segments) -> tuple[int, int, int]:
    index = min(CONTACT_LINK_NAMES.index(s) for s in segments)
    if index == 15:
        return (70, 160, 160)
    hue = (0.02, 0.12, 0.40, 0.57, 0.77)[index // 3]
    rgb = colorsys.hsv_to_rgb(hue, (0.82, 0.65, 0.45)[index % 3], (0.64, 0.82, 1.0)[index % 3])
    return tuple(round(c * 255) for c in rgb)


@dataclass(frozen=True)
class HumanContactScene:
    contacts: ContactReference
    hand_surfaces: Mapping[str, HandSurface]
    # Each (object, part) contains world positions with axes [T, H, S, 3].
    world_points: Mapping[tuple[str, str], np.ndarray]


def human_contact_scene(
    contacts: ContactReference, demo: HumanDemo, parts: Mapping[str, Mapping[str, np.ndarray]]
) -> HumanContactScene:
    """Place the contact points, which are saved relative to the object parts, in the world."""
    return HumanContactScene(contacts, demo.hand_surfaces, {
        (name, part): np.where(
            (contact.valid & contact.is_contact)[:, :, p, :, None],
            transform_points(parts[name][part][:, None, None], contact.point_local[:, :, p]), 0.0,
        )
        for name, contact in contacts.objects.items() for p, part in enumerate(contact.part_names)
    })


class HumanContactOverlay:
    """Markers, labels and controls, which the player updates in every frame."""

    def __init__(self, server, scene: HumanContactScene, rerender):
        self.data = scene
        self.contacts = scene.contacts
        self.colors = np.asarray([group_color([s]) for s in self.contacts.names], dtype=np.uint8)
        self.markers, self.labels, self.samples = {}, {}, {}
        self.sample_frames = {}
        self.sample_positions = {}
        for object_id, contact in self.contacts.objects.items():
            for h, side in enumerate(self.contacts.hand_sides):
                for p, part in enumerate(contact.part_names):
                    for s, segment in enumerate(self.contacts.names):
                        key = (object_id, h, p, s)
                        name = f"/human_contacts/{object_id}/{side}/{part}/{segment}"
                        self.markers[key] = server.scene.add_icosphere(
                            name,
                            radius=0.003,
                            color=tuple(self.colors[s]),
                            visible=False,
                        )
                        self.labels[key] = server.scene.add_label(
                            f"{name}_label",
                            f"{side} · {segment} · {object_id}/{part}",
                            font_screen_scale=0.65,
                            visible=False,
                        )
        for side in self.contacts.hand_sides:
            self.samples[side] = server.scene.add_point_cloud(
                f"/human_contacts/human/{side}",
                np.zeros((1, 3)),
                colors=(0, 0, 0),
                point_size=0.0015,
                precision="float32",
                visible=False,
            )
        with server.gui.add_folder("Human contacts"):
            threshold = float(self.contacts.parameters["contact_threshold_m"]) * 1000
            server.gui.add_markdown(
                f"Geometric proximity **< {threshold:g} mm**, not measured physical contact. "
                "Points lie on the object surface. Colored hand samples identify the active "
                "segment, not a contact patch."
            )
            self.show = server.gui.add_checkbox("Show Human contacts", initial_value=True)
            self.highlight = server.gui.add_checkbox(
                "Highlight active hand segments",
                initial_value=True,
            )
            self.show_labels = server.gui.add_checkbox("Contact labels", initial_value=False)
            self.side = server.gui.add_dropdown("Contact hand", ("All", *self.contacts.hand_sides))
            self.part = server.gui.add_dropdown(
                "Contact object / part",
                ("All", *(f"{obj}/{part}" for obj, part in scene.world_points)),
            )
            self.segment = server.gui.add_dropdown("Contact segment", ("All", *self.contacts.names))
            self.status = server.gui.add_markdown("")
        for control in (
            self.show,
            self.highlight,
            self.show_labels,
            self.side,
            self.part,
            self.segment,
        ):
            control.on_update(rerender)

    def render(self, frame: int, shown: Callable[[str], bool]) -> None:
        """Update the markers; ``shown`` tells whether a layer of the scene is on."""
        selected = np.array(
            [self.segment.value in ("All", segment) for segment in self.contacts.names]
        )
        active_segments = {side: np.zeros(len(selected), bool) for side in self.contacts.hand_sides}
        rows = [
            "| Hand / object part | Contact segments | No contact | Invalid |",
            "|---|---|---|---|",
        ]
        for object_id, contact in self.contacts.objects.items():
            for h, side in enumerate(self.contacts.hand_sides):
                for p, part in enumerate(contact.part_names):
                    included = (
                        shown(side_layer(side))
                        and self.side.value in ("All", side)
                        and self.part.value in ("All", f"{object_id}/{part}")
                    )
                    valid = contact.valid[frame, h, p]
                    active = valid & contact.is_contact[frame, h, p] & selected
                    if included:
                        active_segments[side] |= active
                        names = ", ".join(np.asarray(self.contacts.names)[active]) or "—"
                        rows.append(
                            f"| {side} / {object_id}/{part} | {names} | "
                            f"{np.sum(selected & valid & ~active)} | {np.sum(selected & ~valid)} |"
                        )
                    points = self.data.world_points[object_id, part][frame, h]
                    for s in range(len(selected)):
                        key = (object_id, h, p, s)
                        visible = bool(
                            included and self.show.value and shown(OBJECTS) and active[s]
                        )
                        marker, label = self.markers[key], self.labels[key]
                        if visible:
                            marker.position = points[s]
                            label.position = points[s]
                        marker.visible = visible
                        label.visible = visible and self.show_labels.value
        for side, active in active_segments.items():
            handle = self.samples[side]
            visible = bool(self.show.value and self.highlight.value and active.any())
            if visible:
                partition = self.contacts.partitions[side]
                ids = partition.sample_segment_ids
                mask = np.isin(ids, np.flatnonzero(active))
                if self.sample_frames.get(side) != frame:
                    self.sample_positions[side] = partition.positions(
                        self.data.hand_surfaces[side],
                        frame,
                    )
                    self.sample_frames[side] = frame
                handle.points = self.sample_positions[side][mask].astype(np.float32)
                handle.colors = self.colors[ids[mask]]
            handle.visible = visible
        self.status.content = (
            f"Source frame **{self.contacts.source_frame_indices[frame]}** · "
            "No contact / Invalid are counts for the selected segments.\n\n" + "\n".join(rows)
        )
