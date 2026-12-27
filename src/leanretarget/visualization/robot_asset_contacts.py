"""Contact-mapping controls and persistent, clickable MANO segment surfaces."""

from __future__ import annotations

import pickle
from threading import RLock

import numpy as np

from leanretarget.contracts.contact_reference import CONTACT_LINK_NAMES
from leanretarget.postprocess_human_demo.contacts import mano_vertex_segment_ids
from leanretarget.scene.contacts.robot_geometry import RobotGeometry
from leanretarget.scene.poses import compose_poses, invert_pose, transform_points
from leanretarget.visualization.human_contacts import group_color
from leanretarget.visualization.mjcf import RobotMesh

UNMAPPED_COLOR = (145, 149, 157)
SHARED_COLOR = (120, 140, 190)
NO_SELECTION = "(none)"


def segment_surfaces(vertices, faces, labels):
    """Split triangles exactly along the contact extractor's barycentric voting regions."""
    triangles = {index: [] for index in range(16)}
    for face in faces:
        ids, tri = labels[face], vertices[face]
        unique, counts = np.unique(ids, return_counts=True)
        if len(unique) == 1:
            triangles[int(ids[0])].append(tri)
            continue
        if len(unique) == 2:
            single = unique[counts == 1][0]
            i = int(np.flatnonzero(ids == single)[0])
            j, k = (i + 1) % 3, (i + 2) % 3
            a, b = (tri[i] + tri[j]) / 2, (tri[i] + tri[k]) / 2
            triangles[int(single)].append([tri[i], a, b])
            triangles[int(ids[j])].extend([[a, tri[j], tri[k]], [a, tri[k], b]])
        else:
            center = tri.mean(axis=0)
            for i in range(3):
                a, b = (tri[i] + tri[(i + 1) % 3]) / 2, (tri[i] + tri[(i + 2) % 3]) / 2
                triangles[int(ids[i])].extend([[tri[i], a, center], [tri[i], center, b]])
    return {
        index: (
            np.asarray(tris, dtype=np.float32).reshape(-1, 3),
            np.arange(len(tris) * 3, dtype=np.int32).reshape(-1, 3),
        )
        for index, tris in triangles.items()
        if tris
    }


class ContactMappingPanel:
    """Edit a draft through explicit actions; mesh clicks only change selection."""

    def __init__(self, viewer, draft):
        self.viewer, self.draft = viewer, draft
        self._lock = RLock()
        self.human_component = (
            next(iter(draft.links)) if viewer._hand.value == "Both" else viewer._hand.value
        )
        self.meshes, self.robot_handles = [], {}
        self.surfaces, self.labels = {}, {}
        self._build_robot_meshes()
        self._build_surfaces()
        gui = viewer._server.gui
        self.folder = viewer._contact_folder
        with self.folder:
            gui.add_markdown(
                "Contact links use the robot's URDF collision geometry at the configured open pose."
            )
            if not viewer.scene.mano_overlays:
                gui.add_markdown(
                    "MANO surface unavailable. You can still edit every segment using the list. "
                    "Check the licensed MANO asset path in the viewer configuration."
                )
            self.mode = gui.add_dropdown("Interaction", ("View", "Edit"))
            self.segment = gui.add_dropdown("Human link", (NO_SELECTION, *CONTACT_LINK_NAMES))
            self.group_info = gui.add_markdown("")
            self.search = gui.add_text("Find robot link", "")
            self.link = gui.add_dropdown("Robot link", self._link_options())
            self.link_info = gui.add_markdown("")
            self.assign = gui.add_button("Add to human link")
            self.unassign = gui.add_button("Remove from human link")
            self.isolate = gui.add_checkbox("Only selected mapping", initial_value=False)
            self.show_labels = gui.add_checkbox("Mapping labels", initial_value=False)
            self.robot_opacity = gui.add_slider(
                "Robot surface opacity", min=0.0, max=1.0, step=0.05, initial_value=1.0
            )
            self.opacity = gui.add_slider(
                "Human surface opacity", min=0.0, max=1.0, step=0.05, initial_value=0.85
            )
            self.status = gui.add_markdown("")
            self.undo = gui.add_button("Undo")
            self.redo = gui.add_button("Redo")
            self.restore = gui.add_button("Restore saved mapping")
            with gui.add_folder("Save to robot config", expand_by_default=False):
                target = str(draft.file.path) if draft.file else "No writable config selected"
                gui.add_markdown(
                    f"Target: `{target}`\n\nOnly `contact_mapping` is saved. "
                    "New training runs read this mapping; existing runs keep their configuration."
                )
                self.preview = gui.add_button("Preview YAML changes")
                self.diff_text = gui.add_markdown("")
                self.save = gui.add_button("Validate and save")
                self.message = gui.add_markdown("")
        self.assign.on_click(lambda _: self._set_link(assigned=True))
        self.unassign.on_click(lambda _: self._set_link(assigned=False))
        for button, action in (
            (self.undo, draft.undo),
            (self.redo, draft.redo),
            (self.restore, draft.restore),
        ):
            button.on_click(lambda _, action=action: self._edit(action))
        self.save.on_click(lambda _: self._edit(self._save))
        self.preview.on_click(lambda _: self._preview())
        self.search.on_update(lambda _: self._filter_links())
        self.link.on_update(lambda _: self._select_link())
        self.segment.on_update(lambda _: self._update())
        for control in (
            self.mode,
            self.isolate,
            self.show_labels,
            self.opacity,
            self.robot_opacity,
        ):
            control.on_update(lambda _: self._update())
        self.sync_selection()

    @property
    def component(self):
        return self.human_component

    @property
    def group(self):
        return self.draft.group_for_segment(self.component, self.segment.value)

    def _link_options(self):
        matches = sorted(
            link for link in self.draft.collision_links if self.search.value.lower() in link.lower()
        )
        return [NO_SELECTION, *matches]

    def _filter_links(self):
        self.link.options = self._link_options()
        self._select_link()

    def sync_selection(self):
        selected = self.viewer._hand.value
        self.human_component = next(iter(self.draft.links)) if selected == "Both" else selected
        self.clear_selection()

    def clear_selection(self):
        self.segment.value = NO_SELECTION
        self.link.options = self._link_options()
        self.link.value = NO_SELECTION
        self._update()

    def _select_link(self):
        self._update()

    def pick_link(self, link):
        self.search.value = ""
        self.link.options = [NO_SELECTION, *sorted(self.draft.collision_links)]
        self.link.value = link
        self._update()

    def _pick_segment(self, component, index):
        if not self.viewer.mapping_active:
            return
        self.human_component = component
        self.segment.value = CONTACT_LINK_NAMES[index]
        self._update()

    def _edit(self, action):
        if self.mode.value != "Edit":
            return
        with self._lock:
            try:
                action()
            except (ValueError, OSError) as error:
                self.message.content = f"**Not saved / applied:** {error}"
            else:
                if action != self._save:
                    self.message.content = "Draft updated; save to apply to new training runs."
            self.diff_text.content = ""
            self._update()

    def _set_link(self, *, assigned):
        self._edit(
            lambda: self.draft.set_link(
                self.component,
                self.segment.value,
                self.link.value,
                assigned=assigned,
            )
        )

    def _save(self):
        self.draft.save()
        self.message.content = "Saved contact_mapping. New training runs will use this mapping."

    def _preview(self):
        try:
            diff = self.draft.diff()
            self.diff_text.content = f"```diff\n{diff}\n```" if diff else "No file changes."
        except ValueError as error:
            self.message.content = str(error)

    def _update(self):
        group = self.draft.groups(self.component).get(self.group)
        if group is None:
            self.group_info.content = "Select a human link, then add or remove its robot links."
        else:
            links = "\n".join(f"- `{link}`" for link in group["robot_links"])
            self.group_info.content = (
                f"Human: **{self.component}/{self.segment.value}**\n\nRobot links:\n\n"
                + (links or "None — an empty mapping is valid.")
            )
        link = self.link.value
        owners = [
            f"{component}/{name}"
            for component in self.draft.links
            for name in self.draft.owners(component, link)
        ]
        self.link_info.content = (
            "No robot link selected."
            if link == NO_SELECTION
            else f"Robot: `{link}`\n\nMapped from: {', '.join(owners) or 'none'}"
        )
        errors = self.draft.errors()
        populated = sum(bool(g["robot_links"]) for g in self.draft.groups(self.component).values())
        self.status.content = (
            f"{'**Unsaved changes**' if self.draft.dirty else 'No session changes'}\n\n"
            f"Human links with mappings: {populated}/{len(CONTACT_LINK_NAMES)}. "
            "Empty mappings and robot links shared by multiple human links are allowed.\n\n"
            + ("\n".join(f"- {error}" for error in errors) if errors else "Mapping is valid.")
        )
        editing = self.mode.value == "Edit"
        candidate = link in self.draft.collision_links
        assigned = group is not None and link in group["robot_links"]
        self.assign.disabled = not (editing and candidate and group is not None and not assigned)
        self.unassign.disabled = not (editing and assigned)
        self.isolate.disabled = group is None
        self.undo.disabled = not (editing and self.draft.undo_stack)
        self.redo.disabled = not (editing and self.draft.redo_stack)
        self.restore.disabled = not (editing and self.draft.dirty)
        self.save.disabled = not editing or bool(errors) or self.draft.file is None
        self.viewer._refresh()

    def _build_surfaces(self):
        overlays = {o.component_name: o for o in self.viewer.scene.mano_overlays}
        for component, overlay in overlays.items():
            # The overlay already loaded this licensed local model through MANO runtime.
            with overlay.model_path.open("rb") as stream:
                model = pickle.load(stream, encoding="latin1")
            ids = mano_vertex_segment_ids(np.asarray(model["weights"]))
            if not np.array_equal(model["f"], overlay.faces):
                raise ValueError("MANO contact partition topology differs from the displayed mesh.")
            for index, (vertices, faces) in segment_surfaces(
                overlay.vertices, overlay.faces, ids
            ).items():
                name = CONTACT_LINK_NAMES[index]
                path = f"/contact_mapping/{component}/segment_{index}"
                mesh = self.viewer._server.scene.add_mesh_simple(
                    path,
                    vertices=vertices,
                    faces=faces,
                    color=UNMAPPED_COLOR,
                    side="double",
                    visible=False,
                )
                mesh.on_click(lambda _, c=component, i=index: self._pick_segment(c, i))
                self.surfaces[component, index] = (mesh, overlay.pose)
                self.labels[component, index] = (
                    self.viewer._server.scene.add_label(path + "_label", name, visible=False),
                    transform_points(overlay.pose, vertices.mean(axis=0)[None])[0],
                )

    def _build_robot_meshes(self):
        """Use the reference binder's geometry: MJCF bodies can merge distinct URDF links."""
        geometry = RobotGeometry(self.draft.robot)
        # The URDF expands a free wrist into six joints at zero in the MJCF rest pose.
        positions = {joint.name: 0.0 for joint in geometry.model.ordered_joints}
        poses = geometry.poses(positions | self.viewer.scene.joint_positions)
        for index, mesh in enumerate(geometry.meshes):
            if mesh.layer != "collision":
                continue
            component = next(name for name, links in self.draft.links.items() if mesh.link in links)
            track = RobotMesh(
                name=f"/contact_robot/{component}/{index}",
                component_name=component,
                link_name=mesh.link,
                vertices=mesh.vertices,
                faces=mesh.faces,
                poses=compose_poses(poses[mesh.link], mesh.origin)[None],
                color=UNMAPPED_COLOR,
            )
            self.meshes.append(track)
            handle = self.viewer._server.scene.add_mesh_simple(
                track.name,
                vertices=track.vertices,
                faces=track.faces,
                color=track.color,
                side="double",
                visible=False,
            )
            handle.on_click(lambda _, mesh=track: self.viewer._pick_robot(mesh))
            self.robot_handles[track.name] = handle

    def robot_style(self, track):
        link = track.link_name
        group = self.draft.groups(self.component).get(self.group)
        selected = group is not None and link in group["robot_links"]
        candidate = link == self.link.value
        owners = [
            name for component in self.draft.links for name in self.draft.owners(component, link)
        ]
        if selected:
            color = group_color(group["human_segments"])
        elif len(owners) == 1:
            color = group_color([owners[0]])
        else:
            color = SHARED_COLOR if owners else UNMAPPED_COLOR
        focused = group is not None or self.link.value != NO_SELECTION
        factor = 1.0 if not focused or selected or candidate else 0.25
        visible = not (self.isolate.value and group is not None) or selected
        return color, factor, visible

    def contains_ray(self, origin, direction):
        """Distinguish background clicks from visible meshes without event-order assumptions."""
        handles = [*self.robot_handles.values(), *(h for h, _ in self.surfaces.values())]
        for handle in handles:
            if not handle.visible:
                continue
            inverse = invert_pose(np.r_[handle.position, handle.wxyz])
            points = transform_points(inverse, np.array([origin, np.add(origin, direction)]))
            if ray_hits_mesh(points[0], points[1] - points[0], handle.vertices, handle.faces):
                return True
        return False

    def render(self):
        for (component, index), (handle, original_pose) in self.surfaces.items():
            group = self.draft.group_for_segment(component, CONTACT_LINK_NAMES[index])
            selected = component == self.component and group is not None and group == self.group
            color = (
                group_color(self.draft.groups(component)[group]["human_segments"])
                if group
                else UNMAPPED_COLOR
            )
            handle.color = color
            focused = self.group is not None or self.link.value != NO_SELECTION
            handle.opacity = self.opacity.value * (1.0 if selected or not focused else 0.35)
            handle.visible = (
                self.viewer.mapping_active
                and self.viewer._component_visible(component)
                and handle.opacity > 0
                and (not (self.isolate.value and self.group is not None) or selected)
            )
            display = self.viewer.display_pose(component, human=True)
            pose = compose_poses(display, original_pose)
            handle.position, handle.wxyz = pose[:3], pose[3:]
            label, point = self.labels[component, index]
            label.position = transform_points(display, point[None])[0]
            label.visible = handle.visible and self.show_labels.value


def ray_hits_mesh(origin, direction, vertices, faces):
    """Double-sided Möller–Trumbore intersection, used only for background clicks."""
    triangles = np.asarray(vertices)[np.asarray(faces)]
    edge1, edge2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    cross = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, cross)
    valid = np.abs(determinant) > 1e-12
    inverse = np.zeros_like(determinant)
    inverse[valid] = 1 / determinant[valid]
    offset = origin - triangles[:, 0]
    u = np.einsum("ij,ij->i", offset, cross) * inverse
    q = np.cross(offset, edge1)
    v = (q @ direction) * inverse
    distance = np.einsum("ij,ij->i", edge2, q) * inverse
    return bool(np.any(valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (distance >= 0)))
