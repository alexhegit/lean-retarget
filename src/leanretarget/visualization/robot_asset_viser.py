"""The page of the robot viewer: tracked keypoints, and an editor of the contact mapping."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from leanretarget.scene.poses import compose_poses, transform_points
from leanretarget.visualization.contact_mapping import ContactMappingDraft
from leanretarget.visualization.demo import SKELETON_EDGES
from leanretarget.visualization.player import start_server
from leanretarget.visualization.robot_asset import RobotAssetScene, mapping_display_poses

LOGGER = logging.getLogger(__name__)

ROBOT_MANO21_COLOR = (245, 90, 70)
HUMAN_MANO21_COLOR = (70, 215, 155)
MANO21_MARKER_RADIUS_M = 0.004
COMPONENT_SPACING_M = 0.30  # Between the hands in the keypoint page.
WRIST_AXES_LENGTH_M = 0.05


class ViserRobotAssetServer:
    """The robot at rest; the contact editor is built when it is first opened."""

    def __init__(
        self, scene: RobotAssetScene, *, mode: str = "keypoint",
        contact_editor_factory: Callable[[], ContactMappingDraft],
    ) -> None:
        """``mode`` selects the first page: ``keypoint`` or ``contact``."""
        if mode not in {"keypoint", "contact"}:
            raise ValueError("visualization.mode must be keypoint or contact")
        self.scene, self._first_mode = scene, mode
        self._contact_editor_factory = contact_editor_factory
        self._server: Any = None
        self.contact = None
        self._robot_mesh_handles = {}
        self._mano_handles = {}
        self._wrist_handles = {}
        self._mano21_tracking_handles = {}
        self._human_mano21_handles = {}
        self._frame_visibility_controls = {}
        self._mano_visibility_controls = {}
        self._mano21_tracking_visibility_controls = {}
        self._human_mano21_visibility_controls = {}
        self._link_labels = {}
        self._display_poses = mapping_display_poses(scene)
        self._human_points = {
            o.component_name: transform_points(o.pose, o.keypoints) for o in scene.mano_overlays
        }
        self._human_skeletons = {}
        self._component_folders = {}

    def serve(self, host: str, port: int) -> None:
        self._server = start_server(host, port, self.scene.robot_id)
        self._create_scene_handles()
        self._server.on_client_connect(lambda client: self._set_camera(client, "Palm"))
        try:
            self._server.sleep_forever()
        except KeyboardInterrupt:
            LOGGER.info("stopping the viewer")
        finally:
            self._server.stop()

    @property
    def mapping_active(self) -> bool:
        return self.contact is not None and self._mode.value == "Contact Mapping"

    def _create_scene_handles(self) -> None:
        api = self._server.scene
        api.set_up_direction("+z")
        # Keep mapping colors readable on both sides, without self-shadow artifacts.
        api.configure_environment_map(hdri=None)
        api.configure_default_lights(enabled=True, cast_shadow=False)
        api.add_light_ambient("/lighting/fill", intensity=1.2)
        self._grid = api.add_grid(
            "/world/grid", width=1.5, height=1.5, cell_size=0.05, section_size=0.25
        )
        for track in self.scene.meshes:
            self._robot_mesh_handles[track.name] = api.add_mesh_simple(
                track.name,
                vertices=track.vertices,
                faces=track.faces,
                color=track.color,
                side="double",
                position=track.poses[0, :3],
                wxyz=track.poses[0, 3:],
            )
            self._robot_mesh_handles[track.name].on_click(
                lambda _, mesh=track: self._pick_robot(mesh)
            )
        for overlay in self.scene.mano_overlays:
            component = overlay.component_name
            self._mano_handles[component] = api.add_mesh_simple(
                f"/robot_asset/{component}/open_mano_hand",
                vertices=overlay.vertices,
                faces=overlay.faces,
                color=overlay.color,
                side="double",
                position=overlay.pose[:3],
                wxyz=overlay.pose[3:],
            )
            self._human_skeletons[component] = api.add_line_segments(
                f"/robot_asset/{component}/human_skeleton",
                points=self._human_points[component][SKELETON_EDGES],
                colors=HUMAN_MANO21_COLOR,
                line_width=3.0,
            )
            self._human_mano21_handles[component] = self._keypoints(
                f"/robot_asset/{component}/human_mano21_keypoints",
                self._human_points[component],
                HUMAN_MANO21_COLOR,
            )
        for component, points in self.scene.keypoints.items():
            prefix = f"/robot_asset/{component}/mano21_tracking_frames"
            self._mano21_tracking_handles[component] = (
                self._keypoints(prefix, points, ROBOT_MANO21_COLOR),
                api.add_line_segments(
                    f"{prefix}/skeleton",
                    points=points[SKELETON_EDGES],
                    colors=ROBOT_MANO21_COLOR,
                    line_width=4.0,
                ),
            )
        for wrist in self.scene.wrists:
            prefix = f"/robot_asset/{wrist.component_name}/wrist_comparison"
            self._wrist_handles[wrist.component_name] = {
                name: (
                    api.add_frame(
                        f"{prefix}/{name}_wrist", axes_length=WRIST_AXES_LENGTH_M,
                        axes_radius=0.002,
                    ),
                    api.add_label(f"{prefix}/{name}_label", text),
                )
                for name, text in (
                    ("MANO", "MANO wrist"), ("robot", f"robot wrist (body: {wrist.body})")
                )
            }
        self._create_gui()
        self._change_mode(None)
        api.on_click()(self._clear_background_selection)

    def _keypoints(self, prefix, positions, color):
        return tuple(
            self._server.scene.add_icosphere(
                f"{prefix}/point_{index:02d}",
                radius=MANO21_MARKER_RADIUS_M,
                color=color,
                position=position,
            )
            for index, position in enumerate(positions)
        )

    def _slider(self, label, value):
        return self._server.gui.add_slider(label, min=0.0, max=1.0, step=0.05, initial_value=value)

    def _create_gui(self):
        gui = self._server.gui
        gui.configure_theme(control_layout="fixed", control_width="large", show_logo=False)
        components = tuple(w.component_name for w in self.scene.wrists)
        hands = ("Both", *components) if len(components) > 1 else components
        default_hand = next(
            (w.component_name for w in self.scene.wrists if w.hand_side == "right"), components[0]
        )
        self._hand = gui.add_dropdown("Hand", hands, initial_value=default_hand)
        self._mode = gui.add_dropdown(
            "Mapping mode",
            ("Keypoint Mapping", "Contact Mapping"),
            initial_value="Contact Mapping"
            if self._first_mode == "contact"
            else "Keypoint Mapping",
        )
        camera = gui.add_button_group("Camera", ("Palm", "Back", "Side", "Reset"))
        camera.on_click(lambda event: self._set_camera(event.client, camera.value))
        self._keypoint_folder = gui.add_folder("Keypoint Mapping")
        with self._keypoint_folder:
            gui.add_markdown(
                "Index fingertips coincide. **Coral: robot · Green: MANO.** "
                "The robot's four fingers point upward."
            )
            self._robot_mesh_opacity_control = self._slider(
                "Robot mesh opacity", 0.35
            )
            self._mano_opacity = self._slider("MANO mesh opacity", 0.35)
            self._labels = gui.add_checkbox("Link names", initial_value=False)
            self._robot_mano21_opacity_control = self._slider(
                "Robot MANO21 keypoint opacity", 1.0
            )
            self._human_mano21_opacity_control = self._slider(
                "Human MANO21 keypoint opacity", 1.0
            )
            for component in components:
                self._component_folders[component] = gui.add_folder(component)
                with self._component_folders[component]:
                    if component in self._mano_handles:
                        key = f"{component}: open MANO hand"
                        self._mano_visibility_controls[key] = gui.add_checkbox(
                            key, initial_value=True
                        )
                    if component in self._mano21_tracking_handles:
                        key = f"{component}: MANO21 tracking frames"
                        self._mano21_tracking_visibility_controls[key] = gui.add_checkbox(
                            key, initial_value=True
                        )
                    if component in self._human_mano21_handles:
                        key = f"{component}: human MANO21 keypoints"
                        self._human_mano21_visibility_controls[key] = gui.add_checkbox(
                            key, initial_value=True
                        )
                    for name in ("MANO", "robot"):
                        key = f"{component}: {name} wrist"
                        self._frame_visibility_controls[key] = gui.add_checkbox(
                            key, initial_value=False
                        )
            if self.scene.mano_error:
                gui.add_markdown(f"MANO surface unavailable: {self.scene.mano_error}")
        self._contact_folder = gui.add_folder("Contact Mapping", visible=False)
        with self._contact_folder:
            self._mapping_message = gui.add_markdown(
                "Select a human finger link or palm, then edit its robot links."
            )
        with gui.add_folder("Model details", expand_by_default=False):
            gui.add_markdown(
                f"**{self.scene.robot_id}**\n\n"
                f"Model: `{self.scene.model_path}`"
            )
        controls = [
            self._robot_mesh_opacity_control,
            self._mano_opacity,
            self._labels,
            self._robot_mano21_opacity_control,
            self._human_mano21_opacity_control,
            *self._frame_visibility_controls.values(),
            *self._mano_visibility_controls.values(),
            *self._mano21_tracking_visibility_controls.values(),
            *self._human_mano21_visibility_controls.values(),
        ]
        for control in controls:
            control.on_update(lambda _: self._refresh())
        self._mode.on_update(self._change_mode)
        self._hand.on_update(self._change_hand)

    def _change_mode(self, _):
        if self._mode.value == "Contact Mapping" and self.contact is None:
            from leanretarget.visualization.robot_asset_contacts import ContactMappingPanel

            try:
                draft = self._contact_editor_factory()
                self.contact = ContactMappingPanel(self, draft)
            except (ValueError, FileNotFoundError, KeyError) as error:
                self._mapping_message.content = f"Cannot load contact mapping: {error}"
        self._keypoint_folder.visible = self._mode.value == "Keypoint Mapping"
        self._contact_folder.visible = not self._keypoint_folder.visible
        self._refresh()
        self._reset_cameras()

    def _change_hand(self, _):
        if self.contact:
            self.contact.sync_selection()
        self._refresh()
        self._reset_cameras()

    def _pick_robot(self, track):
        if self.mapping_active:
            self.contact.pick_link(track.link_name)

    def _clear_background_selection(self, event):
        if self.mapping_active and not self.contact.contains_ray(
            event.ray_origin, event.ray_direction
        ):
            self.contact.clear_selection()

    def _component_visible(self, component):
        return self._hand.value in ("Both", component)

    def display_pose(self, component, *, human=False):
        """Share the robot's upright frame; mode changes only horizontal separation."""
        pose = self._display_poses[component][int(human)].copy()
        if self._hand.value == "Both":
            components = list(self._display_poses)
            spacing = 0.60 if self.mapping_active else COMPONENT_SPACING_M
            pose[0] += (components.index(component) - (len(components) - 1) / 2) * spacing
        if self.mapping_active:
            pose[0] += -0.13 if human else 0.13
        return pose

    def _refresh(self):
        """Apply all visibility/style controls together, without competing callbacks."""
        with self._server.atomic():
            self._grid.visible = False
            for component, folder in self._component_folders.items():
                folder.visible = self._component_visible(component)
            show_labels = (
                self.contact.show_labels.value if self.mapping_active else self._labels.value
            )
            for label in self._link_labels.values():
                label.visible = False
            meshes = [
                (track, self._robot_mesh_handles[track.name], False) for track in self.scene.meshes
            ]
            if self.contact:
                meshes.extend(
                    (track, self.contact.robot_handles[track.name], True)
                    for track in self.contact.meshes
                )
            for track, handle, is_mapping in meshes:
                if is_mapping != self.mapping_active:
                    handle.visible = False
                    continue
                color, factor, visible = (
                    self.contact.robot_style(track)
                    if self.mapping_active
                    else (track.color, 1.0, True)
                )
                handle.color = color
                opacity = (
                    self.contact.robot_opacity.value
                    if self.mapping_active
                    else self._robot_mesh_opacity_control.value
                )
                handle.opacity = opacity * factor
                handle.visible = (
                    visible and handle.opacity > 0 and self._component_visible(track.component_name)
                )
                pose = compose_poses(self.display_pose(track.component_name), track.poses[0])
                handle.position, handle.wxyz = pose[:3], pose[3:]
                key = (track.component_name, track.link_name)
                if show_labels and key not in self._link_labels:
                    self._link_labels[key] = self._server.scene.add_label(
                        f"/link_labels/{key[0]}/{key[1]}",
                        key[1],
                        visible=False,
                    )
                if key in self._link_labels:
                    label = self._link_labels[key]
                    label.position = transform_points(pose, track.vertices.mean(axis=0)[None])[0]
                    label.visible = show_labels and handle.visible
            for overlay in self.scene.mano_overlays:
                component = overlay.component_name
                handle = self._mano_handles[component]
                pose = compose_poses(self.display_pose(component, human=True), overlay.pose)
                handle.position, handle.wxyz = pose[:3], pose[3:]
                handle.opacity = self._mano_opacity.value
                handle.visible = (
                    not self.mapping_active
                    and self._component_visible(component)
                    and self._mano_visibility_controls[f"{component}: open MANO hand"].value
                    and handle.opacity > 0
                )
            for wrist in self.scene.wrists:
                component = wrist.component_name
                visible = not self.mapping_active and self._component_visible(component)
                for name, original in (("MANO", wrist.mano_pose), ("robot", wrist.robot_pose)):
                    frame, label = self._wrist_handles[component][name]
                    display = self.display_pose(component, human=name == "MANO")
                    pose = compose_poses(display, original)
                    frame.position, frame.wxyz = pose[:3], pose[3:]
                    label.position = pose[:3] + np.array([0, 0, -0.04])
                    control = self._frame_visibility_controls[f"{component}: {name} wrist"]
                    frame.visible = label.visible = visible and control.value
            for component, (points, skeleton) in self._mano21_tracking_handles.items():
                opacity = self._robot_mano21_opacity_control.value
                visible = (
                    not self.mapping_active
                    and self._component_visible(component)
                    and opacity > 0
                    and self._mano21_tracking_visibility_controls[
                        f"{component}: MANO21 tracking frames"
                    ].value
                )
                positions = transform_points(
                    self.display_pose(component), self.scene.keypoints[component]
                )
                for handle, position in zip(points, positions, strict=True):
                    handle.visible, handle.opacity = visible, opacity
                    handle.position = position
                skeleton.points = positions[SKELETON_EDGES]
                skeleton.visible = visible
            for component, handles in self._human_mano21_handles.items():
                opacity = self._human_mano21_opacity_control.value
                visible = (
                    not self.mapping_active
                    and self._component_visible(component)
                    and opacity > 0
                    and self._human_mano21_visibility_controls[
                        f"{component}: human MANO21 keypoints"
                    ].value
                )
                positions = transform_points(
                    self.display_pose(component, human=True), self._human_points[component]
                )
                for handle, position in zip(handles, positions, strict=True):
                    handle.visible, handle.opacity = visible, opacity
                    handle.position = position
                skeleton = self._human_skeletons[component]
                skeleton.points = positions[SKELETON_EDGES]
                skeleton.visible = visible
            if self.contact:
                self.contact.render()

    def _reset_cameras(self):
        for client in self._server.get_clients().values():
            self._set_camera(client, "Palm")

    def _set_camera(self, client, view):
        if client is None:
            return
        points = []
        for track in self.scene.meshes:
            if self._component_visible(track.component_name):
                pose = compose_poses(self.display_pose(track.component_name), track.poses[0])
                points.append(transform_points(pose, track.vertices))
        for overlay in self.scene.mano_overlays:
            if self._component_visible(overlay.component_name):
                pose = compose_poses(
                    self.display_pose(overlay.component_name, human=True), overlay.pose
                )
                points.append(transform_points(pose, overlay.vertices))
        vertices = np.concatenate(points)
        center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        distance = max(0.35, float(np.ptp(vertices, axis=0).max()) * 1.5)
        direction = {"Back": (0, 1, 0), "Side": (1, 0, 0)}.get(view, (0, -1, 0))
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.position = center + np.asarray(direction) * distance
        client.camera.look_at = center
