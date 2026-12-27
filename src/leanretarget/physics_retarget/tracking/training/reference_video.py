"""Method-local kinematic ghosts and pre-autoreset video snapshots."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceOverlayOptions:
    """RGBA alpha is opacity; off preserves the ordinary playback path."""

    mode: str = "off"
    robot_rgba: tuple[float, ...] = (0.0, 1.0, 1.0, 0.3)
    object_rgba: tuple[float, ...] = (0.0, 1.0, 0.2, 0.45)
    terminal_hold_s: float = 0.75

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> ReferenceOverlayOptions:
        unknown = set(value) - {"mode", "robot_rgba", "object_rgba", "terminal_hold_s"}
        if unknown:
            raise ValueError(f"unknown video.reference_overlay options: {sorted(unknown)}")
        options = cls(**value)
        if options.mode not in {"off", "object", "robot_object"}:
            raise ValueError("video.reference_overlay.mode must be off, object or robot_object")
        for name in ("robot_rgba", "object_rgba"):
            rgba = getattr(options, name)
            if (
                not isinstance(rgba, (list, tuple))
                or len(rgba) != 4
                or any(
                    isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1
                    for x in rgba
                )
            ):
                raise ValueError(f"video.reference_overlay.{name} must be four values in [0, 1]")
        hold = options.terminal_hold_s
        if (
            isinstance(hold, bool)
            or not isinstance(hold, (int, float))
            or not math.isfinite(hold)
            or hold < 0
        ):
            raise ValueError("video.reference_overlay.terminal_hold_s must be finite and >= 0")
        return options


class ReferenceVideo:
    """Capture paired actual/reference states without changing simulation state.

    The task calls capture after physics/reward and immediately after installing
    reset state.
    Only the dedicated recording environment installs this hook.
    """

    def __init__(self, environment, options: ReferenceOverlayOptions):
        import mujoco
        import numpy as np
        from unilab.visualization.playback_session import SnapshotPlaybackSession

        self.environment = environment
        self.options = options
        program = environment._program
        self.model = model = mujoco.MjModel.from_xml_path(str(program.scene_xml))
        self.data = mujoco.MjData(model)
        from leanretarget.physics_retarget.tracking.terms.joint_layout import model_columns

        # q-layout columns: a pose joint's seven, one per scalar joint.
        self.robot_q = np.array(model_columns(model, program.robot_joint_names)[0], dtype=int)
        self.object_q = np.array(
            [model.joint(name).qposadr[0] for name in program.object_joint_names], dtype=int
        )
        self.object_root_q = np.array([
            np.arange(int(model.joint(name).qposadr[0]), int(model.joint(name).qposadr[0]) + 7)
            for name in program.object_root_joints
        ]).reshape(-1)

        # Label body subtrees once. Static world geoms (table, floor) stay absent.
        robot_roots = set()
        for name in program.robot_joint_names:
            body = int(model.jnt_bodyid[model.joint(name).id])
            while model.body_parentid[body] != 0:
                body = int(model.body_parentid[body])
            robot_roots.add(body)
        object_roots = {model.body(name).id for name in program.object_root_bodies}
        owners = [None] * model.nbody
        for body in range(1, model.nbody):
            owners[body] = (
                "object"
                if body in object_roots
                else "robot"
                if body in robot_roots
                else owners[model.body_parentid[body]]
            )
        self.geoms = []
        for geom in range(model.ngeom):
            owner = owners[model.geom_bodyid[geom]]
            if owner is None or (owner == "robot" and options.mode == "object"):
                continue
            # Sharpa uses visual group 1; Wuji and objects use 2. Collisions use 3.
            if (
                model.geom_group[geom] not in (1, 2)
                or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
            ):
                continue
            mesh = model.mesh(int(model.geom_dataid[geom])).name
            rgba = options.object_rgba if owner == "object" else options.robot_rgba
            self.geoms.append((geom, mesh, tuple(rgba)))
        for owner in ("object", "robot"):
            if owner == "robot" and options.mode == "object":
                continue
            if not any(owners[model.geom_bodyid[g]] == owner for g, _, _ in self.geoms):
                raise ValueError(
                    f"reference overlay found no {owner} visual meshes in groups 1 or 2"
                )

        count = environment.num_envs
        self.indices = np.zeros(count, dtype=int)
        self.episodes = np.zeros(count, dtype=int)
        self.reset_steps = np.zeros(count, dtype=int)
        self.reset_starts = np.zeros(count, dtype=int)
        self.control_steps = 0
        self.overlays = None
        self.labels = []
        self._bad_frame_rows = np.zeros(count, dtype=bool)
        self._last_physics_state = None
        self.session = SnapshotPlaybackSession(
            environment, frame_state_getter=self._frame_state,
            overlay_getter=lambda: self.overlays,
        )

    def _frame_state(self):
        state = self.environment.get_physics_state_snapshot().copy()
        # Hold only failed tiles; healthy environments retain their current frame.
        if self._bad_frame_rows.any():
            state[self._bad_frame_rows] = self._last_physics_state[self._bad_frame_rows]
        self._last_physics_state = state.copy()
        return state

    def capture(self, indices, *, reset_ids=None, point_errors=None, termination=None):
        """Copy the displayed phase and diagnostics while their physics is live."""
        import numpy as np
        import torch

        env = self.environment
        if reset_ids is None:
            self.control_steps += 1
            self.indices[:] = indices
            self._bad_frame_rows[:] = (termination or {}).get("non_finite_observation", False)
            if self._bad_frame_rows.all() or (
                self._bad_frame_rows.any() and self._last_physics_state is None
            ):
                return
        else:
            self._bad_frame_rows[:] = False
            self.indices[reset_ids] = indices
            self.episodes[reset_ids] += 1
            self.reset_steps[reset_ids] = self.control_steps
            self.reset_starts[reset_ids] = indices
            point_errors = np.linalg.norm(
                env._point_residuals(torch.as_tensor(self.indices, device=env.device))
                .cpu()
                .numpy()
                .reshape(env.num_envs, -1, 3),
                axis=-1,
            ).mean(axis=-1)
        reference = {
            name: value.cpu().numpy()
            for name, value in env._reference_state(
                torch.as_tensor(self.indices, device=env.device)
            ).items()
        }
        self.overlays = [self._ghosts(reference, index) for index in range(env.num_envs)]
        rows = []
        terminal = False
        for index in range(env.num_envs):
            reasons = (
                [name for name, mask in termination.items() if mask[index]]
                if termination is not None
                else []
            )
            terminal |= bool(reasons)
            status = ""
            if reasons:
                status = "TERMINATED: " + ", ".join(reasons)
            elif self.control_steps - self.reset_steps[index] < env._program.task_fps * 0.5:
                status = f"RESET / RSI start {self.reset_starts[index]}"
            rows.append(
                (
                    f"Env {index} | episode {self.episodes[index]} | "
                    f"reference frame {self.indices[index]}",
                    f"Keypoint mean {point_errors[index]:.4f} m / threshold "
                    f"{env._program.root_drop_limit_m:.4f} m  {status}",
                    bool(reasons),
                )
            )
        label = (self.control_steps / env._program.task_fps, rows, terminal)
        # Repeated snapshots add video time only: no policy, physics or curriculum steps.
        copies = 1 + (
            round(self.options.terminal_hold_s * env._program.task_fps) if terminal else 0
        )
        for _ in range(copies):
            self.session.snapshot()
            self.labels.append(label)

    def _ghosts(self, reference, index):
        import mujoco
        import numpy as np
        from unisim.backend.base import DebugPrimitive

        model, data = self.model, self.data
        data.qpos[:] = model.qpos0
        data.qpos[self.robot_q] = reference["robot_q"][index]
        data.qpos[self.object_q] = reference["object_q"][index]
        data.qpos[self.object_root_q] = reference["object_root_pose"][index].reshape(-1)
        mujoco.mj_kinematics(model, data)
        result = []
        for geom, mesh, rgba in self.geoms:
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, data.geom_xmat[geom])
            result.append(
                DebugPrimitive(
                    kind="ghost_geom",
                    mesh_asset=mesh,
                    pos=tuple(data.geom_xpos[geom]),
                    quat=tuple(quat),
                    size=(1.0,),
                    rgba=rgba,
                )
            )
        return result

    def annotate(self, index, frame):
        """Draw text in image space; the offline renderer ignores text primitives."""
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        sim_time, rows, terminal = self.labels[index]
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=18)
        draw.rectangle((0, 0, image.width, 58 + 48 * len(rows)), fill=(18, 22, 28))
        legend = [("Actual: original colors", (235, 235, 235))]
        if self.options.mode == "robot_object":
            legend.append(
                ("Reference robot", tuple(int(x * 255) for x in self.options.robot_rgba[:3]))
            )
        legend.append(
            ("Reference object", tuple(int(x * 255) for x in self.options.object_rgba[:3]))
        )
        x = 12
        for text, color in legend:
            draw.text((x, 8), text, font=font, fill=color)
            x += draw.textlength(text, font=font) + 28
        clock = f"Simulation time {sim_time:.3f} s"
        if terminal:
            clock += " | terminal hold (simulation paused)"
        draw.text((12, 32), clock, font=font, fill="white")
        for row, (phase, diagnostic, failed) in enumerate(rows):
            draw.text((12, 58 + 48 * row), phase, font=font, fill="white")
            draw.text(
                (12, 80 + 48 * row),
                diagnostic,
                font=font,
                fill=(255, 170, 100) if failed else (225, 225, 225),
            )
        return np.asarray(image)
