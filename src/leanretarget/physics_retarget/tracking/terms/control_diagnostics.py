"""Separate virtual target excursions from physical joint and effort limits."""

import xml.etree.ElementTree as ET

import numpy as np
import torch


def append_effort_sensors(root):
    """Expose actuator output and aggregate joint effort through UniSim's sensor API."""
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    for actuator in root.find("actuator"):
        joint = actuator.get("joint")
        if joint is None:
            continue
        ET.SubElement(sensor, "actuatorfrc", {
            "name": f"control_actuator_force_{joint}", "actuator": actuator.get("name"),
        })
        ET.SubElement(sensor, "jointactuatorfrc", {
            "name": f"control_joint_force_{joint}", "joint": joint,
        })


class PositionControlDiagnostics:
    """Control-boundary samples in physical units, grouped by translation/rotation/hand."""

    def __init__(self, model, program, *, device):
        from leanretarget.contracts.reference import POSE_UNIT, joint_columns

        # The actuated joints; a pose joint is driven by its servo and has no actuator.
        q_columns, _ = joint_columns(program.robot_joint_units)
        actuated = [
            i for i, unit in enumerate(program.robot_joint_units) if unit != POSE_UNIT
        ]
        names = [program.robot_joint_names[i] for i in actuated]
        units = [program.robot_joint_units[i] for i in actuated]
        self.columns = torch.as_tensor([q_columns[i].start for i in actuated], device=device)
        joints = np.array([model.joint(name).id for name in names])

        def as_tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=device)

        from leanretarget.physics_retarget.tracking.terms.control import actuator_indices

        # A parked hand's actuators are outside the program's joints.
        actuators = actuator_indices(model, names)
        self.ctrl_range = as_tensor(model.actuator_ctrlrange[actuators])
        self.joint_range = as_tensor(np.where(
            model.jnt_limited[joints, None], model.jnt_range[joints], [-np.inf, np.inf],
        ))
        wrist = set(program.robot_joint_groups["wrist"])
        hand = set(program.robot_joint_groups["hand"])
        self.groups = {
            "wrist_translation": [i for i, n in enumerate(names) if n in wrist and units[i] == "m"],
            "wrist_rotation": [i for i, n in enumerate(names) if n in wrist and units[i] == "rad"],
            "hand": [i for i, n in enumerate(names) if n in hand],
        }
        self.effort_sensors = {
            kind: tuple(f"control_{kind}_force_{name}" for name in names)
            for kind in ("actuator", "joint")
        }
        available = {model.sensor(i).name for i in range(model.nsensor)}
        self.sensor_names = tuple(n for names in self.effort_sensors.values() for n in names)
        # Historical scenes have no effort sensors. New scenes always include them.
        if not set(self.sensor_names) <= available:
            self.sensor_names = ()
        self.effort_ranges = {
            "actuator": (
                as_tensor(model.actuator_forcerange[actuators]),
                model.actuator_forcelimited[actuators],
            ),
            "joint": (as_tensor(model.jnt_actfrcrange[joints]), model.jnt_actfrclimited[joints]),
        }
        # Device index and bound tensors per group: the captured step cannot upload
        # NumPy indices or limits on every use.
        self._columns = {
            group: torch.as_tensor(columns, dtype=torch.long, device=device)
            for group, columns in self.groups.items()
        }
        self._bounds = {}
        for kind, ranges, limited in (
            ("actuator", model.actuator_forcerange, model.actuator_forcelimited),
            ("joint", model.jnt_actfrcrange[joints], model.jnt_actfrclimited[joints]),
        ):
            for group, columns in self.groups.items():
                bounded = [i for i in columns if limited[i]]
                if bounded:
                    low, high = as_tensor(np.asarray(ranges)[bounded]).unbind(-1)
                    self._bounds[(kind, group)] = (
                        torch.as_tensor(bounded, dtype=torch.long, device=device), low, high,
                    )

    def _metric_tensors(self, targets, q, values):
        """Read post-step q and effort; excursions of targets alone are not violations."""
        targets, q = targets[:, self.columns], q[:, self.columns]
        outside = torch.maximum(
            self.ctrl_range[:, 0] - targets, targets - self.ctrl_range[:, 1],
        ).clamp_min(0)
        penetration = torch.maximum(
            self.joint_range[:, 0] - q, q - self.joint_range[:, 1],
        ).clamp_min(0)
        effort = {
            kind: torch.cat([values[n].reshape(q.shape[0], 1) for n in names], dim=1)
            for kind, names in self.effort_sensors.items()
        } if self.sensor_names else {}
        metrics = {}
        for group, columns in self.groups.items():
            if not columns:
                continue
            index = self._columns[group]
            prefix = f"Train/Control/{group}"
            metrics[f"{prefix}/target_outside_nominal_fraction"] = (
                outside[:, index] > 0
            ).float().mean()
            for name, value in (
                ("target_outside_nominal", outside),
                ("target_error", targets - q),
                ("joint_limit_penetration", penetration),
                *((f"{kind}_effort", force) for kind, force in effort.items()),
            ):
                selected = value[:, index]
                metrics[f"{prefix}/{name}_step_rms_mean"] = selected.square().mean().sqrt()
                metrics[f"{prefix}/{name}_step_abs_max_mean"] = selected.abs().max()
            for kind, force in effort.items():
                bounds = self._bounds.get((kind, group))
                if bounds is None:
                    continue
                bounded, low, high = bounds
                # Within 5% of either limit, relative to that limit's magnitude.
                near = (force[:, bounded] <= low + 0.05 * low.abs()) | (
                    force[:, bounded] >= high - 0.05 * high.abs()
                )
                metrics[f"{prefix}/{kind}_effort_near_limit_fraction"] = near.float().mean()
        return metrics

    def metrics(self, targets, q, values):
        metrics = self._metric_tensors(targets, q, values)
        # One host transfer for all scalar diagnostics.
        scalars = torch.stack(tuple(metrics.values())).detach().cpu().tolist()
        return dict(zip(metrics, scalars, strict=True))

    def log(self, targets, q, values, log):
        """Publish the diagnostics through one step log (no transfer when captured)."""
        metrics = self._metric_tensors(targets, q, values)
        log.stack(tuple(metrics), torch.stack(tuple(metrics.values())))
