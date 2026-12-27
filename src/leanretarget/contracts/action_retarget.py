"""Offline position targets and planning diagnostics with prescribed objects."""

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from leanretarget.contracts.reference import JOINT_UNITS, POSE_UNIT, joint_columns


@dataclass(frozen=True)
class ActionRetargetProduct:
    source_reference_id: str
    source_artifact_fingerprint: str
    robot_id: str
    robot_asset_fingerprint: str
    arrays: Mapping[str, np.ndarray]
    configuration: Mapping[str, object]
    diagnostics: Mapping[str, object]
    schema_version: str = "2"

    def __post_init__(self):
        a = self.arrays
        if self.schema_version != "2":
            raise ValueError("unsupported action retarget schema")
        for name in (
            "source_reference_id",
            "source_artifact_fingerprint",
            "robot_id",
            "robot_asset_fingerprint",
        ):
            if not getattr(self, name):
                raise ValueError(f"action product requires {name}")
        for key in (
            "state_timestamps",
            "control_timestamps",
            "controls",
            "qpos",
            "qvel",
            "object_timestamps",
            "object_part_pose",
        ):
            if not np.isfinite(a[key]).all():
                raise ValueError(f"action {key} must be finite")
        times = a["state_timestamps"]
        names, units, ranges = a["action_names"], a["action_units"], a["action_ranges"]
        if times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("action state timestamps must be increasing")
        if not np.array_equal(a["control_timestamps"], times[:-1]):
            raise ValueError("action control timestamps must equal state timestamps[:-1]")
        if len(names) == 0 or len(set(names)) != len(names) or units.shape != names.shape:
            raise ValueError("action names and units must align and names must be unique")
        if not np.isin(units, list(JOINT_UNITS)).all():
            raise ValueError("action units must be m, rad or pose_wxyz")
        # One action per robot joint. A pose joint's target is a seven-column world pose
        # [x, y, z, qw, qx, qy, qz] without range; scalar targets lie within finite ranges.
        pose = units == POSE_UNIT
        if (
            ranges.shape != (len(names), 2)
            or np.isnan(ranges).any()
            or np.any(ranges[:, 0] > ranges[:, 1])
            or not np.isfinite(ranges[~pose]).all()
            or np.any(ranges[pose] != [-np.inf, np.inf])
        ):
            raise ValueError("invalid action ranges")
        q_columns, v_columns = joint_columns(units)
        width_q = sum(c.stop - c.start for c in q_columns)
        width_v = sum(c.stop - c.start for c in v_columns)
        controls = a["controls"]
        if controls.shape != (len(times) - 1, width_q):
            raise ValueError("action controls must cover the saved timeline")
        for index, columns in enumerate(q_columns):
            values = controls[:, columns]
            if pose[index]:
                if not np.allclose(np.linalg.norm(values[:, 3:], axis=-1), 1, atol=1e-6):
                    raise ValueError("action pose targets need unit quaternions")
            elif np.any(values < ranges[index, 0]) or np.any(values > ranges[index, 1]):
                raise ValueError("action controls exceed declared ranges")
        joints = a["robot_joint_names"]
        if len(set(joints)) != len(joints):
            raise ValueError("robot joint names must be unique")
        if a["qpos"].shape != (len(times), width_q) or a["qvel"].shape != (len(times), width_v):
            raise ValueError("action robot states must align with joint names")
        mode = a["control_mode"]
        expected_mode = (
            np.where(pose, "pose", "position") if pose.any() else np.asarray("position")
        )
        if (
            mode.shape != expected_mode.shape
            or np.any(mode != expected_mode)
            or str(a["control_interpolation"]) != "zero_order_hold"
        ):
            raise ValueError("action requires position (or pose) / zero_order_hold semantics")
        if not self.diagnostics.get("scene_robot_asset_fingerprint"):
            raise ValueError("action requires its actual scene robot asset fingerprint")
        if self.diagnostics.get("object_motion") != "prescribed_mocap":
            raise ValueError("action objects must use prescribed_mocap motion")
        control_dt, sim_dt = float(a["control_dt_s"]), float(a["sim_dt_s"])
        if not np.isfinite([control_dt, sim_dt]).all() or min(control_dt, sim_dt) <= 0:
            raise ValueError("action timesteps must be finite and positive")
        if (
            not np.allclose(np.diff(times)[:-1], control_dt, atol=1e-9, rtol=0)
            or times[-1] - times[-2] > control_dt + 1e-9
        ):
            raise ValueError("action control timestep differs from timeline")
        object_times = a["object_timestamps"]
        if (
            object_times.ndim != 1
            or len(object_times) < 2
            or not np.allclose(np.diff(object_times), sim_dt, atol=1e-9, rtol=0)
            or not np.allclose(object_times[[0, -1]], times[[0, -1]], atol=1e-9, rtol=0)
        ):
            raise ValueError("action object timeline must cover all physics substeps")
        poses = a["object_part_pose"]
        if poses.shape != (len(object_times), len(a["object_part_names"]), 7):
            raise ValueError("action object poses must align with names and timeline")
        if not np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-5):
            raise ValueError("action object quaternions must be unit length")
        self._validate_reference()

    @property
    def reference_objects(self):
        """Read named object targets from single-object or indexed Explore arrays."""
        a = self.arrays
        if "reference_object_instance_ids" in a:
            ids = a["reference_object_instance_ids"]
            if (
                ids.ndim != 1 or len(ids) < 2 or ids.dtype.kind not in "US"
                or len(set(ids)) != len(ids) or np.any(ids == "")
            ):
                raise ValueError("invalid reference object instance ids")
            prefixes = [f"reference_object_{i}_" for i in range(len(ids))]
        else:
            if "reference_object_instance_id" not in a:
                raise ValueError("action lacks reference object instance ids")
            ids = [str(a["reference_object_instance_id"])]
            prefixes = ["reference_object_"]
        result = {}
        for instance_id, prefix in zip(ids, prefixes, strict=True):
            fields = ("instance_id", "asset_id", "joint_names", "joint_units",
                      "root_pose", "root_twist", "q", "dq")
            missing = [prefix + field for field in fields if prefix + field not in a]
            if missing:
                raise ValueError(f"action lacks reference object arrays: {missing}")
            record = {field: a[prefix + field] for field in fields}
            if str(record["instance_id"]) != instance_id:
                raise ValueError("saved reference object order differs from its ids")
            result[str(instance_id)] = record
        return result

    def _validate_reference(self):
        """Validate named target states independently of simulator rollout states."""
        a = self.arrays
        required = {
            "reference_source_timestamps", "reference_time_scaling_mode",
            "reference_robot_joint_names", "reference_robot_joint_units",
            "reference_robot_q", "reference_robot_dq",
        }
        missing = required - a.keys()
        if missing:
            raise ValueError(f"action v2 lacks reference arrays: {sorted(missing)}")
        n = len(a["state_timestamps"])
        records = [("robot", {
            field: a[f"reference_robot_{field}"]
            for field in ("joint_names", "joint_units", "q", "dq")
        }), *self.reference_objects.items()]
        for role, record in records:
            names = record["joint_names"]
            units = record["joint_units"]
            allowed = list(JOINT_UNITS) if role == "robot" else ["m", "rad"]
            if (
                names.ndim != 1 or len(set(names)) != len(names)
                or names.dtype.kind not in "US" or np.any(names == "")
                or units.shape != names.shape or not np.isin(units, allowed).all()
            ):
                raise ValueError(f"invalid reference {role} joint names or units")
            for field, columns in zip(("q", "dq"), joint_columns(units)):
                values = record[field]
                width = sum(c.stop - c.start for c in columns)
                if values.shape != (n, width) or not np.isfinite(values).all():
                    raise ValueError(f"invalid reference {role} {field}")
        if set(a["reference_robot_joint_names"]) != set(a["robot_joint_names"]):
            raise ValueError("reference robot joints differ from action robot joints")
        for record in self.reference_objects.values():
            for field in ("instance_id", "asset_id"):
                value = record[field]
                if value.shape != () or value.dtype.kind not in "US" or not str(value):
                    raise ValueError(f"invalid reference object {field}")
            for field, width in (("pose", 7), ("twist", 6)):
                values = record[f"root_{field}"]
                if values.shape != (n, width) or not np.isfinite(values).all():
                    raise ValueError(f"invalid reference object root {field}")
            if not np.allclose(
                np.linalg.norm(record["root_pose"][:, 3:], axis=-1), 1, atol=1e-5
            ):
                raise ValueError("reference object quaternions must be unit length")
        times = a["reference_source_timestamps"]
        if times.shape != (n,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("invalid reference source timestamps")
        mode = a["reference_time_scaling_mode"]
        if mode.shape != () or str(mode) not in {"none", "upstream_episode"}:
            raise ValueError("invalid saved reference time scaling mode")
        if str(mode) == "none" and not np.allclose(times, a["state_timestamps"], atol=1e-9, rtol=0):
            raise ValueError("unscaled reference must preserve source timestamps")

    def validate_source(self, reference, fingerprint):
        if (
            self.source_reference_id != reference.reference_id
            or self.source_artifact_fingerprint != fingerprint
            or self.robot_id != reference.robot_id
            or self.robot_asset_fingerprint != reference.robot_asset_fingerprint
        ):
            raise ValueError("action source reference or robot asset mismatch")
        a = self.arrays
        times = a["reference_source_timestamps"]
        if (
            times[0] < reference.timestamps[0] - 1e-9
            or times[-1] > reference.timestamps[-1] + 1e-9
        ):
            raise ValueError("saved reference time mapping exceeds its source")
        joints = {
            name: unit for c in reference.components.values()
            for name, unit in zip(c.joint_names, c.joint_units, strict=True)
        }
        saved = dict(zip(
            a["reference_robot_joint_names"], a["reference_robot_joint_units"], strict=True
        ))
        if saved != joints:
            raise ValueError("saved reference robot names or units differ from source")
        if set(self.reference_objects) != set(reference.objects):
            raise ValueError("saved reference objects differ from source")
        for instance_id, record in self.reference_objects.items():
            obj = reference.objects[instance_id]
            if (
                obj.asset_id != str(record["asset_id"])
                or tuple(record["joint_names"]) != obj.joint_names
            ):
                raise ValueError("saved reference object differs from source")
