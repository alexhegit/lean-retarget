"""Domain randomization for the native TRACKING task; gravity comes from the scene."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from leanretarget.fields import boolean, mapping

PHYSICAL_RANDOMIZATION_FIELDS = (
    "material",
    "object_mass",
    "object_com",
    "actuator_gains",
    "joint_damping",
    "joint_armature",
    "joint_frictionloss",
    "object_force",
    "object_disturbance",
)
# Observation terms live in the observation contract; action lag is parsed here.
OBSERVATION_RANDOMIZATION_FIELDS = ("observation_noise", "observation_bias", "observation_lag")
DISTURBANCE_AMPLITUDES = ("linear_acceleration_std_m_s2", "angular_acceleration_std_rad_s2")
CONTACT_PAIRS = ("hand_object", "object_table")
FRICTION_COMPONENTS = ("sliding", "torsional", "rolling")


def phase_six_contract_from_profile(profile: Mapping[str, object]) -> dict[str, object]:
    """Validate and detach the method-private physical randomization recipe."""
    dr = dict(mapping(profile.get("domain_randomization"), "domain_randomization"))
    # Task specs written before this term existed trained without it.
    dr.setdefault("object_disturbance", {
        "enabled": False, "schedule": "step",
        **{name: 0.0 for name in DISTURBANCE_AMPLITUDES},
    })
    fields = set(PHYSICAL_RANDOMIZATION_FIELDS)
    if set(dr) - {*OBSERVATION_RANDOMIZATION_FIELDS, "action_lag"} != fields:
        raise ValueError("domain randomization fields changed")
    action_lag = _action_lag_contract(dr.get("action_lag"))
    dr = {name: dict(mapping(dr[name], name)) for name in fields}
    schedules = {}
    for name, config in dr.items():
        step = name in ("object_force", "object_disturbance")
        allowed = {"step"} if step else {"init", "reset"}
        schedule = config.pop("schedule")
        if schedule not in allowed:
            raise ValueError(f"{name}.schedule must be one of {sorted(allowed)}")
        schedules[name] = schedule
    material = dr["material"]
    if set(material) != {"enabled", *CONTACT_PAIRS}:
        raise ValueError("material requires enabled and contact-pair ranges " + str(CONTACT_PAIRS))
    range_fields = [f"{friction}_range" for friction in FRICTION_COMPONENTS]
    pairs = {}
    for pair in CONTACT_PAIRS:
        ranges = _exact_mapping(material[pair], f"material.{pair}", set(range_fields))
        pairs[pair] = {
            name: list(_positive_range(ranges[name], f"material.{pair}.{name}"))
            for name in range_fields
        }
    result = {
        "material": {"enabled": boolean(material["enabled"], "material.enabled"), **pairs},
        "object_mass": _enabled_ranges(
            dr["object_mass"], "object_mass", {"scale_range", "inertia_scale_range"}
        ),
        "actuator_gains": _enabled_ranges(
            dr["actuator_gains"],
            "actuator_gains",
            {
                "stiffness_scale_range",
                "dampratio_scale_range",
            },
        ),
    }
    for name in ("joint_damping", "joint_armature", "joint_frictionloss"):
        config = dict(mapping(dr[name], name))
        groups = config.pop("groups")
        if not isinstance(groups, list) or not groups or len(set(groups)) != len(groups):
            raise ValueError(f"{name}.groups must be a nonempty unique list")
        if set(groups) - {"wrist", "hand"}:
            raise ValueError(f"{name}.groups must select wrist and/or hand")
        result[name] = {**_enabled_ranges(config, name, {"scale_range"}), "groups": groups}
    com = mapping(dr["object_com"], "object_com")
    if set(com) != {"enabled", "half_range_m", "relative_half_range", "max_half_range_m"}:
        raise ValueError("object_com fields changed")
    result["object_com"] = {
        "enabled": boolean(com["enabled"], "object_com.enabled"),
        "half_range_m": None
        if com["half_range_m"] is None
        else _vector(com["half_range_m"], "CoM half range"),
        "relative_half_range": _nonnegative(com["relative_half_range"], "CoM relative half range"),
        "max_half_range_m": _nonnegative(com["max_half_range_m"], "CoM maximum half range"),
    }
    force = mapping(dr["object_force"], "object_force")
    common = {"enabled", "only_when_lifted", "body_name", "interval_s", "duration_steps"}
    if set(force) == common | {"linear_acceleration", "angular_acceleration"}:
        amplitude = {}
        for name, unit in (("linear_acceleration", "g"), ("angular_acceleration", "rad_s2")):
            values = mapping(force[name], name)
            if set(values) != {f"std_{unit}", f"max_{unit}"}:
                raise ValueError(f"object_force.{name} requires std_{unit} and max_{unit}")
            amplitude[name] = {key: _nonnegative(value, key) for key, value in values.items()}
    else:
        raise ValueError("object_force requires acceleration groups; do not mix old force ranges")
    if force["body_name"] is not None and not isinstance(force["body_name"], str):
        raise ValueError("object_force.body_name must be a body name or null")
    duration = _step(force["duration_steps"], "force duration_steps")
    if duration == 0:
        raise ValueError("force duration_steps must be positive")
    result["object_force"] = {
        "enabled": boolean(force["enabled"], "object_force.enabled"),
        "only_when_lifted": boolean(force["only_when_lifted"], "object_force.only_when_lifted"),
        "body_name": force["body_name"],
        **amplitude,
        "interval_s": list(_positive_range(force["interval_s"], "force interval")),
        "duration_steps": duration,
    }
    disturbance = _exact_mapping(
        dr["object_disturbance"], "object_disturbance", {"enabled", *DISTURBANCE_AMPLITUDES}
    )
    result["object_disturbance"] = {
        "enabled": boolean(disturbance["enabled"], "object_disturbance.enabled"),
        **disturbance_amplitudes(disturbance),
    }
    if disturbance["enabled"] and force["enabled"] and force["body_name"] is not None:
        raise ValueError(
            "object_continuous_disturbance acts on object roots; set object_push.body_name=null"
        )
    for name, config in result.items():
        config["schedule"] = schedules[name]
    result["action_lag"] = action_lag
    return {"domain_randomization": result}


def disturbance_amplitudes(value: Mapping[str, object]) -> dict[str, float]:
    """The two standard deviations of a held object disturbance."""
    return {name: _nonnegative(value[name], name) for name in DISTURBANCE_AMPLITUDES}


def object_support_sensors_required(contract: Mapping[str, object]) -> bool:
    """Lift gating needs object/static-support contact sensors; otherwise none are authored."""
    force = contract["domain_randomization"]["object_force"]
    return bool(force["enabled"] and force["only_when_lifted"])


def group_friction(geom_friction: np.ndarray, ids: np.ndarray, label: str) -> np.ndarray | None:
    """One nominal friction triple per group; pair sampling is wrong for mixed groups."""
    if not len(ids):
        return None
    values = np.asarray(geom_friction)[ids]
    if not np.allclose(values, values[0], rtol=1e-6, atol=0.0):
        raise ValueError(
            f"{label} geoms have different nominal friction; contact-pair sampling requires "
            "one value per robot, object and table group"
        )
    return values[0]


def contact_pair_friction(robot, object_, table, hand_object, object_table):
    """Map sampled contact-pair friction onto robot, object and table geoms.

    MuJoCo takes the larger friction of two equal-priority geoms. Each pair's
    effective value is its nominal (the larger group nominal) times its multiplier;
    writing robot=P_ho, object=min(P_ho, P_ot), table=P_ot makes both pair maxima
    equal their independent samples. Multipliers broadcast over the component axis.
    """
    import torch

    hand_pair = torch.maximum(robot, object_) * hand_object
    table_pair = torch.maximum(object_, table) * object_table
    return hand_pair, torch.minimum(hand_pair, table_pair), table_pair


def sample_acceleration(count, std, maximum, *, device, rng):
    """Uniform sphere direction times a clipped half-normal magnitude."""
    import torch

    if std == 0 or maximum == 0:
        return torch.zeros((count, 3), device=device)
    direction = torch.randn((count, 3), device=device, generator=rng)
    norm = direction.norm(dim=-1, keepdim=True)
    direction = direction / norm.clamp_min(torch.finfo(direction.dtype).tiny)
    direction = torch.where(norm == 0, direction.new_tensor([1, 0, 0]), direction)
    magnitude = torch.randn((count, 1), device=device, generator=rng).abs()
    return direction * (magnitude * std).clamp_max(maximum)


def composite_inertia(masses, principal_inertias, centers, inertial_quaternions):
    """World inertia about the whole object's CoM at its current configuration."""
    import torch

    from leanretarget.physics_retarget.tracking.terms.tensor_math import rotate_vectors_wxyz

    eye = torch.eye(3, device=centers.device, dtype=centers.dtype)
    # Rows are the three inertial principal axes expressed in world coordinates.
    axes = rotate_vectors_wxyz(inertial_quaternions[..., None, :], eye)
    link_inertia = (axes.transpose(-1, -2) * principal_inertias[..., None, :]) @ axes
    center = (masses[..., None] * centers).sum(dim=1) / masses.sum(dim=1, keepdim=True)
    offset = centers - center[:, None, :]
    parallel_axis = offset.square().sum(-1)[..., None, None] * eye
    parallel_axis = parallel_axis - offset[..., :, None] * offset[..., None, :]
    return (link_inertia + masses[..., None, None] * parallel_axis).sum(dim=1)




def _action_lag_contract(value: object) -> dict[str, object]:
    if value is None:
        return {"enabled": False, "schedule": "step", "range_steps": [0, 1]}
    config = mapping(value, "action_lag")
    if set(config) != {"enabled", "schedule", "range_steps"}:
        raise ValueError("action_lag requires enabled, schedule and range_steps")
    if config["schedule"] != "step":
        raise ValueError("action_lag.schedule must be step")
    bounds = config["range_steps"]
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("action_lag.range_steps must contain two integer bounds")
    lo, hi = (_step(bound, "action_lag bound") for bound in bounds)
    if lo > hi:
        raise ValueError("action_lag.range_steps must be ordered")
    return {
        "enabled": boolean(config["enabled"], "action_lag.enabled"),
        "schedule": "step", "range_steps": [lo, hi],
    }


class ActionLag:
    """Delay complete joint commands by an integer number of control steps."""

    def __init__(self, num_envs, num_joints, range_steps, *, device, rng):
        import torch

        self._lo, self._hi = range_steps
        self._history = torch.zeros((num_envs, self._hi + 1, num_joints), device=device)
        self._rows = torch.arange(num_envs, device=device)
        self._cursor = 0
        self._rng = rng

    def reset(self, rows, initial_targets):
        # All slots receive this episode's initial command, never stale/zero targets.
        self._history[rows] = initial_targets[:, None, :]

    def apply(self, targets):
        import torch

        self._history[:, self._cursor] = targets
        delays = torch.randint(
            self._lo, self._hi + 1, (len(targets),), device=targets.device, generator=self._rng
        )
        applied = self._history[self._rows, (self._cursor - delays) % (self._hi + 1)]
        self._cursor = (self._cursor + 1) % (self._hi + 1)
        return applied


def object_body_extents(model, body_ids: np.ndarray) -> np.ndarray:
    """Union each link's compiled geom bounds in its body-local coordinates."""
    import itertools

    import mujoco

    signs = np.asarray(list(itertools.product((-1, 1), repeat=3)))
    extents = np.zeros((len(body_ids), 3))
    for row, body in enumerate(body_ids):
        points = []
        for geom in np.flatnonzero(model.geom_bodyid == body):
            center, half = model.geom_aabb[geom].reshape(2, 3)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
            points.append((center + signs * half) @ rotation.reshape(3, 3).T + model.geom_pos[geom])
        if points:
            vertices = np.concatenate(points)
            extents[row] = vertices.max(axis=0) - vertices.min(axis=0)
    return extents


def _nominal_table(default, *, tail_ndim: int) -> np.ndarray:
    """Return the per-column default table of an entity write binding.

    A materialized pool reports live per-environment defaults with a leading
    environment axis. Bindings are created before any randomization is staged,
    so every row is nominal and the first row is the table.
    """
    values = np.asarray(default, dtype=np.float64)
    return values[0] if values.ndim == tail_ndim + 2 else values


def _bind_friction(entities):
    """Bind every collision geom of the entities as one friction group.

    Returns ``(entity, local geom ids, columns in the group, nominal table)`` per
    entity; the group's value columns follow entity order, then geom order.
    """
    bindings = []
    start = 0
    for entity in entities:
        ids = np.arange(len(entity.geom_names), dtype=np.intp)
        if not len(ids):
            continue
        _, default = entity.bind_geom_friction_write(ids, term_name="material")
        bindings.append((
            entity, ids, slice(start, start + len(ids)), _nominal_table(default, tail_ndim=1),
        ))
        start += len(ids)
    return tuple(bindings)


def _bind_object_bodies(entity, group, positions, nominal):
    """Bind the object's bodies and collect their nominal mass, inertia and CoM."""
    ids, found = entity.find_bodies(list(group), preserve_order=True)
    columns = np.asarray([positions[name] for name in found], dtype=np.intp)
    for field in ("body_mass", "body_inertia", "body_ipos"):
        _, default = getattr(entity, f"bind_{field}_write")(
            np.asarray(ids, dtype=np.intp), term_name=field
        )
        nominal[field][columns] = _nominal_table(
            default, tail_ndim=len(nominal[field].shape) - 1
        )
    return entity, np.asarray(ids, dtype=np.intp), columns


def object_force_disturbance_terms(contract: Mapping[str, object], mode: str) -> tuple:
    """Only request backend capabilities for channels with nonzero amplitude."""
    from unisim.dr.interval import INTERVAL_TERM_BODY_FORCE, INTERVAL_TERM_BODY_TORQUE

    config = contract["domain_randomization"]["object_force"]
    if mode != "training" or not config["enabled"]:
        return ()
    terms = []
    for name, unit, term in (
        ("linear_acceleration", "g", INTERVAL_TERM_BODY_FORCE),
        ("angular_acceleration", "rad_s2", INTERVAL_TERM_BODY_TORQUE),
    ):
        if config[name][f"std_{unit}"] > 0 and config[name][f"max_{unit}"] > 0:
            terms.append(term)
    return tuple(terms)


class NativeRandomization:
    """Sample init/reset physics from nominal values; keep episode clocks separate.

    Nominal tables and write targets come from UniLab entity bindings, so the
    recipe addresses joints, bodies and geoms by scene name on every backend.
    """

    def __init__(
        self,
        contract: Mapping[str, object],
        *,
        num_envs: int,
        control_dt: float,
        device,
        robot,
        objects,
        supports,
        object_body_names: tuple[str, ...],
        object_body_groups: tuple[tuple[str, ...], ...],
        joint_groups: Mapping[str, tuple[str, ...]],
        body_iquat: np.ndarray,
        dof_armature: np.ndarray,
        dof_inertia: np.ndarray,
        actuator_dof_ids: np.ndarray,
        object_body_extents: np.ndarray,
        mode: str,
        rng: np.random.Generator,
        playback_disturbance: Mapping[str, float] | None = None,
    ) -> None:
        import torch

        if mode not in {"training", "evaluation", "playback_final"}:
            raise ValueError("randomization mode must be training, evaluation, or playback_final")
        self._contract = contract
        self._num_envs = num_envs
        self._control_dt = control_dt
        self._device = torch.device(device)
        self._mode = mode
        self._rng = rng
        self._robot = robot
        objects = tuple(objects)
        self._actuator_dofs = torch.as_tensor(
            np.asarray(actuator_dof_ids, dtype=np.intp), device=self._device
        )
        dr = contract["domain_randomization"]
        # Training takes the recipe's disturbance; playback only one it is given.
        disturbance = playback_disturbance if mode == "playback_final" else None
        if mode == "training" and dr.get("object_disturbance", {}).get("enabled"):
            disturbance = dr["object_disturbance"]
        self._disturbance = None if disturbance is None else disturbance_amplitudes(disturbance)
        if self._disturbance is not None and not any(self._disturbance.values()):
            self._disturbance = None
        if (
            not object_body_groups or any(not group for group in object_body_groups)
            or sorted(name for group in object_body_groups for name in group)
            != sorted(object_body_names)
        ):
            raise ValueError("object body groups must partition object bodies")
        # Object bodies keep one column each across every object, in body order.
        positions = {name: column for column, name in enumerate(object_body_names)}
        self._object_groups = tuple(
            tuple(positions[name] for name in group) for group in object_body_groups
        )
        self._object_count = len(object_body_groups)
        shape = (num_envs,) if self._object_count == 1 else (num_envs, self._object_count)
        self._next_force = np.zeros(shape, dtype=np.int64)
        self._force_until = np.zeros(shape, dtype=np.int64)
        com = dr["object_com"]
        self._com_half_range = (
            np.asarray(com["half_range_m"])
            if com.get("half_range_m") is not None
            else np.minimum(
                np.asarray(object_body_extents) * com.get("relative_half_range", 0),
                com.get("max_half_range_m", 0),
            )
        )
        self._reset_terms = set()
        self._scheduled_terms = {"init": set(), "reset": set()}
        self._initialized = np.zeros(num_envs, dtype=bool)
        # Device mirror of ``_initialized`` for fixed-shape reset selections.
        self._initialized_rows = torch.zeros(num_envs, dtype=torch.bool, device=self._device)
        # Bindings exist only for training; other modes never stage model updates.
        self._friction = {"robot": (), "object": (), "table": ()}
        self._group_friction = None
        self._object_bodies = ()
        self._joints = {"joint_damping": None, "joint_armature": None, "joint_frictionloss": None}
        self._gains = None
        object_nominal = {
            "body_mass": np.zeros(len(object_body_names)),
            "body_inertia": np.zeros((len(object_body_names), 3)),
            "body_ipos": np.zeros((len(object_body_names), 3)),
        }
        if mode == "training":
            for key, terms in {
                "material": ("geom_friction",),
                "object_mass": ("body_mass", "body_inertia"),
                "object_com": ("body_ipos",),
                "actuator_gains": ("kp", "kd"),
                "joint_damping": ("dof_damping",),
                "joint_armature": ("dof_armature",),
                "joint_frictionloss": ("dof_frictionloss",),
            }.items():
                if dr[key]["enabled"]:
                    self._reset_terms.update(terms)
                    self._scheduled_terms[dr[key].get("schedule", "reset")].add(key)
        if mode == "training" or self._disturbance is not None:
            # One (entity, local body ids, object-body columns) binding per object.
            self._object_bodies = tuple(
                _bind_object_bodies(entity, group, positions, object_nominal)
                for entity, group in zip(objects, object_body_groups, strict=True)
            )
        if mode == "training":
            if dr["material"]["enabled"]:
                self._friction = {
                    "robot": _bind_friction((robot,)),
                    "object": _bind_friction(objects),
                    "table": _bind_friction((supports,)),
                }
                tables = {
                    group: np.concatenate([binding[3] for binding in bindings])
                    if bindings else np.zeros((0, 3))
                    for group, bindings in self._friction.items()
                }
                self._group_friction = {
                    group: group_friction(table, np.arange(len(table)), group)
                    for group, table in tables.items()
                }
                if self._group_friction["robot"] is None or self._group_friction["object"] is None:
                    raise ValueError("material randomization requires robot and object geoms")
                if self._group_friction["table"] is None:
                    # Without static supports only the hand-object pair (and object-object) exists.
                    self._group_friction["table"] = self._group_friction["object"]
            for name, field in (
                ("joint_damping", "damping"),
                ("joint_armature", "armature"),
                ("joint_frictionloss", "frictionloss"),
            ):
                if dr[name]["enabled"]:
                    selected = [
                        joint
                        for group in dr[name].get("groups", [])
                        for joint in joint_groups[group]
                    ]
                    ids, found = robot.find_joints(selected, preserve_order=True)
                    _, default = getattr(robot, f"bind_joint_{field}_write")(
                        np.asarray(ids, dtype=np.intp), term_name=name
                    )
                    self._joints[name] = (
                        np.asarray(ids, dtype=np.intp),
                        np.asarray(
                            [actuator_dof_ids[robot.joint_names.index(joint)] for joint in found],
                            dtype=np.intp,
                        ),
                        _nominal_table(default, tail_ndim=0),
                    )
            if dr["joint_armature"]["enabled"]:
                # Preserve nominal dampratio even when only armature is randomized.
                self._reset_terms.add("kd")
            if dr["actuator_gains"]["enabled"] or dr["joint_armature"]["enabled"]:
                _, kp, kd = robot.bind_actuator_gain_write(None, term_name="actuator_gains")
                self._gains = (_nominal_table(kp, tail_ndim=0), _nominal_table(kd, tail_ndim=0))

        def tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=self._device)

        self._inertia = tensor(np.asarray(dof_inertia, dtype=np.float64))
        self._armature_nominal = tensor(np.asarray(dof_armature, dtype=np.float64))
        # These dependencies can use different schedules. Never replace a frozen
        # env's armature/gain sample with nominal values when another term changes.
        self._armature = self._armature_nominal.expand(num_envs, -1).clone()
        gain_count = 0 if self._gains is None else len(self._gains[0])
        self._kp_scale = torch.ones((num_envs, gain_count), device=self._device)
        self._dampratio_scale = torch.ones_like(self._kp_scale)
        self._object_nominal = {name: tensor(table) for name, table in object_nominal.items()}
        self._object_model = {
            name: table.expand((num_envs, *table.shape)).clone()
            for name, table in self._object_nominal.items()
        }
        self._object_iquat = tensor(np.asarray(body_iquat, dtype=np.float32))
        self._wrench = torch.zeros((num_envs, self._object_count, 6), device=self._device)
        self._disturbance_rng = torch.Generator(device=self._device)
        if self.disturbance_terms:
            self._disturbance_rng.manual_seed(int(self._rng.integers(0, 2**63)))

    @property
    def pulse_terms(self):
        """Interval terms of the force pulses, whose clock runs on the host."""
        return object_force_disturbance_terms(self._contract, self._mode)

    @property
    def disturbance_terms(self):
        """Only request backend capabilities for channels with nonzero amplitude."""
        if self._disturbance is None:
            return self.pulse_terms
        from unisim.dr.interval import INTERVAL_TERM_BODY_FORCE, INTERVAL_TERM_BODY_TORQUE

        return (INTERVAL_TERM_BODY_FORCE, INTERVAL_TERM_BODY_TORQUE)

    def seed_disturbance(self, seed: int) -> None:
        """Repeat the same disturbance draws, so that checkpoints are compared on equal terms."""
        self._disturbance_rng.manual_seed(seed)

    def disturbance_wrench(self, body_pose):
        """One control step's held wrench on every object root, as h2r-bench's seed disturbance.

        Each axis of the linear and angular acceleration is normal; the object's total mass and
        its inertia about the combined CoM, at the current configuration, turn them into a
        world-frame force and torque. ``body_pose`` is as in ``interval_wrench``.
        """
        import torch

        if self._disturbance is None:
            return None
        linear, angular = (self._disturbance[name] for name in DISTURBANCE_AMPLITUDES)
        device = self._wrench.device
        acceleration = torch.randn(
            self._wrench.shape, device=device, generator=self._disturbance_rng
        )
        poses = body_pose()
        everything = slice(None)
        return torch.stack([
            torch.cat((
                self._object_model["body_mass"][:, group].sum(dim=1, keepdim=True)
                * linear * acceleration[:, column, :3],
                self._object_inertia(everything, group, poses)
                .matmul(angular * acceleration[:, column, 3:, None])[..., 0],
            ), dim=1)
            for column, group in enumerate(self._object_groups)
        ], dim=1)

    def _object_inertia(self, rows, group, poses):
        """World inertia of one whole object about its CoM, for the selected rows."""
        from leanretarget.physics_retarget.tracking.terms.tensor_math import (
            quaternion_multiply,
            rotate_vectors_wxyz,
        )

        positions, quaternions = (value[rows][:, group] for value in poses)
        centers = positions + rotate_vectors_wxyz(
            quaternions, self._object_model["body_ipos"][rows][:, group]
        )
        return composite_inertia(
            self._object_model["body_mass"][rows][:, group],
            self._object_model["body_inertia"][rows][:, group], centers,
            quaternion_multiply(quaternions, self._object_iquat[list(group)]),
        )

    @property
    def masked_reset_supported(self) -> bool:
        """Whether a fixed-shape reset selection can stage this recipe.

        Init-scheduled terms are committed by each row's row-indexed bootstrap
        reset. Everything due on later resets needs the row list on the host.
        """
        force = self._contract["domain_randomization"]["object_force"]
        return not self._scheduled_terms["reset"] and not (
            self._mode == "training" and force["enabled"]
        )

    def validate(self, capabilities: Any) -> None:
        """Reject unsupported recipe terms before materializing the backend."""
        unsupported = capabilities.get_unsupported_reset_terms(frozenset(self._reset_terms))
        if unsupported:
            raise NotImplementedError(
                "backend lacks reset randomization terms: " + ", ".join(sorted(unsupported))
            )
        if self.disturbance_terms:
            unsupported = capabilities.get_unsupported_interval_terms(set(self.disturbance_terms))
            if unsupported:
                raise NotImplementedError(
                    "backend lacks interval terms: " + ", ".join(sorted(unsupported))
                )

    def stage_startup(self, rows) -> None:
        import torch

        ids_cpu = rows.cpu().numpy()
        if self._mode != "training":
            return
        initial_ids = ids_cpu[~self._initialized[ids_cpu]]
        if len(initial_ids):
            self._stage_physics(torch.as_tensor(initial_ids, device=self._device), "init")
            self._initialized[initial_ids] = True
            self._initialized_rows[torch.as_tensor(initial_ids, device=self._device)] = True

    def masked_startup_pending(self, selection):
        """Selected rows whose init-scheduled terms were never staged, or ``None``."""
        if self._mode != "training":
            return None
        return selection.mask & ~self._initialized_rows

    def stage_reset(self, rows, step: int) -> None:
        """Stage due model updates and restart episode-local force state."""
        from unilab.base.reset_selection import is_reset_selection

        if is_reset_selection(rows):
            # Fixed-shape reset: the masked autoreset support requires a recipe
            # with nothing due here; fail closed if that precondition moved.
            if not self.masked_reset_supported:
                raise NotImplementedError(
                    "reset-scheduled randomization and object forces need row-indexed resets"
                )
            return
        self.stage_startup(rows)
        ids_cpu = rows.cpu().numpy()
        if self._mode == "training":
            self._stage_physics(rows, "reset")
            force = self._contract["domain_randomization"]["object_force"]
            if force["enabled"]:
                self._wrench[rows] = 0
                self._force_until[ids_cpu] = step
                self._next_force[ids_cpu] = step + self._interval_steps(
                    force, len(rows) * self._object_count
                ).reshape(self._next_force[ids_cpu].shape)

    def _write_object_bodies(self, field, values, rows):
        for entity, ids, columns in self._object_bodies:
            getattr(entity, f"write_{field}_to_sim")(
                values[:, columns].contiguous(), ids, rows, term_name=field
            )

    def _stage_physics(self, rows, schedule: str) -> None:
        """Merge all due physics into the active UniLab reset transaction."""
        import torch

        active = self._scheduled_terms[schedule]
        if not active or not len(rows):
            return
        count = len(rows)

        def tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=self._device)

        dr = self._contract["domain_randomization"]
        material = dr["material"]
        if "material" in active:
            # Sliding is uniform; torsional and rolling span a factor range, so log-uniform.
            multipliers = []
            for pair in CONTACT_PAIRS:
                multipliers.append(tensor(np.stack([
                    (self._uniform if friction == "sliding" else self._log_uniform)(
                        material[pair][f"{friction}_range"], (count,)
                    )
                    for friction in FRICTION_COMPONENTS
                ], axis=-1)))
            groups = contact_pair_friction(
                *(tensor(self._group_friction[group]) for group in ("robot", "object", "table")),
                *multipliers,
            )
            for group, values in zip(("robot", "object", "table"), groups, strict=True):
                bindings = self._friction[group]
                if not bindings:
                    continue
                # Every geom of the group shares its pair's sampled multiplier.
                values = values[:, None, :].expand(-1, bindings[-1][2].stop, -1)
                for entity, ids, columns, _ in bindings:
                    entity.write_geom_friction_to_sim(
                        values[:, columns].contiguous(), ids, rows, term_name="material"
                    )
        if "object_mass" in active:
            # Mass, CoM and inertia are independent moments; inertia gets its own factor.
            scale = torch.empty(
                (count, len(self._object_nominal["body_mass"])), device=self._device
            )
            inertia_scale = torch.empty_like(scale)
            for group in self._object_groups:
                scale[:, group] = tensor(
                    self._uniform(dr["object_mass"]["scale_range"], (count, 1))
                )
                inertia_scale[:, group] = scale[:, group] * tensor(
                    self._uniform(dr["object_mass"]["inertia_scale_range"], (count, 1))
                )
            for name, values in (
                ("body_mass", self._object_nominal["body_mass"] * scale),
                (
                    "body_inertia",
                    self._object_nominal["body_inertia"] * inertia_scale[..., None],
                ),
            ):
                self._object_model[name][rows] = values
                self._write_object_bodies(name, values, rows)
        if "object_com" in active:
            offsets = tensor(
                self._rng.uniform(-1, 1, (count, self._object_model["body_ipos"].shape[1], 3))
                * self._com_half_range
            )
            values = self._object_nominal["body_ipos"] + offsets
            self._object_model["body_ipos"][rows] = values
            self._write_object_bodies("body_ipos", values, rows)
        for name, field in (
            ("joint_damping", "damping"),
            ("joint_armature", "armature"),
            ("joint_frictionloss", "frictionloss"),
        ):
            if name in active:
                ids, dofs, nominal = self._joints[name]
                # Passive joint friction drifts by factors; armature is an identified inertia.
                sample = self._uniform if name == "joint_armature" else self._log_uniform
                values = tensor(nominal) * tensor(
                    sample(dr[name]["scale_range"], (count, len(ids)))
                )
                getattr(self._robot, f"write_joint_{field}_to_sim")(
                    values, ids, rows, term_name=name
                )
                if field == "armature":
                    self._armature[rows[:, None], dofs] = values
        if "actuator_gains" in active:
            gains = dr["actuator_gains"]
            shape = (count, self._kp_scale.shape[1])
            self._kp_scale[rows] = tensor(self._log_uniform(gains["stiffness_scale_range"], shape))
            self._dampratio_scale[rows] = tensor(
                self._uniform(gains["dampratio_scale_range"], shape)
            )
        if active & {"actuator_gains", "joint_armature"}:
            # MuJoCo dampratio uses diagonal inertia at qpos0 (dof_M0).
            # Only robot armature changes that inertia in this DR recipe.
            kp, kd = self._gains
            dofs = self._actuator_dofs
            inertia_ratio = (
                self._inertia[dofs] + self._armature[rows[:, None], dofs]
                - self._armature_nominal[dofs]
            ) / self._inertia[dofs]
            kd_values = tensor(kd) * self._dampratio_scale[rows] * torch.sqrt(
                self._kp_scale[rows] * inertia_ratio
            )
            # kd carries the armature-dependent dampratio, so both gains are committed together.
            self._robot.write_actuator_gains_to_sim(
                tensor(kp) * self._kp_scale[rows], kd_values, None, rows,
                term_name="actuator_gains",
            )

    def interval_wrench(self, step: int, body_pose=None, supported=None):
        """Sample a world wrench at pulse onset; hold it for whole control steps.

        body_pose returns current body-origin positions and wxyz orientations in
        object_body_ids order. It is only read when a new torque pulse needs it.
        With only_when_lifted, supported returns a device bool (num_envs, objects)
        marking objects that touch a static support; their due pulses are dropped,
        force and torque together, without moving the pulse clock.
        """
        import torch

        config = self._contract["domain_randomization"]["object_force"]
        if not self.pulse_terms:
            return None
        device = self._wrench.device
        # Each object has an independent pulse clock, acceleration and physical mass/inertia.
        until = self._force_until.reshape(self._num_envs, self._object_count)
        next_force = self._next_force.reshape(self._num_envs, self._object_count)
        self._wrench[torch.as_tensor(until <= step, device=device)] = 0
        poses = None
        support = None
        gate = config["only_when_lifted"]
        if gate and supported is None:
            raise ValueError("object_force.only_when_lifted requires object support contacts")
        for column, group in enumerate(self._object_groups):
            active = np.flatnonzero(next_force[:, column] <= step)
            if not active.size:
                continue
            rows = torch.as_tensor(active, device=device)
            linear, angular = config["linear_acceleration"], config["angular_acceleration"]
            acceleration = sample_acceleration(
                len(rows), 9.81 * linear["std_g"], 9.81 * linear["max_g"],
                device=device, rng=self._disturbance_rng,
            )
            masses = self._object_model["body_mass"][rows][:, group]
            self._wrench[rows, column, :3] = masses.sum(dim=1, keepdim=True) * acceleration
            if angular["std_rad_s2"] > 0 and angular["max_rad_s2"] > 0:
                if poses is None:
                    poses = body_pose()
                inertia = self._object_inertia(rows, group, poses)
                angular_acceleration = sample_acceleration(
                    len(rows), angular["std_rad_s2"], angular["max_rad_s2"],
                    device=device, rng=self._disturbance_rng,
                )
                self._wrench[rows, column, 3:] = (
                    inertia @ angular_acceleration[..., None]
                )[..., 0]
            if gate:
                # Decided on device at onset; a skipped pulse keeps its schedule slot.
                if support is None:
                    support = supported()
                self._wrench[rows, column] *= (~support[rows, column])[:, None].to(
                    self._wrench.dtype
                )
            until[active, column] = step + config["duration_steps"]
            next_force[active, column] = until[active, column] + self._interval_steps(
                config, active.size
            )
        return self._wrench

    def _interval_steps(self, config: Mapping[str, object], count: int) -> np.ndarray:
        interval = np.asarray(config["interval_s"], dtype=np.float64)
        return np.maximum(
            1,
            np.rint(
                self._rng.uniform(interval[0], interval[1], size=count) / self._control_dt
            ).astype(np.int64),
        )

    def _uniform(self, bounds: object, size: tuple[int, ...]) -> np.ndarray:
        lower, upper = _range(bounds, "randomization range")
        return self._rng.uniform(lower, upper, size=size)

    def _log_uniform(self, bounds: object, size: tuple[int, ...]) -> np.ndarray:
        lower, upper = _range(bounds, "log-uniform range")
        if lower <= 0.0:
            raise ValueError("log-uniform ranges must be positive")
        return np.exp(self._rng.uniform(np.log(lower), np.log(upper), size=size))


def _enabled_ranges(value: object, label: str, fields: set[str]) -> dict[str, object]:
    config = mapping(value, label)
    if set(config) != {"enabled", *fields}:
        raise ValueError(f"{label} fields changed")
    return {
        "enabled": boolean(config["enabled"], f"{label}.enabled"),
        **{field: list(_positive_range(config[field], f"{label}.{field}")) for field in fields},
    }


def _exact_mapping(value: object, label: str, fields: set[str]) -> Mapping[str, object]:
    config = mapping(value, label)
    if set(config) != fields:
        raise ValueError(f"{label} requires exactly {sorted(fields)}")
    return config


def _range(value: object, label: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must be a two-value list")
    lower, upper = (float(item) for item in value)
    if not np.isfinite((lower, upper)).all() or lower > upper:
        raise ValueError(f"{label} must be finite and ordered")
    return lower, upper


def _positive_range(value: object, label: str) -> tuple[float, float]:
    lower, upper = _range(value, label)
    if lower <= 0.0:
        raise ValueError(f"{label} must be positive")
    return lower, upper


def _vector(value: object, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must contain three values")
    values = [_nonnegative(item, label) for item in value]
    return values


def _step(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _nonnegative(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{label} must be finite and non-negative")
    return float(value)
