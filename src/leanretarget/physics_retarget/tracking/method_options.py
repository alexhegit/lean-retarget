"""Map the rl_tracking Hydra option layout onto the method-internal task profile.

Hydra groups options by owner: ``robot`` (robot-specific scales), ``task`` (MDP),
``reset`` / ``domain_randomization`` (training distribution), ``curriculum``,
``training``, ``visuals`` and ``recording``.  The runtime and the persisted
``task_spec.json`` keep the flat profile produced here.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import radians
from typing import NamedTuple

from leanretarget.fields import is_demo_velocity, string_mapping
from leanretarget.physics_retarget.tracking.terms.contacts import (
    contact_sensor_extra_forward_from_mapping,
)

OPTION_GROUPS = frozenset({
    "robot", "task", "reset", "domain_randomization", "training", "visuals", "recording",
})
STANDARD_GRAVITY_M_S2 = 9.81  # As in h2r-bench and in the sampling of the pushes.
_TASK_FIELDS = frozenset({
    "source_window", "reference", "environment", "control", "observation", "reward",
    "termination",
})
# term -> (Hydra scale field, internal reward.parameters field)
_SCALED_REWARD_TERMS = {
    "object_keypoint": ("scale_m", "object_keypoint_scale_m"),
    "object_linear_velocity": ("scale_m_s", "object_linear_velocity_scale_m_s"),
    "object_angular_velocity": ("scale_rad_s", "object_angular_velocity_scale_rad_s"),
    "action_l2": ("scale", "action_l2_scale"),
    "action_out_of_bounds": ("scale", "action_out_of_bounds_scale"),
}
_EXTENSION_REWARD_TERMS = {
    "object_joint": {"weight", "scale_rad"},
    "object_orientation": {"weight", "scale_rad"},
    "contact_event": {"weight"},
    "contact_distance": {"weight", "std_m"},
    # None: validated by reward_extensions_from_mapping.
    "hand_tracking": None,
    "joint_target_acceleration": None,
}
# Hydra check -> {Hydra field: internal termination field}
_TERMINATION_CHECKS = {
    "object_position": {
        "enabled": "object_deviation_enabled", "threshold_m": "object_deviation_threshold_m",
    },
    "object_orientation": {
        "enabled": "object_orientation_enabled",
        "threshold_deg": "object_orientation_threshold_deg",
    },
    "object_joint": {
        "enabled": "object_joint_enabled", "threshold_deg": "object_joint_threshold_deg",
    },
    "table_contact": {"threshold_n": "table_contact_force_threshold_n"},
}
# Hand checks against the kinematic reference: Hydra check -> (threshold field, internal
# field). Optional (absent in older saved configs); the contract keeps only enabled ones.
_HAND_TERMINATION_CHECKS = {
    "fingertip_position": ("threshold_m", "fingertip_deviation_threshold_m"),
    "wrist_position": ("threshold_m", "wrist_deviation_threshold_m"),
    "wrist_orientation": ("threshold_deg", "wrist_orientation_threshold_deg"),
}


class TrackingOptionParts(NamedTuple):
    """Method-internal views of one rl_tracking option mapping."""

    profile: dict[str, object]  # before resolve_reset_recipe
    training: dict[str, object]
    video: dict[str, object]  # camera, reference_overlay, checkpoint_play
    scene_visuals: dict[str, object]
    contact_sensor_extra_forward: bool
    voc_curriculum: object = None  # curriculum.voc, validated with the reset recipe


def options_from_settings(
    settings: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    """Split the ``rl_train`` settings into the options of RL tracking and the simulator.

    The options keep the form that trained controllers store: there, ``early_stopping`` belongs
    to ``training``, the terms of the reward and the termination are flat lists, and the two
    object disturbances, the initial velocity and the ignored rotation axis have older names.
    """
    options = dict(settings)
    simulator = dict(string_mapping(options.pop("simulator"), "rl_train.simulator"))
    early_stopping = options.pop("early_stopping")
    options["training"] = {
        **string_mapping(options["training"], "rl_train.training"), "early_stopping": early_stopping
    }
    task = string_mapping(options["task"], "rl_train.task")
    options["task"] = {
        **task, "reference": _stored_reference(task["reference"]),
        "reward": _stored_reward(task["reward"]),
        "termination": _stored_termination(task["termination"]),
    }
    options["domain_randomization"] = _stored_randomization(options["domain_randomization"])
    return options, simulator


def _stored_reference(settings: object) -> dict[str, object]:
    """Name the initial velocity and the ignored rotation axis as controllers do."""
    label = "rl_train.task.reference"
    reference = dict(string_mapping(settings, label))
    reference["start_moving"] = is_demo_velocity(reference.pop("initial_velocity"))
    label = f"{label}.ignore_object_axis_rotation_error"
    ignore = _exact(
        reference.pop("ignore_object_axis_rotation_error"), {"enabled", "axis"}, label
    )
    if type(ignore["enabled"]) is not bool:
        raise TypeError(f"{label}.enabled must be true or false")
    if ignore["enabled"] and ignore["axis"] is None:
        raise ValueError(f"{label} needs an axis, such as axis=[0,1,0]")
    reference["symmetry_axis"] = ignore["axis"] if ignore["enabled"] else None
    return reference


def _stored_reward(settings: object) -> dict[str, object]:
    """Flatten the groups of ``rl_train.task.reward`` into the terms of a stored controller."""
    label = "rl_train.task.reward"
    reward = _exact(settings, {
        "failure_penalty", "constant_baseline", "object_tracking", "hand_tracking", "contact",
        "regularization",
    }, label)
    objects = _exact(
        reward["object_tracking"], {"position", "velocity"}, f"{label}.object_tracking"
    )
    position = _exact(
        objects["position"], {"keypoint", "orientation", "joint"},
        f"{label}.object_tracking.position",
    )
    velocity = _exact(
        objects["velocity"], {"linear", "angular"}, f"{label}.object_tracking.velocity"
    )
    contact = _exact(reward["contact"], {"event", "distance", "flashchord"}, f"{label}.contact")
    regularization = _exact(
        reward["regularization"],
        {"joint_target_acceleration", "action_l2", "action_out_of_bounds"},
        f"{label}.regularization",
    )

    def in_radians(name: str) -> dict[str, object]:
        term = _exact(
            position[name], {"weight", "scale_deg"}, f"{label}.object_tracking.position.{name}"
        )
        return {"weight": term["weight"], "scale_rad": radians(term["scale_deg"])}

    return {
        "failure_penalty": reward["failure_penalty"],
        "constant_baseline": reward["constant_baseline"],
        "terms": {
            "object_keypoint": position["keypoint"],
            "object_orientation": in_radians("orientation"),
            "object_joint": in_radians("joint"),
            "object_linear_velocity": velocity["linear"],
            "object_angular_velocity": velocity["angular"],
            "hand_tracking": reward["hand_tracking"],
            **{f"contact_{name}": term for name, term in contact.items()},
            **regularization,
        },
    }


def _stored_termination(settings: object) -> dict[str, object]:
    """Flatten the groups of ``rl_train.task.termination`` in the same way."""
    label = "rl_train.task.termination"
    checks = _exact(settings, {"object_tracking", "hand_tracking", "table_contact"}, label)
    objects = _exact(
        checks["object_tracking"], {"position", "orientation", "joint"}, f"{label}.object_tracking"
    )
    hands = _exact(
        checks["hand_tracking"], set(_HAND_TERMINATION_CHECKS), f"{label}.hand_tracking"
    )
    return {
        **{f"object_{name}": check for name, check in objects.items()},
        **hands,
        "table_contact": checks["table_contact"],
    }


def _stored_randomization(settings: object) -> dict[str, object]:
    """Name the object disturbances of ``rl_train.domain_randomization`` as controllers do."""
    label = "rl_train.domain_randomization"
    terms = dict(string_mapping(settings, label))
    terms["object_force"] = terms.pop("object_push")
    label = f"{label}.object_continuous_disturbance"
    disturbance = _exact(
        terms.pop("object_continuous_disturbance"),
        {"enabled", "schedule", "linear_acceleration", "angular_acceleration"}, label,
    )
    linear = _exact(disturbance["linear_acceleration"], {"std_g"}, f"{label}.linear_acceleration")
    angular = _exact(
        disturbance["angular_acceleration"], {"std_rad_s2"}, f"{label}.angular_acceleration"
    )
    terms["object_disturbance"] = {
        "enabled": disturbance["enabled"],
        "schedule": disturbance["schedule"],
        "linear_acceleration_std_m_s2": STANDARD_GRAVITY_M_S2 * linear["std_g"],
        "angular_acceleration_std_rad_s2": angular["std_rad_s2"],
    }
    return terms


def tracking_options_from_mapping(options: Mapping[str, object]) -> TrackingOptionParts:
    """Split resolved Hydra options into the internal profile and output settings."""
    # Saved configs from before the gravity curriculum removal carry curriculum.gravity, and
    # saved configs from before the VOC curriculum have no curriculum group at all.
    curriculum = dict(string_mapping(options.get("curriculum", {}), "curriculum"))
    curriculum.pop("gravity", None)
    if set(curriculum) - {"voc"}:
        raise ValueError(f"unknown curriculum options: {sorted(set(curriculum) - {'voc'})}")
    voc_curriculum = curriculum.get("voc")
    options = {key: value for key, value in options.items() if key != "curriculum"}
    _exact(options, OPTION_GROUPS, "rl_train")
    robot = string_mapping(options["robot"], "robot")
    if not {"robot_id", "joint_scales"} <= set(robot) <= {
        "robot_id", "joint_scales", "robot_contract",
    }:
        raise ValueError(
            "robot requires robot_id and joint_scales (robot_contract is injected at launch)"
        )
    task = _exact(options["task"], _TASK_FIELDS, "task")
    environment = dict(string_mapping(task["environment"], "task.environment"))
    contact_sensor = environment.pop("contact_sensor", {})
    reset = string_mapping(options["reset"], "reset")
    _exact(reset, {"full_sequence_probability", "frame_sampling", "state_initialization"}, "reset")
    state = dict(string_mapping(reset["state_initialization"], "reset.state_initialization"))
    # Configurations saved before December 26, 2026 carry the removed state cache.
    cache = state.pop("state_cache", None)
    if cache and cache.get("enabled") is not False:
        raise ValueError("state_cache was removed; use the commit it was trained with")
    _exact(state, {"reference_noise", "stabilization"}, "reset.state_initialization")
    profile: dict[str, object] = {"robot_id": robot["robot_id"]}
    if "robot_contract" in robot:
        profile["robot_contract"] = robot["robot_contract"]
    training = dict(string_mapping(options["training"], "training"))
    profile.update(
        source_window=task["source_window"],
        reference=task["reference"],
        environment=environment,
        control={
            **string_mapping(task["control"], "task.control"),
            "joint_scales": robot["joint_scales"],
        },
        observation=_voc_critic_observation(
            string_mapping(task["observation"], "task.observation"), voc_curriculum,
        ),
        reward=reward_contract_from_options(string_mapping(task["reward"], "task.reward")),
        termination=termination_contract_from_options(
            string_mapping(task["termination"], "task.termination")
        ),
        reset={**reset, "state_initialization": state},
        domain_randomization=options["domain_randomization"],
    )
    visuals = _exact(options["visuals"], {"camera", "reference_overlay", "scene"}, "visuals")
    recording = _exact(options["recording"], {"checkpoint_play"}, "recording")
    return TrackingOptionParts(
        profile=profile,
        training=training,
        video={
            "camera": visuals["camera"],
            "reference_overlay": visuals["reference_overlay"],
            "checkpoint_play": recording["checkpoint_play"],
        },
        scene_visuals=dict(string_mapping(visuals["scene"], "visuals.scene")),
        contact_sensor_extra_forward=contact_sensor_extra_forward_from_mapping(contact_sensor),
        voc_curriculum=voc_curriculum,
    )


def _voc_critic_observation(observation, voc_curriculum) -> Mapping[str, object]:
    """Give the critic the VOC scale when the curriculum asks for it.

    The curriculum block is validated with the reset recipe; only its two flags are read here.
    """
    if (not isinstance(voc_curriculum, Mapping) or voc_curriculum.get("enabled") is not True
            or voc_curriculum.get("critic_observation") is not True):
        return observation
    terms = list(observation.get("critic_privileged_terms", ()))
    if "voc_scale" in terms:
        return observation
    return {**observation, "critic_privileged_terms": [*terms, "voc_scale"]}


def reward_contract_from_options(reward: Mapping[str, object]) -> dict[str, object]:
    """Convert the reward terms of the options into the persisted reward contract."""
    _exact(reward, {"failure_penalty", "constant_baseline", "terms"}, "task.reward")
    terms = dict(string_mapping(reward["terms"], "task.reward.terms"))
    # Optional; absent (older saved configs) or disabled leaves the contract unchanged.
    flashchord = terms.pop("contact_flashchord", None)
    # Configurations saved before December 26, 2026 carry the removed geometry reward.
    if (terms.pop("contact_geometry", None) or {}).get("enabled", False) is not False:
        raise ValueError("the contact_geometry reward was removed")
    terms = _exact(
        terms, set(_SCALED_REWARD_TERMS) | set(_EXTENSION_REWARD_TERMS), "task.reward.terms",
    )
    internal: dict[str, object] = {"constant_baseline": reward["constant_baseline"]}
    parameters: dict[str, object] = {}
    for name, (scale, parameter) in _SCALED_REWARD_TERMS.items():
        term = _exact(terms[name], {"weight", scale}, f"task.reward.terms.{name}")
        internal[name] = term["weight"]
        parameters[parameter] = term[scale]
    parameters["failure_penalty"] = reward["failure_penalty"]
    internal["parameters"] = parameters
    extensions = {}
    for name, fields in _EXTENSION_REWARD_TERMS.items():
        label = f"task.reward.terms.{name}"
        extensions[name] = dict(
            string_mapping(terms[name], label) if fields is None
            else _exact(terms[name], fields, label)
        )
    for name in ("object_joint", "object_orientation"):
        # weight=0 disables the term; the persisted contract keeps its enabled flag.
        internal[name] = {"enabled": True, **extensions[name]}
    for name in ("hand_tracking", "joint_target_acceleration"):
        internal[name] = extensions[name]
    internal["contact"] = {
        "event": extensions["contact_event"],
        "distance": extensions["contact_distance"],
    }
    if flashchord is not None:
        flashchord = dict(string_mapping(flashchord, "task.reward.terms.contact_flashchord"))
        enabled = flashchord.get("enabled", False)
        if not isinstance(enabled, bool):
            raise TypeError("task.reward.terms.contact_flashchord.enabled must be boolean")
        if enabled:
            internal["contact"]["flashchord"] = flashchord
    return internal


def termination_contract_from_options(termination: Mapping[str, object]) -> dict[str, object]:
    """Convert per-check ``task.termination`` into the persisted termination contract."""
    termination = dict(termination)
    hand = {name: termination.pop(name) for name in _HAND_TERMINATION_CHECKS
            if name in termination}
    _exact(termination, set(_TERMINATION_CHECKS), "task.termination")
    internal = {}
    for name, fields in _TERMINATION_CHECKS.items():
        check = _exact(termination[name], set(fields), f"task.termination.{name}")
        internal.update({fields[key]: check[key] for key in fields})
    for name, check in hand.items():
        threshold, field = _HAND_TERMINATION_CHECKS[name]
        check = _exact(check, {"enabled", threshold}, f"task.termination.{name}")
        if type(check["enabled"]) is not bool:
            raise TypeError(f"task.termination.{name}.enabled must be boolean")
        if check["enabled"]:
            internal[field] = check[threshold]
    return internal


def _exact(value: object, fields: set[str] | frozenset[str], label: str) -> Mapping[str, object]:
    mapping = string_mapping(value, label)
    missing, unknown = set(fields) - set(mapping), set(mapping) - set(fields)
    if missing or unknown:
        raise ValueError(
            f"{label} fields mismatch; missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    return mapping


__all__ = [
    "OPTION_GROUPS",
    "TrackingOptionParts",
    "reward_contract_from_options",
    "termination_contract_from_options",
    "tracking_options_from_mapping",
]
