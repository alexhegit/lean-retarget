"""Pure NumPy observation construction for named object tracking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from leanretarget.contracts.reference import POSE_UNIT
from leanretarget.fields import string_mapping
from leanretarget.physics_retarget.tracking.terms.reset import (
    lifecycle_contract_from_profile,
)

HISTORY_LENGTHS = (
    "object_history_length",
    "robot_history_length",
    "reference_future_length",
    "action_history_length",
)
# Three encodings of the last commands; actor and critic each select one.
ACTION_HISTORY_TERMS = ("raw_action_history", "relative_target_history", "target_history")
RECOVERY_TERMS = ("recovery_remaining", "is_reset_recovery")
# Canonical order of the terms both groups observe; "action_history" is the slot of each
# group's selected encoding.
SHARED_TERM_ORDER = (
    "object_state_history",
    "robot_joint_pos_history",
    "reference_robot_joint_pos",
    "reference_object_state",
    "current_action_base",
    "action_history",
    "phase",
    "action_base_history",
)
OPTIONAL_SHARED_TERMS = ("object_state_history", "action_base_history")
DEFAULT_SHARED_TERMS = tuple(SHARED_TERM_ORDER[:7])
ACTOR_ONLY_TERMS = ("servo_error",)
# object_state_history is privileged only when the shared terms leave it out.
CRITIC_PRIVILEGED_TERMS = (
    "fingertips_pos",
    "hand_joint_vel",
    "joint_target_history",
    "object_tracking_error",
    "object_velocity_error",
    "table_contact_force",
    "voc_scale",
    "object_state_history",
)


def validate_shared_terms(value: object) -> list[str]:
    """Check an ordered subset of the canonical shared terms."""
    terms = _string_list(value, "observation.shared_terms")
    unknown = set(terms) - set(SHARED_TERM_ORDER)
    if unknown:
        raise ValueError(f"unknown shared observation terms: {sorted(unknown)}")
    if len(set(terms)) != len(terms):
        raise ValueError("observation.shared_terms must not repeat a term")
    if terms != sorted(terms, key=SHARED_TERM_ORDER.index):
        raise ValueError(f"observation.shared_terms must follow the order {SHARED_TERM_ORDER}")
    missing = set(SHARED_TERM_ORDER) - set(OPTIONAL_SHARED_TERMS) - set(terms)
    if missing:
        raise ValueError(f"observation.shared_terms lacks required terms: {sorted(missing)}")
    return terms


def group_terms(shared_terms: Sequence[str], action_history: str, label: str) -> list[str]:
    """Shared terms with one group's action-history encoding in its slot."""
    if action_history not in ACTION_HISTORY_TERMS:
        raise ValueError(f"observation.{label} must be one of {ACTION_HISTORY_TERMS}")
    return [action_history if name == "action_history" else name for name in shared_terms]


SELECTION_FIELDS = ("shared_terms", "actor_terms", "actor_action_history", "critic_action_history")


def observation_uses_target_history(contract: Mapping[str, object]) -> bool:
    """Keep the two-command reward history when the critic observes it."""
    return "joint_target_history" in contract["critic_privileged_terms"]


def observation_contract_from_profile(
    profile: Mapping[str, object], *, lifecycle: Mapping[str, object],
    hand_sides=None,
) -> dict[str, object]:
    """Validate the method-private robot profile and return its runtime contract.

    ``lifecycle`` is the resolved reset recipe in the persisted task-spec
    vocabulary (see :func:`resolve_reset_recipe`). ``hand_sides`` names the hands a task
    uses; the contract (actions, observations and rewards) covers only their components.
    """
    from leanretarget.physics_retarget.tracking.terms.randomization import (
        phase_six_contract_from_profile,
    )

    expected_profile = {
        "robot_id",
        "robot_contract",
        "source_window",
        "reference",
        "environment",
        "control",
        "observation",
        "domain_randomization",
        "reward",
        "termination",
        "reset",
    }
    if set(profile) != expected_profile:
        raise ValueError("method-private robot profile fields changed")
    observation = string_mapping(profile.get("observation"), "observation profile")
    if observation.get("layout") != "arm_hand":
        raise ValueError("observation layout must be arm_hand")
    if profile["control"].get("mode") != "joint_position_residual":
        raise ValueError("tracking control mode must be joint_position_residual")
    robot_id = _text(profile.get("robot_id"), "robot profile robot_id")
    robot = string_mapping(profile.get("robot_contract"), "robot contract")
    if robot_id != _text(robot.get("name"), "robot contract name"):
        raise ValueError("method-private robot profile and robot contract identities differ")
    representations = string_mapping(robot.get("representations"), "robot representations")
    mjcf = string_mapping(representations.get("mjcf"), "MJCF robot representation")
    semantics = string_mapping(mjcf.get("semantics"), "MJCF robot semantics")
    joint_names = _string_list(semantics.get("joint_names"), "robot joint order")
    if len(set(joint_names)) != len(joint_names):
        raise ValueError("robot joint order must not repeat a joint")

    components = string_mapping(robot.get("components"), "robot components")
    if hand_sides is not None:
        sides = set(hand_sides)
        if not sides <= {str(component["hand_side"]) for component in components.values()}:
            raise ValueError(f"the robot lacks a component for task hands {sorted(sides)}")
        components = {
            name: component for name, component in components.items()
            if component["hand_side"] in sides
        }
        kept = {joint for component in components.values() for joint in component["joint_names"]}
        joint_names = [name for name in joint_names if name in kept]
    joint_count = len(joint_names)
    if not 1 <= len(components) <= 2:
        raise ValueError("arm-hand recipe requires one or two hand components")
    arm_components = [
        (name, string_mapping(component, f"robot component {name}"))
        for name, component in components.items()
    ]
    sides = tuple(str(component["hand_side"]) for _, component in arm_components)
    if len(set(sides)) != len(sides):
        raise ValueError("arm-hand components must use distinct hand sides")
    component_by_side = dict(zip(sides, (component for _, component in arm_components)))
    tip_count = sum(
        len(string_mapping(component["landmark_sites"], f"landmark sites for {name}"))
        for name, component in arm_components
    )
    units_by_name: dict[str, str] = {}
    for component in components.values():
        component_map = string_mapping(component, "robot component")
        names = _string_list(component_map.get("joint_names"), "component joint names")
        units = _string_list(component_map.get("joint_units"), "component joint units")
        if len(names) != len(units):
            raise ValueError("robot component joint names and units differ in length")
        for name, unit in zip(names, units, strict=True):
            if name in units_by_name:
                raise ValueError(f"robot joint appears in multiple components: {name}")
            units_by_name[name] = unit
    if set(units_by_name) != set(joint_names):
        raise ValueError("robot component units do not cover the MJCF joint order")
    joint_units = [units_by_name[name] for name in joint_names]

    groups: dict[str, list[str]] = {"wrist": [], "hand": []}
    fingertips = []
    for side in sides:
        groups["wrist"].extend(semantics["joint_groups"][side]["arm"])
        groups["hand"].extend(semantics["joint_groups"][side]["hand"])
        fingertips.extend(component_by_side[side]["landmark_sites"].values())
    grouped = groups["wrist"] + groups["hand"]
    if len(grouped) != joint_count or set(grouped) != set(joint_names):
        raise ValueError("named wrist/hand groups must cover the MJCF joint order exactly")
    if len(fingertips) != tip_count or len(set(fingertips)) != tip_count:
        raise ValueError("robot contract fingertip count differs from the observation layout")

    history = {name: observation[name] for name in HISTORY_LENGTHS}
    privileged = observation["critic_privileged_terms"]
    lifecycle = lifecycle_contract_from_profile(lifecycle)
    selection = {name: observation.get(name) for name in SELECTION_FIELDS}
    if POSE_UNIT in joint_units:
        # Both encode absolute targets, which have no observation form for a pose yet.
        unsupported = {"target_history", "joint_target_history"} & {
            *privileged, *(selection[name] for name in (
                "actor_action_history", "critic_action_history"
            )),
        }
        if unsupported:
            raise NotImplementedError(
                f"observation terms {sorted(unsupported)} do not support pose joints"
            )
    layout = observation_layout(
        arm_count=len(groups["wrist"]),
        hand_joint_count=len(groups["hand"]),
        **_robot_widths(joint_units),
        fingertip_count=tip_count,
        wrist_count=len(arm_components),
        critic_privileged_terms=privileged,
        recovery_observation=lifecycle["recovery_observation"],
        **history,
        **selection,
    )
    if not groups["wrist"] or not groups["hand"]:
        raise ValueError("arm-hand observations require both arm and hand joints")
    wrist_components = []
    rl_wrist_pose = string_mapping(semantics.get("rl_wrist_pose"), "RL wrist pose")
    for component_name, component in arm_components:
        frame = string_mapping(
            rl_wrist_pose.get(component_name), f"RL wrist pose for {component_name}"
        )
        _text(frame["tracking_body"], "RL wrist body")
        local = string_mapping(
            frame.get("tracking_pose"), f"RL wrist tracking pose for {component_name}"
        )
        pose = np.asarray([*local["xyz"], *local["wxyz"]], dtype=np.float64)
        if (
            pose.shape != (7,)
            or not np.isfinite(pose).all()
            or not np.isclose(np.linalg.norm(pose[3:]), 1)
        ):
            raise ValueError("RL wrist frame must contain a finite xyz and unit wxyz")
        wrist_components.append(
            {
                "component_name": component_name,
                "hand_side": str(component["hand_side"]),
                "wrist_frame": dict(frame),
                "fingertip_bodies": [
                    str(body) for body in component["landmark_sites"].values()
                ],
            }
        )
    expected_observation = {
        "actor_terms",
        "critic_privileged_terms",
        "history_order",
        "phase",
        "action_base",
        "layout",
        *HISTORY_LENGTHS,
        *SELECTION_FIELDS,
    }
    if "research" in observation:
        raise ValueError(
            "observation.research was retired; select terms with observation.shared_terms, "
            "actor_terms, actor_action_history and critic_action_history"
        )
    if set(observation) != expected_observation:
        raise ValueError("observation profile fields changed")
    if observation.get("history_order") != "oldest_to_newest":
        raise ValueError("observation history must be ordered oldest-to-newest")

    randomization = string_mapping(profile.get("domain_randomization"), "domain randomization")
    noise = string_mapping(randomization["observation_noise"], "observation noise")
    expected_noise = {
        "enabled",
        "object_pos_scale_m",
        "object_joint_scale_rad",
        "object_orientation_scale_rad",
        "finger_joint_half_range_rad",
    }
    if set(noise) - {"schedule"} != expected_noise:
        raise ValueError("observation noise fields changed")
    if noise.get("schedule", "step") != "step":
        raise ValueError("observation_noise.schedule must be step")
    finger_half_range = _nonnegative_float(
        noise["finger_joint_half_range_rad"], "finger noise half range"
    )
    # Noise and encoder bias act on finger positions only; q-layout vectors, zero elsewhere.
    q_names = [
        name for name, unit in zip(joint_names, joint_units, strict=True)
        for _ in range(7 if unit == POSE_UNIT else 1)
    ]
    noise_scales = [finger_half_range if name in groups["hand"] else 0.0 for name in q_names]
    bias = validate_observation_bias(randomization["observation_bias"], q_names, groups["hand"])
    lag = validate_observation_lag(randomization["observation_lag"])
    for section, label in ((noise, "observation noise"), (lag, "observation lag")):
        if not isinstance(section.get("enabled"), bool):
            raise TypeError(f"{label}.enabled must be boolean")
    if observation.get("phase") != "timesteps_in_current_demo_over_current_demo_length":
        raise ValueError("observation phase semantics changed")
    # Action semantics follow the layout and action lag; the recipe does not choose them.
    observation_semantics = {
        "phase": observation["phase"],
        "action_semantics": "executed_joint_position_target",
    }
    # The recipe names the base source; the contract keeps the task-spec labels.
    action_base = observation.get("action_base")
    if action_base == "action_reference":
        observation_semantics["action_base"] = "action_reference_controls"
    elif action_base == "kinematic_reference":
        observation_semantics["action_base"] = "reference_robot_q"
    else:
        raise ValueError("observation.action_base must be action_reference or kinematic_reference")
    if string_mapping(randomization.get("action_lag", {}), "action lag").get("enabled"):
        # The actor knows the sent target, not the environment's sampled latency.
        observation_semantics["action_semantics"] = "commanded_joint_position_target"

    reward = string_mapping(profile.get("reward"), "reward contract")
    from leanretarget.physics_retarget.tracking.terms.reward import (
        REWARD_EXTENSION_FIELDS,
        reward_extensions_from_mapping,
        reward_weights_from_mapping,
    )
    reward_weights_from_mapping({
        name: value for name, value in reward.items()
        if name not in REWARD_EXTENSION_FIELDS | {"parameters"}
    })
    extensions = reward_extensions_from_mapping(
        {name: value for name, value in reward.items() if name in REWARD_EXTENSION_FIELDS}
    )
    target_normalization = {}
    if extensions.joint_target_acceleration or observation_uses_target_history(observation):
        from leanretarget.kinematic_retarget.robot_assets import (
            build_configured_robot_asset,
            resolve_dof_scales,
        )

        if robot.get("normalization") is None:
            raise ValueError(
                "RL target normalization needs robot.joint_scales.rl_target_acceleration; "
                "select robot=<robot ID>"
            )
        asset = build_configured_robot_asset(robot)
        # Shared by the reward and optional privileged command history; one value per dof.
        target_normalization["joint_target_scales"] = resolve_dof_scales(
            robot.get("normalization"), asset.components, joint_names, joint_units,
            groups["wrist"],
        )
    termination = string_mapping(profile.get("termination"), "termination contract")
    optional_termination = {
        "object_deviation_enabled", "object_orientation_enabled", "object_joint_enabled",
        "object_joint_threshold_deg",
        "fingertip_deviation_threshold_m", "wrist_deviation_threshold_m",
        "wrist_orientation_threshold_deg",
    }
    if set(termination) - optional_termination != {
        "object_deviation_threshold_m",
        "table_contact_force_threshold_n",
        "object_orientation_threshold_deg",
    }:
        raise ValueError("termination contract fields changed")
    for name in ("object_deviation_enabled", "object_orientation_enabled", "object_joint_enabled"):
        if name in termination and type(termination[name]) is not bool:
            raise TypeError(f"termination.{name} must be boolean")

    contract = {
        # Wrist targets are forward kinematics of the reference q.
        "wrist_target": "robot_wrist_reference",
        **history,
        **selection,
        "critic_privileged_terms": list(privileged),
        "object_joint_count": 1,
        # Saved task specs keep this marker of the only supported layout.
        "arm_hand": True,
        "components": wrist_components,
        "robot_profile": robot_id,
        "layout": layout,
        "robot_joint_order": joint_names,
        "robot_joint_units": joint_units,
        "joint_groups": groups,
        "fingertip_bodies": fingertips,
        "noise": {
            "enabled": noise["enabled"],
            "schedule": "step",
            "object_pos_scale_m": _nonnegative_float(
                noise.get("object_pos_scale_m"), "object position noise scale"
            ),
            "object_joint_scale_rad": _nonnegative_float(
                noise.get("object_joint_scale_rad"), "object joint noise scale"
            ),
            "object_orientation_scale_rad": _nonnegative_float(
                noise.get("object_orientation_scale_rad"), "object orientation noise scale"
            ),
            "robot_joint_pos_noise_scale": noise_scales,
        },
        "bias": bias,
        "lag": dict(lag),
        "reward": dict(reward),
        "termination": dict(termination),
        **observation_semantics,
        "normalization": {"actor": "empirical", "critic": "empirical"},
        **target_normalization,
        "lifecycle": lifecycle,
        **phase_six_contract_from_profile(profile),
    }
    return contract


def observation_layout(
    *,
    arm_count: int,
    fingertip_count: int = 10,
    hand_joint_count: int = 40,
    wrist_count: int = 1,
    object_joint_count: int = 1,
    object_count: int = 1,
    object_history_length: int = 2,
    robot_history_length: int = 2,
    reference_future_length: int = 1,
    action_history_length: int = 1,
    shared_terms: Sequence[str] = DEFAULT_SHARED_TERMS,
    actor_terms: Sequence[str] = (),
    actor_action_history: str = "target_history",
    critic_action_history: str = "target_history",
    critic_privileged_terms: tuple[str, ...] | list[str] = (),
    recovery_observation: str | None = None,
    robot_width: int | None = None,
    action_width: int | None = None,
) -> dict[str, object]:
    """Describe arm-hand observations for one or two wrists.

    ``robot_width`` is the encoded width of one robot state (a pose joint is position plus
    rot6d) and ``action_width`` the tangent width of one command; both default to the joint
    count of scalar-only robots.
    """
    if wrist_count < 1:
        raise ValueError("arm-hand observation layout requires at least one wrist")
    for name, value in zip(HISTORY_LENGTHS, (
        object_history_length, robot_history_length, reference_future_length,
        action_history_length,
    ), strict=True):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(object_joint_count) is not int or object_joint_count < 0:
        raise ValueError("object_joint_count must be a nonnegative integer")
    if type(object_count) is not int or object_count < 1:
        raise ValueError("object_count must be a positive integer")
    joints, objects = arm_count + hand_joint_count, 9 * object_count + object_joint_count
    robot = joints if robot_width is None else robot_width
    actions = joints if action_width is None else action_width
    widths = {
        "object_state_history": object_history_length * objects,
        "robot_joint_pos_history": robot_history_length * robot,
        "reference_robot_joint_pos": reference_future_length * robot,
        "reference_object_state": reference_future_length * objects,
        "current_action_base": robot,
        **dict.fromkeys(ACTION_HISTORY_TERMS, action_history_length * actions),
        "phase": 1,
        "action_base_history": action_history_length * actions,
        "servo_error": actions,
        "fingertips_pos": 3 * fingertip_count,
        "hand_joint_vel": hand_joint_count,
        "joint_target_history": 2 * actions + 1,
        "object_tracking_error": 7 * object_count + object_joint_count,
        "object_velocity_error": 6 * object_count + object_joint_count,
        "table_contact_force": fingertip_count,
        "voc_scale": 2,  # applied and target VOC scale
        **dict.fromkeys(RECOVERY_TERMS, 1),
    }
    shared = validate_shared_terms(shared_terms)
    extra = _string_list(actor_terms, "observation.actor_terms")
    if extra != [name for name in ACTOR_ONLY_TERMS if name in extra]:
        raise ValueError(
            f"observation.actor_terms must be an ordered subset of {ACTOR_ONLY_TERMS}"
        )
    actor = group_terms(shared, actor_action_history, "actor_action_history") + extra
    critic = group_terms(shared, critic_action_history, "critic_action_history")
    terms = _string_list(critic_privileged_terms, "critic privileged terms")
    if (len(set(terms)) != len(terms) or set(terms) - set(CRITIC_PRIVILEGED_TERMS)
            or set(terms) & set(shared)):
        raise ValueError(
            "critic privileged terms must be unique supported terms outside shared_terms"
        )
    critic += terms
    if recovery_observation is not None:
        if recovery_observation not in RECOVERY_TERMS:
            raise ValueError(f"recovery observation must be one of {RECOVERY_TERMS}")
        actor = [*actor, recovery_observation]
        critic.append(recovery_observation)
    return {
        name: {
            "terms": [{"name": term, "shape": [widths[term]]} for term in terms],
            "width": sum(widths[term] for term in terms),
            "history_order": "oldest_to_newest",
        }
        for name, terms in (("obs", actor), ("critic", critic))
    }


def layout_from_contract(
    contract: Mapping[str, object], *, recovery_observation: str | None = None
) -> dict[str, object]:
    """Derive dimensions after the robot and object joint counts are known."""
    return observation_layout(
        arm_count=len(contract["joint_groups"]["wrist"]),
        hand_joint_count=len(contract["joint_groups"]["hand"]),
        fingertip_count=len(contract["fingertip_bodies"]),
        wrist_count=len(contract["components"]),
        **{name: contract[name] for name in HISTORY_LENGTHS},
        object_joint_count=contract["object_joint_count"],
        object_count=contract.get("object_count", 1),
        **{name: contract[name] for name in SELECTION_FIELDS},
        critic_privileged_terms=contract["critic_privileged_terms"],
        recovery_observation=recovery_observation,
        **_robot_widths(contract["robot_joint_units"]),
    )


def _robot_widths(joint_units) -> dict[str, int]:
    """Encoded state and tangent widths; nine and six per pose joint, one per scalar."""
    pose = sum(unit == POSE_UNIT for unit in joint_units)
    count = len(joint_units)
    return {"robot_width": count + 8 * pose, "action_width": count + 5 * pose}


def _string_list(value: object, label: str) -> list[str]:
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise TypeError(f"{label} must be a sequence of non-empty strings")
    return list(value)


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{label} must be a non-empty string")
    return value


def _nonnegative_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result


def rotate_vectors_wxyz(quaternion: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate batch-aligned vectors using unit quaternions in wxyz order.

    Args:
        quaternion: Quaternion batch ending in four wxyz values.
        vectors: Vector batch broadcastable with ``quaternion`` except for width.

    Returns:
        World-frame vectors with the same shape as ``vectors``.
    """
    quat = np.asarray(quaternion, dtype=np.float64)
    values = np.asarray(vectors, dtype=np.float64)
    if quat.shape[-1] != 4 or values.shape[-1] != 3:
        raise ValueError("quaternion and vectors must end in widths four and three")
    if not np.isfinite(quat).all() or not np.isfinite(values).all():
        raise ValueError("quaternion and vectors must be finite")
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if np.any(norm <= np.finfo(np.float64).eps):
        raise ValueError("quaternion must have nonzero norm")
    unit = quat / norm
    q_vector = unit[..., 1:]
    twice_cross = 2.0 * np.cross(q_vector, values)
    return values + unit[..., :1] * twice_cross + np.cross(q_vector, twice_cross)


BIAS_SCALAR_FIELDS = (
    "object_position_half_range_m",
    "object_orientation_half_range_rad",
    "object_joint_half_range_rad",
)


def validate_observation_bias(
    value: object, joint_names: Sequence[str], hand_joints: Sequence[str]
) -> dict[str, object]:
    """Per-episode constant sensing errors; the finger encoder offset is a hand-only term."""
    bias = string_mapping(value, "observation bias")
    if set(bias) != {"enabled", "schedule", *BIAS_SCALAR_FIELDS, "finger_joint_half_range_rad"}:
        raise ValueError("observation bias fields changed")
    finger = _nonnegative_float(bias["finger_joint_half_range_rad"], "finger bias half range")
    return validate_observation_bias_contract({
        "enabled": bias["enabled"],
        "schedule": bias["schedule"],
        **{name: bias[name] for name in BIAS_SCALAR_FIELDS},
        "robot_joint_half_range_rad": [
            finger if name in hand_joints else 0.0 for name in joint_names
        ],
    }, len(joint_names))


def validate_observation_bias_contract(value: object, joint_count: int) -> dict[str, object]:
    """Validate the persisted bias block shared by the recipe and task spec."""
    bias = string_mapping(value, "observation bias")
    if set(bias) != {"enabled", "schedule", *BIAS_SCALAR_FIELDS, "robot_joint_half_range_rad"}:
        raise ValueError("observation bias contract fields changed")
    if not isinstance(bias["enabled"], bool):
        raise TypeError("observation_bias.enabled must be boolean")
    if bias["schedule"] != "reset":
        raise ValueError("observation_bias.schedule must be reset")
    joints = bias["robot_joint_half_range_rad"]
    if not isinstance(joints, list) or len(joints) != joint_count:
        raise ValueError("observation bias joint ranges must match the joint count")
    return {
        "enabled": bias["enabled"],
        "schedule": "reset",
        **{name: _nonnegative_float(bias[name], f"observation_bias.{name}")
           for name in BIAS_SCALAR_FIELDS},
        "robot_joint_half_range_rad": [
            _nonnegative_float(item, "observation bias joint range") for item in joints
        ],
    }


def validate_observation_lag(value: object) -> dict[str, object]:
    """Validate fractional control-step delays and the selected sensor groups."""
    import math

    lag = dict(string_mapping(value, "observation lag"))
    if set(lag) - {"schedule"} != {"enabled", "range_steps", "groups"} or not isinstance(
        lag["enabled"], bool
    ):
        raise ValueError("observation lag fields changed")
    if lag.get("schedule", "reset") not in {"init", "reset"}:
        raise ValueError("observation_lag.schedule must be init or reset")
    bounds = lag["range_steps"]
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("observation lag range_steps must have two bounds")
    lo, hi = (float(x) for x in bounds)
    if not math.isfinite(lo + hi) or not 0 <= lo <= hi:
        raise ValueError("observation lag bounds must be finite, nonnegative and ordered")
    groups = lag["groups"]
    if (
        not isinstance(groups, list)
        or len(set(groups)) != len(groups)
        or set(groups) - {"object", "wrist", "hand"}
    ):
        raise ValueError("observation lag groups must select object, wrist and/or hand")
    return lag
