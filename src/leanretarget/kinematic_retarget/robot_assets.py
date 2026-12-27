"""Build method-independent robot assets from resolved Hydra configuration."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

from leanretarget.contracts import (
    RobotAssetEntry,
    RobotAssetRepresentation,
    RobotAssetSpec,
    RobotComponentSpec,
)
from leanretarget.fields import string_mapping, text

# Older references store the former URDF name in their asset fingerprints.
URDF_FORMATS = ("urdf", "drake_urdf")

_ROBOT_FIELDS = {"name", "embodiment", "components", "representations", "legacy_representation"}
_MODEL_FIELDS = {"package", "asset_directory", "format"}
_REPRESENTATION_FIELDS = _MODEL_FIELDS | {
    "file",
    "entries",
    "default_entry",
    "version",
    "consumers",
    "semantics",
}
_COMPONENT_REQUIRED_FIELDS = {
    "hand_side",
    "joint_names",
    "joint_units",
    "wrist_site",
    "landmark_sites",
    "finger_joint_groups",
}
_COMPONENT_OPTIONAL_FIELDS = {
    "open_joint_positions",
    "rest_joint_positions",
    "joint_limit_overrides",
    "wrist_position_offset_xyz",
    "wrist_orientation_offset_wxyz",
}


def build_configured_robot_asset(
    configuration: Mapping[str, object],
) -> RobotAssetSpec:
    """Build one validated robot asset from a fully resolved robot config.

    Args:
        configuration: Resolved Hydra robot mapping with model and component semantics.

    Returns:
        Robot asset whose fingerprint covers both packaged files and semantic config.
    """
    if "source" in configuration:
        from leanretarget.h2r.robot import resolve_robot

        resolved, source = resolve_robot(configuration)
        package_root = (Path(source["task"]) / source["package"]).resolve()
        asset = _build_configured_robot_asset(resolved, package_root=package_root)
        return replace(
            asset, source=source, configuration={**asset.configuration, "source": source}
        )
    return _build_configured_robot_asset(configuration)


def urdf_representation_id(asset: RobotAssetSpec) -> str:
    """Select the configured URDF name, preserving the identity of saved assets."""
    return next((name for name in URDF_FORMATS if name in asset.representations), "urdf")


def robot_asset_root(asset: RobotAssetSpec, representation: RobotAssetRepresentation) -> Path:
    """Locate the representation's resource directory for package or bundle inputs."""
    config = asset.configuration["representations"][representation.representation_id]
    directory = Path(config["asset_directory"])
    relative = representation.package_entry_path.relative_to(directory)
    root = representation.model_path
    for _ in relative.parts:
        root = root.parent
    return root


def _build_configured_robot_asset(
    configuration: Mapping[str, object],
    *,
    package_root: Path | None = None,
) -> RobotAssetSpec:
    """Build a robot asset from its packaged representations."""
    robot = string_mapping(configuration, "robot configuration")
    fields = set(robot) - {
        "normalization", "joint_scales", "contact_mapping", "neutral_pose", "parking_pose",
        "lean_ik_joint_scale", "kinematic_retarget", "sim_hz", "rl_target_lpf",
    }
    if fields != _ROBOT_FIELDS:
        raise ValueError(
            "robot configuration fields differ: "
            f"missing={sorted(_ROBOT_FIELDS - fields)}, unknown={sorted(fields - _ROBOT_FIELDS)}"
        )
    robot_id = text(robot.get("name"), "robot.name")
    embodiment = text(robot.get("embodiment"), "robot.embodiment")

    raw_components = string_mapping(robot.get("components"), "robot.components")
    if not raw_components:
        raise ValueError("robot.components must contain at least one component")
    components: dict[str, RobotComponentSpec] = {}
    component_configuration: dict[str, object] = {}
    for component_name, raw_component in raw_components.items():
        name = text(component_name, "robot component name")
        component, resolved = _build_component(
            string_mapping(raw_component, f"robot.components.{name}"), name
        )
        components[name] = component
        component_configuration[name] = resolved

    raw_representations = string_mapping(robot.get("representations"), "robot.representations")
    if not raw_representations:
        raise ValueError("robot.representations must contain at least one representation")
    representations = {}
    resolved_representations: dict[str, object] = {}
    for raw_name, raw_representation in sorted(raw_representations.items()):
        representation_id = text(raw_name, "robot representation identity")
        representation, resolved = _build_representation(
            representation_id,
            string_mapping(
                raw_representation,
                f"robot.representations.{representation_id}",
            ),
            components,
            f"robot.representations.{representation_id}",
            package_root=package_root,
        )
        representations[representation_id] = representation
        resolved_representations[representation_id] = resolved
    legacy_representation_id = text(
        robot.get("legacy_representation"), "robot.legacy_representation"
    )
    if legacy_representation_id not in representations:
        raise ValueError("robot.legacy_representation must name a declared representation")
    resolved_configuration = {
        "name": robot_id,
        "embodiment": embodiment,
        "legacy_representation": legacy_representation_id,
        "representations": resolved_representations,
        "components": component_configuration,
    }
    legacy_representation = representations[legacy_representation_id]
    asset_fingerprint = _json_fingerprint(
        {
            "robot_id": robot_id,
            "embodiment": embodiment,
            "components": component_configuration,
            "legacy_representation": legacy_representation_id,
            "representations": {
                name: representation.identity_mapping()
                for name, representation in sorted(representations.items())
            },
        }
    )
    # Optimization scales are saved configuration, not physical asset identity.
    # Keep only the IK scale; downstream stages read and validate their own
    # scales from the current robot config when they start.
    if "joint_scales" in robot:
        scales = _json_mapping(robot["joint_scales"], "robot.joint_scales")
        # Normalize the former key when rebuilding a saved reference.
        if "lean_ik" in scales and "kinematic_retarget" not in scales:
            scales["kinematic_retarget"] = scales.pop("lean_ik")
        if "kinematic_retarget" in scales:
            resolved_configuration["joint_scales"] = {"kinematic_retarget": scales["kinematic_retarget"]}
    elif "lean_ik_joint_scale" in robot:
        # Previously saved D01-W references used a flat IK scale entry.
        scale = _json_mapping(robot["lean_ik_joint_scale"], "robot.lean_ik_joint_scale")
        scale["joint_overrides"] = scale.pop("overrides")
        resolved_configuration["joint_scales"] = {"kinematic_retarget": scale}
    if "normalization" in robot:
        normalization = _json_mapping(robot["normalization"], "robot.normalization")
        resolve_dof_scales(normalization, components, (), ())
        resolved_configuration["normalization"] = normalization
    if "neutral_pose" in robot:
        resolved_configuration["neutral_pose"] = {
            name: _float(angle, f"robot.neutral_pose.{name}")
            for name, angle in string_mapping(robot["neutral_pose"], "robot.neutral_pose").items()
        }
    if "parking_pose" in robot:
        resolved_configuration["parking_pose"] = _parking_pose(robot["parking_pose"], components)
    # Mapping is available to the editor; kinematic tasks omit it from saved robot config.
    if robot.get("contact_mapping") is not None:
        resolved_configuration["contact_mapping"] = _json_mapping(
            robot["contact_mapping"], "robot.contact_mapping"
        )
    return RobotAssetSpec(
        robot_id=robot_id,
        embodiment=embodiment,
        model_format=legacy_representation.format_family,
        model_path=legacy_representation.model_path,
        asset_fingerprint=asset_fingerprint,
        components=components,
        configuration=resolved_configuration,
        representations=representations,
        legacy_representation_id=legacy_representation_id,
    )


def _parking_pose(raw, components):
    """Every joint of each hand's component: a scalar, or a pose joint's 7 position values.

    Joint limits are checked where the model is loaded.
    """
    from leanretarget.contracts.reference import POSE_UNIT

    pose = string_mapping(raw, "robot.parking_pose")
    sides = {component.hand_side: component for component in components.values()}
    if set(pose) - set(sides):
        raise ValueError(f"robot.parking_pose has unknown hands {sorted(set(pose) - set(sides))}")
    result = {}
    for side, raw_hand in pose.items():
        hand = string_mapping(raw_hand, f"robot.parking_pose.{side}")
        component = sides[side]
        expected = set(component.joint_names)
        if set(hand) != expected:
            raise ValueError(
                f"robot.parking_pose.{side} must cover every joint of its hand: "
                f"missing={sorted(expected - set(hand))}, unexpected={sorted(set(hand) - expected)}"
            )
        values = {}
        for name, unit in zip(component.joint_names, component.joint_units, strict=True):
            label = f"robot.parking_pose.{side}.{name}"
            if unit == POSE_UNIT:
                value = hand[name]
                if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 7:
                    raise ValueError(f"{label} must be [x, y, z, qw, qx, qy, qz]")
                value = [_float(item, label) for item in value]
                if abs(math.hypot(*value[3:]) - 1.0) > 1e-6:
                    raise ValueError(f"{label} needs a unit quaternion")
                values[name] = value
            else:
                values[name] = _float(hand[name], label)
        result[side] = values
    return result


def absent_hand_joint_names(profile_components, absent_components, active_joints):
    """Identify joints to omit without swallowing unknown scale overrides."""
    absent_joints = set()
    for name in absent_components:
        component = profile_components[name]
        absent_joints.update(component.get("joint_names", ()))
        for group in component.get("finger_joint_groups", {}).values():
            absent_joints.update(group)
        # h2r supplies wrist names only for the hands in the task. The supported
        # profiles use matching left_/right_ names on the other wrist.
        side = component["hand_side"]
        other_prefix = "right_" if side == "left" else "left_"
        absent_joints.update(
            f"{side}_{joint.removeprefix(other_prefix)}"
            for joint in active_joints if joint.startswith(other_prefix)
        )
    return absent_joints.difference(active_joints)


def bind_joint_scale(robot, use, robot_id, components):
    """Select one acceleration scale of a robot profile for a reference's components.

    The profile holds every hand of the model. Skip known joints of absent hands
    and validate all remaining overrides against the reference.

    Args:
        robot: Resolved top-level robot profile.
        use: Acceleration entry under ``robot.joint_scales``.
        robot_id: Robot ID of the reference the scale is bound to.
        components: Reference components exposing joint names and units.

    Returns:
        The saved ``{"joint_scale": spec}`` normalization shape.
    """
    if robot.get("name") != robot_id:
        raise ValueError(
            f"robot={robot.get('name')} does not match the input reference robot {robot_id}"
        )
    scales = string_mapping(robot.get("joint_scales", {}), "robot.joint_scales")
    if use not in scales:
        raise ValueError(f"robot {robot_id} config lacks robot.joint_scales.{use}")
    spec = dict(string_mapping(scales[use], f"robot.joint_scales.{use}"))
    profile = string_mapping(robot.get("components"), "robot.components")
    if not set(components) <= profile.keys():
        raise ValueError("robot profile lacks a component of the input reference")
    absent = profile.keys() - components.keys()
    if absent:
        active = {name for component in components.values() for name in component.joint_names}
        omit = absent_hand_joint_names(profile, absent, active)
        spec["joint_overrides"] = {
            name: value for name, value in spec.get("joint_overrides", {}).items()
            if name not in omit
        }
    normalization = {"joint_scale": spec}
    resolve_dof_scales(normalization, components, (), ())
    return normalization


def resolve_joint_position_scales(normalization, components, joint_names, joint_units):
    """Resolve scalar position scales in consumer order against canonical joints.

    The same coordinate scale can normalize q, dq and ddq. It is neither a
    physical limit nor a solver preconditioner; time remains measured in seconds.
    """
    normalization = string_mapping(normalization, "robot.normalization")
    scale = string_mapping(normalization.get("joint_scale"), "normalization.joint_scale")
    defaults = string_mapping(scale.get("default_by_unit", {}), "joint_scale.default_by_unit")
    overrides = string_mapping(scale.get("joint_overrides", {}), "joint_scale.joint_overrides")
    canonical = {}
    for component in components.values():
        for name, unit in zip(component.joint_names, component.joint_units, strict=True):
            if name in canonical and canonical[name] != unit:
                raise ValueError(f"inconsistent canonical unit for joint {name}")
            canonical[name] = unit
    if set(defaults) - {"m", "rad"}:
        raise ValueError("joint_scale defaults support only scalar m/rad units")
    if set(overrides) - set(canonical):
        raise ValueError(f"unknown joint_scale joints: {sorted(set(overrides) - set(canonical))}")
    for name, value in (*defaults.items(), *overrides.items()):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"joint_scale {name} must be positive and finite, not bool")
    for name in overrides:
        if canonical[name] not in {"m", "rad"}:
            raise ValueError(f"joint_scale requires scalar m/rad joint: {name}")
    result = []
    for name, unit in zip(joint_names, joint_units, strict=True):
        if name not in canonical or canonical[name] != unit:
            raise ValueError(f"joint_scale canonical joint/unit mismatch: {name} ({unit})")
        if unit not in {"m", "rad"}:
            raise ValueError(f"joint_scale requires scalar m/rad joint: {name}")
        value = overrides.get(name, defaults.get(unit))
        if value is None:
            raise ValueError(f"missing joint_scale for {name} ({unit})")
        result.append(float(value))
    return result


def is_grouped_scale(spec):
    """Whether a scale uses the ``arm``/``fingers``/``joint_overrides`` form of Lean IK."""
    return isinstance(spec, Mapping) and bool({"arm", "fingers"} & set(spec))


def resolve_dof_scales(normalization, components, joint_names, joint_units, arm_joints=()):
    """Resolve position scales per dof in consumer joint order.

    Two forms are accepted. The former ``default_by_unit`` plus ``joint_overrides`` gives one
    value per scalar joint (see ``resolve_joint_position_scales``). The grouped form of Lean IK
    gives ``arm: {translation, rotation}``, ``fingers`` and ``joint_overrides``: a pose joint
    takes the translation for its three linear dofs and the rotation for its three angular
    dofs, a scalar arm joint the one matching its unit, every other joint ``fingers``. The arm
    gives only the keys its joints use (an all-hinge arm only ``rotation``). A pose joint
    override gives both keys.

    Args:
        normalization: ``{"joint_scale": spec}``.
        components: Canonical components exposing joint names and units.
        joint_names, joint_units: Consumer joints; pose joints take six values.
        arm_joints: Names of the arm joints; the remaining joints are fingers.
    """
    from leanretarget.contracts.reference import JOINT_UNITS, POSE_UNIT

    normalization = string_mapping(normalization, "robot.normalization")
    scale = string_mapping(normalization.get("joint_scale"), "normalization.joint_scale")
    if not is_grouped_scale(scale):
        return resolve_joint_position_scales(normalization, components, joint_names, joint_units)
    canonical = {}
    for component in components.values():
        for name, unit in zip(component.joint_names, component.joint_units, strict=True):
            if name in canonical and canonical[name] != unit:
                raise ValueError(f"inconsistent canonical unit for joint {name}")
            canonical[name] = unit
    if set(scale) - {"arm", "fingers", "joint_overrides"}:
        raise ValueError("grouped joint_scale takes only arm, fingers and joint_overrides")

    def positive(value, label):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"joint_scale {label} must be positive and finite, not bool")
        return float(value)

    def pair(value, label, required=("translation", "rotation")):
        """(translation, rotation); an arm without slide joints may give only its rotation."""
        value = string_mapping(value, f"joint_scale {label}")
        if not value or set(value) - {"translation", "rotation"} or set(required) - set(value):
            needs = " and ".join(required) or "translation and/or rotation"
            raise ValueError(f"joint_scale {label} takes {needs} (m, rad)")
        return tuple(
            positive(value[key], label) if key in value else None
            for key in ("translation", "rotation")
        )

    arm = pair(scale.get("arm"), "arm", required=())

    def arm_scale(index, name):
        if arm[index] is None:
            key = ("translation", "rotation")[index]
            raise ValueError(f"joint_scale arm needs {key} for joint {name}")
        return arm[index]

    fingers = positive(scale.get("fingers"), "fingers")
    overrides = string_mapping(scale.get("joint_overrides", {}), "joint_scale.joint_overrides")
    if set(overrides) - set(canonical):
        raise ValueError(f"unknown joint_scale joints: {sorted(set(overrides) - set(canonical))}")
    resolved = {
        name: pair(value, name) if canonical[name] == POSE_UNIT else positive(value, name)
        for name, value in overrides.items()
    }
    arm_joints = set(arm_joints)
    result = []
    for name, unit in zip(joint_names, joint_units, strict=True):
        if name not in canonical or canonical[name] != unit or unit not in JOINT_UNITS:
            raise ValueError(f"joint_scale canonical joint/unit mismatch: {name} ({unit})")
        if unit == POSE_UNIT:
            translation, rotation = resolved.get(name) or (arm_scale(0, name), arm_scale(1, name))
            result.extend([translation] * 3 + [rotation] * 3)
        elif name in resolved:
            result.append(resolved[name])
        elif name in arm_joints:
            result.append(arm_scale(0 if unit == "m" else 1, name))
        else:
            result.append(fingers)
    return result


def _build_representation(
    representation_id: str,
    raw: Mapping[str, object],
    components: Mapping[str, RobotComponentSpec],
    label: str,
    *,
    package_root: Path | None = None,
) -> tuple[RobotAssetRepresentation, dict[str, object]]:
    """Build one package-owned representation and fingerprint its closure."""
    required_fields = _MODEL_FIELDS | {"version", "consumers", "semantics"}
    _require_fields(raw, required_fields, _REPRESENTATION_FIELDS, label)
    package = text(raw.get("package"), f"{label}.package")
    asset_directory = (
        Path(".") if raw.get("asset_directory") == "." and package_root is not None
        else _relative_path(raw.get("asset_directory"), f"{label}.asset_directory")
    )
    has_file = "file" in raw
    has_entries = "entries" in raw
    if has_file == has_entries:
        raise ValueError(f"{label} must declare exactly one of file or entries")
    model_file = _relative_path(raw.get("file"), f"{label}.file") if has_file else None
    raw_entries = _string_mapping(raw.get("entries"), f"{label}.entries") if has_entries else {}
    if has_entries and not raw_entries:
        raise ValueError(f"{label}.entries must contain at least one entry")
    default_entry = (
        text(raw.get("default_entry"), f"{label}.default_entry")
        if "default_entry" in raw
        else None
    )
    if has_file and "default_entry" in raw:
        raise ValueError(f"{label}.default_entry requires entries")
    if has_entries and default_entry is not None and default_entry not in raw_entries:
        raise ValueError(f"{label}.default_entry must name a declared entry")
    format_family = text(raw.get("format"), f"{label}.format")
    version = text(raw.get("version"), f"{label}.version")
    consumers = _string_tuple(raw.get("consumers"), f"{label}.consumers")
    if not consumers or len(set(consumers)) != len(consumers):
        raise ValueError(f"{label}.consumers must be non-empty and unique")
    semantics = _json_mapping(raw.get("semantics"), f"{label}.semantics")
    _validate_representation_semantics(semantics, components, label)

    if package_root is None:
        package_root = Path(str(files(package))).resolve()
    unresolved_asset_root = package_root / asset_directory
    if unresolved_asset_root.is_symlink():
        raise ValueError(f"{label}.asset_directory must not be a symlink")
    asset_root = unresolved_asset_root.resolve()
    if package_root != asset_root and package_root not in asset_root.parents:
        raise ValueError(f"{label}.asset_directory escapes its package")
    if not asset_root.is_dir():
        raise FileNotFoundError(f"packaged robot asset directory is missing: {asset_root}")
    entry_files: dict[str, Path]
    if model_file is not None:
        entry_files = {"default": model_file}
    else:
        entry_files = {
            entry_id: _relative_path(entry_file, f"{label}.entries.{entry_id}")
            for entry_id, entry_file in raw_entries.items()
        }
    entries: dict[str, RobotAssetEntry] = {}
    for entry_id, entry_file in sorted(entry_files.items()):
        unresolved_model_path = asset_root / entry_file
        if unresolved_model_path.is_symlink():
            raise ValueError(f"{label} entry {entry_id!r} must not be a symlink")
        resolved_model_path = unresolved_model_path.resolve()
        if asset_root not in resolved_model_path.parents:
            raise ValueError(f"{label} entry {entry_id!r} escapes its asset directory")
        if not resolved_model_path.is_file():
            raise FileNotFoundError(
                f"packaged robot model is missing for entry {entry_id!r}: {resolved_model_path}"
            )
        entries[entry_id] = RobotAssetEntry(
            entry_id=entry_id,
            package_entry_path=asset_directory / entry_file,
            model_path=resolved_model_path,
        )
    selected_entry_id = default_entry
    if selected_entry_id is None:
        selected_entry_id = "default" if model_file is not None else None
    compatibility_entry = (
        entries[selected_entry_id] if selected_entry_id is not None else entries[sorted(entries)[0]]
    )

    closure_fingerprint = _directory_fingerprint(asset_root)
    resolved: dict[str, object] = {
        "package": package,
        "asset_directory": asset_directory.as_posix(),
        "format": format_family,
        "version": version,
        "consumers": list(consumers),
        "semantics": semantics,
    }
    if model_file is not None:
        resolved["file"] = model_file.as_posix()
    else:
        resolved["entries"] = {
            entry_id: entry.package_entry_path.relative_to(asset_directory).as_posix()
            for entry_id, entry in sorted(entries.items())
        }
    if default_entry is not None:
        resolved["default_entry"] = default_entry
    representation_fingerprint = _json_fingerprint(
        {
            "representation_id": representation_id,
            "configuration": resolved,
            "dependency_closure_fingerprint": closure_fingerprint,
        }
    )
    return (
        RobotAssetRepresentation(
            representation_id=representation_id,
            version=version,
            format_family=format_family,
            package=package,
            package_entry_path=compatibility_entry.package_entry_path,
            model_path=compatibility_entry.model_path,
            dependency_closure_fingerprint=closure_fingerprint,
            representation_fingerprint=representation_fingerprint,
            consumers=consumers,
            semantics=semantics,
            entries=entries if has_entries else {},
            default_entry=default_entry,
        ),
        resolved,
    )


def _validate_representation_semantics(
    semantics: Mapping[str, object],
    components: Mapping[str, RobotComponentSpec],
    label: str,
) -> None:
    """Require representation naming to cover the public robot component mapping."""
    required = {
        "frame",
        "length_unit",
        "angle_unit",
        "quaternion_convention",
        "joint_names",
        "link_names",
    }
    missing = required - set(semantics)
    if missing:
        raise ValueError(f"{label}.semantics is missing fields: {sorted(missing)}")
    joint_names = _string_tuple(semantics.get("joint_names"), f"{label}.semantics.joint_names")
    link_names = _string_tuple(semantics.get("link_names"), f"{label}.semantics.link_names")
    if len(set(joint_names)) != len(joint_names):
        raise ValueError(f"{label}.semantics.joint_names must be unique")
    if len(set(link_names)) != len(link_names):
        raise ValueError(f"{label}.semantics.link_names must be unique")
    expected_joints = {
        joint_name
        for component in components.values()
        for joint_name in component.joint_names
    }
    if set(joint_names) != expected_joints:
        raise ValueError(
            f"{label}.semantics.joint_names must exactly cover robot components"
        )
    required_links = {
        site
        for component in components.values()
        for site in (component.wrist_site, *component.landmark_sites.values())
    }
    raw_link_mapping = semantics.get("canonical_link_mapping")
    if raw_link_mapping is None:
        if not required_links.issubset(link_names):
            raise ValueError(
                f"{label}.semantics.link_names must cover component wrist/landmark sites"
            )
    else:
        link_mapping = _string_mapping(
            raw_link_mapping, f"{label}.semantics.canonical_link_mapping"
        )
        if set(link_mapping) != required_links:
            raise ValueError(
                f"{label}.semantics.canonical_link_mapping must exactly cover component "
                "wrist/landmark sites"
            )
        if len(set(link_mapping.values())) != len(link_mapping):
            raise ValueError(
                f"{label}.semantics.canonical_link_mapping values must be unique"
            )
        if not set(link_mapping.values()).issubset(link_names):
            raise ValueError(
                f"{label}.semantics.canonical_link_mapping values must be declared in "
                "link_names"
            )
    for field_name in ("frame", "length_unit", "angle_unit", "quaternion_convention"):
        text(semantics.get(field_name), f"{label}.semantics.{field_name}")
    if "tracking_frame_type" in semantics:
        tracking_frame_type = text(
            semantics["tracking_frame_type"],
            f"{label}.semantics.tracking_frame_type",
        )
        if tracking_frame_type not in {"site", "body"}:
            raise ValueError(
                f"{label}.semantics.tracking_frame_type must be 'site' or 'body'"
            )


def _json_mapping(value: object, label: str) -> dict[str, object]:
    """Return a finite JSON-compatible mapping detached from Hydra containers."""
    mapping = dict(string_mapping(value, label))
    try:
        payload = json.dumps(mapping, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} must contain finite JSON-compatible data") from error
    loaded = json.loads(payload)
    if not isinstance(loaded, dict):
        raise TypeError(f"{label} must be a mapping")
    return loaded


def _build_component(
    raw: Mapping[str, object], component_name: str
) -> tuple[RobotComponentSpec, dict[str, object]]:
    """Parse one explicit robot component without robot-specific name generation.

    Args:
        raw: Resolved component mapping.
        component_name: Stable component identity used in validation labels.

    Returns:
        Validated component and its canonical JSON-compatible configuration.
    """
    allowed = _COMPONENT_REQUIRED_FIELDS | _COMPONENT_OPTIONAL_FIELDS
    _require_fields(
        raw,
        _COMPONENT_REQUIRED_FIELDS,
        allowed,
        f"robot.components.{component_name}",
    )
    prefix = f"robot.components.{component_name}"
    hand_side = text(raw.get("hand_side"), f"{prefix}.hand_side")
    joint_names = _string_tuple(raw.get("joint_names"), f"{prefix}.joint_names")
    joint_units = _string_tuple(raw.get("joint_units"), f"{prefix}.joint_units")
    wrist_site = text(raw.get("wrist_site"), f"{prefix}.wrist_site")
    landmark_sites = _string_mapping(
        raw.get("landmark_sites"), f"{prefix}.landmark_sites"
    )
    finger_joint_groups = _string_tuple_mapping(
        raw.get("finger_joint_groups"), f"{prefix}.finger_joint_groups"
    )
    open_joint_positions = _nullable_float_tuple(
        raw.get("open_joint_positions", [None] * len(joint_names)),
        f"{prefix}.open_joint_positions",
    )
    rest_joint_positions = {
        name: _float(value, f"{prefix}.rest_joint_positions.{name}")
        for name, value in string_mapping(
            raw.get("rest_joint_positions", {}), f"{prefix}.rest_joint_positions"
        ).items()
    }
    joint_limit_overrides = {
        name: {
            bound: (
                None if value is None
                else _float(value, f"{prefix}.joint_limit_overrides.{name}.{bound}")
            )
            for bound, value in string_mapping(
                bounds, f"{prefix}.joint_limit_overrides.{name}"
            ).items()
        }
        for name, bounds in string_mapping(
            raw.get("joint_limit_overrides", {}), f"{prefix}.joint_limit_overrides"
        ).items()
    }
    wrist_position_offset = _float_triplet(
        raw.get("wrist_position_offset_xyz", [0.0, 0.0, 0.0]),
        f"{prefix}.wrist_position_offset_xyz",
    )
    wrist_offset = _float_tuple(
        raw.get("wrist_orientation_offset_wxyz", [1.0, 0.0, 0.0, 0.0]),
        f"{prefix}.wrist_orientation_offset_wxyz",
    )
    component = RobotComponentSpec(
        hand_side=hand_side,
        joint_names=joint_names,
        joint_units=joint_units,
        wrist_site=wrist_site,
        landmark_sites=landmark_sites,
        finger_joint_groups=finger_joint_groups,
        open_joint_positions=open_joint_positions,
        rest_joint_positions=rest_joint_positions,
        joint_limit_overrides=joint_limit_overrides,
        wrist_position_offset_xyz=wrist_position_offset,
        wrist_orientation_offset_wxyz=wrist_offset,
    )
    resolved: dict[str, object] = {
        "hand_side": hand_side,
        "joint_names": list(joint_names),
        "joint_units": list(joint_units),
        "wrist_site": wrist_site,
        "landmark_sites": dict(landmark_sites),
        "finger_joint_groups": {
            finger: list(names) for finger, names in finger_joint_groups.items()
        },
        "open_joint_positions": list(open_joint_positions),
        "wrist_position_offset_xyz": list(wrist_position_offset),
        "wrist_orientation_offset_wxyz": list(wrist_offset),
    }
    if rest_joint_positions:
        resolved["rest_joint_positions"] = dict(rest_joint_positions)
    if joint_limit_overrides:
        resolved["joint_limit_overrides"] = joint_limit_overrides
    return component, resolved


def _require_fields(
    value: Mapping[str, object],
    required: set[str],
    allowed: set[str],
    label: str,
) -> None:
    """Reject missing and unknown declarative config fields.

    Args:
        value: Mapping being validated.
        required: Fields that must be present.
        allowed: Complete accepted field set.
        label: Human-readable validation label.

    Returns:
        None.
    """
    missing = required - set(value)
    unknown = set(value) - allowed
    if missing:
        raise ValueError(f"{label} is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{label} has unknown fields: {sorted(unknown)}")


def _relative_path(value: object, label: str) -> Path:
    """Require a non-empty relative path without parent traversal.

    Args:
        value: Candidate path string.
        label: Human-readable validation label.

    Returns:
        Validated relative path.
    """
    path = Path(text(value, label))
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"{label} must be a relative path without '..'")
    return path


def _sequence(value: object, label: str) -> Sequence[object]:
    """Require a non-string sequence.

    Args:
        value: Candidate sequence.
        label: Human-readable validation label.

    Returns:
        Validated sequence.
    """
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} must be a sequence")
    return value


def _string_tuple(value: object, label: str) -> tuple[str, ...]:
    """Convert a configured string list into an immutable tuple.

    Args:
        value: Candidate string sequence.
        label: Human-readable validation label.

    Returns:
        Tuple of validated strings.
    """
    return tuple(text(item, f"{label} item") for item in _sequence(value, label))


def _float_tuple(value: object, label: str) -> tuple[float, float, float, float]:
    """Convert a configured four-vector into a float tuple.

    Args:
        value: Candidate numeric sequence.
        label: Human-readable validation label.

    Returns:
        Four finite values for a wxyz quaternion.
    """
    items = tuple(_float(item, f"{label} item") for item in _sequence(value, label))
    if len(items) != 4:
        raise ValueError(f"{label} must contain four values")
    return items


def _float_triplet(value: object, label: str) -> tuple[float, float, float]:
    """Convert a configured three-vector into a float tuple.

    Args:
        value: Candidate numeric sequence.
        label: Human-readable validation label.

    Returns:
        Three finite position-offset values.
    """
    items = tuple(_float(item, f"{label} item") for item in _sequence(value, label))
    if len(items) != 3:
        raise ValueError(f"{label} must contain three values")
    return items


def _nullable_float_tuple(value: object, label: str) -> tuple[float | None, ...]:
    """Convert an index-aligned list of optional joint positions.

    Args:
        value: Candidate sequence containing numeric values or null entries.
        label: Human-readable validation label.

    Returns:
        Immutable optional-float values aligned with joint names.
    """
    return tuple(
        None if item is None else _float(item, f"{label} item")
        for item in _sequence(value, label)
    )


def _string_mapping(value: object, label: str) -> dict[str, str]:
    """Convert a mapping into validated string keys and values.

    Args:
        value: Candidate mapping.
        label: Human-readable validation label.

    Returns:
        Plain string mapping.
    """
    mapping = string_mapping(value, label)
    return {
        text(key, f"{label} key"): text(item, f"{label}.{key}")
        for key, item in mapping.items()
    }


def _string_tuple_mapping(value: object, label: str) -> dict[str, tuple[str, ...]]:
    """Convert configured named string lists into immutable tuples.

    Args:
        value: Candidate mapping of names to sequences.
        label: Human-readable validation label.

    Returns:
        Plain mapping of validated names to string tuples.
    """
    mapping = string_mapping(value, label)
    return {
        text(key, f"{label} key"): _string_tuple(item, f"{label}.{key}")
        for key, item in mapping.items()
    }


def _float(value: object, label: str) -> float:
    """Require a finite real scalar that is not boolean.

    Args:
        value: Candidate numeric scalar.
        label: Human-readable validation label.

    Returns:
        Finite float value.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    result = float(value)
    if not (-float("inf") < result < float("inf")):
        raise ValueError(f"{label} must be finite")
    return result


def _json_fingerprint(value: Mapping[str, object]) -> str:
    """Hash one canonical JSON-compatible mapping.

    Args:
        value: Mapping whose semantic content determines identity.

    Returns:
        Stable SHA-256 hexadecimal digest.
    """
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _directory_fingerprint(root: Path) -> str:
    """Hash relative names and bytes for one packaged robot directory.

    Args:
        root: Robot asset directory.

    Returns:
        Stable SHA-256 hexadecimal digest.
    """
    digest = hashlib.sha256()
    for candidate in root.rglob("*"):
        if candidate.is_symlink():
            raise ValueError(f"packaged robot asset closure must not contain symlinks: {candidate}")
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as stream:
            prefix = stream.read(64)
            if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(
                    f"packaged robot asset contains an unresolved Git-LFS pointer: {path}"
                )
            digest.update(prefix)
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
