"""Shared result assembly for the TRACKING training runtimes.

This module is the single surface for the pieces every training runtime
assembles into its product: request provenance, stable fingerprints, scene
closure checks, controller compatibility, runtime metadata, deterministic
result JSON and the transient launch retention. Per-algorithm training payloads
stay in each ``training/<algorithm>.py``.
"""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from leanretarget.contracts import ControllerCompatibility, PolicyController, PolicySpec
from leanretarget.fields import file_sha256, json_fingerprint, string_mapping, text
from leanretarget.physics_retarget.tracking.registry import TASK_NAME
from leanretarget.physics_retarget.tracking.task_spec import TASK_SPEC_SCHEMA


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Validated private worker output and its existing controller object."""

    path: Path
    result: Mapping[str, object]
    checkpoint_path: Path
    checkpoint_sha256: str
    policy: PolicySpec
    compatibility: ControllerCompatibility
    trainer_configuration: Mapping[str, object]
    configuration: Mapping[str, object]
    configuration_fingerprint: str
    runtime: Mapping[str, object]
    provenance: Mapping[str, object]
    controller: PolicyController

    def cleanup(self) -> None:
        """Remove this private result directory."""
        if self.path.is_dir():
            shutil.rmtree(self.path)


@dataclass(frozen=True, slots=True)
class TrainingLaunch:
    """Retained training result and its transient output directory."""

    path: Path
    elapsed_s: float
    result: TrainingResult

    def cleanup(self) -> None:
        """Remove the retained private result parent."""
        if self.path.is_dir():
            shutil.rmtree(self.path)


def runtime_metadata(device: str, *, sim_backend: str = "mujoco") -> dict[str, object]:
    """Capture versions for the benchmark training environment.

    Args:
        device: Selected training device.
        sim_backend: Training simulator backend.

    Returns:
        Runtime package versions and training identity.
    """
    packages = (
        "unilab",
        "unisim-core",
        "mujoco",
        "mjbatch-uni",
        "mujoco-warp",
        "warp-lang",
        "rsl-rl-lib",
        "torch",
        "numpy",
    )
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "schema_version": "leanretarget.rl_tracking_unilab_runtime.v1",
        "python": sys.version.split()[0],
        "packages": versions,
        "task_name": "ReferenceTracking",
        "sim_backend": sim_backend,
        "device": device,
    }


def controller_compatibility(
    provenance: Mapping[str, object], program: object, *, sim_backend: str = "mujoco"
) -> ControllerCompatibility:
    """Build the existing controller contract from source and MJCF scene provenance."""
    source = string_mapping(provenance.get("source"), "training provenance source")
    source_id = text(source.get("robot_representation_id"), "source representation identity")
    source_fingerprint = _sha256(
        source.get("robot_representation_fingerprint"), "source representation fingerprint"
    )
    scene_id = text(source.get("scene_representation_id"), "scene representation identity")
    scene_fingerprint = _sha256(
        source.get("scene_representation_fingerprint"), "scene representation fingerprint"
    )
    bridge: Mapping[str, object] = {}
    consumers: Mapping[str, str] = {}
    if (source_id, source_fingerprint) != (scene_id, scene_fingerprint):
        transition = string_mapping(
            provenance.get("representation_transition"), "scene representation transition"
        )
        if transition.get("status") != "passed_selected_frame_kinematic_check":
            raise ValueError(
                "rl_tracking Controller requires a passed P3 scene representation check"
            )
        bridge_core: dict[str, object] = {
            "bridge_id": "kinematics_unilab_selected_frame_kinematic_v1",
            "schema_version": "1",
            "status": "passed",
            "source": {
                "representation_id": source_id,
                "representation_fingerprint": source_fingerprint,
            },
            "deployment": {
                "representation_id": scene_id,
                "representation_fingerprint": scene_fingerprint,
            },
            "scene_manifest_sha256": _sha256(
                provenance.get("scene_manifest_sha256"), "scene manifest checksum"
            ),
            "selected_frame_checks": dict(transition),
            "non_claims": [
                "dynamic_equivalence",
                "collision_mesh_equivalence",
                "actuator_equivalence",
            ],
        }
        bridge = {**bridge_core, "evidence_fingerprint": json_fingerprint(bridge_core)}
        consumers = {"planning_training": scene_id}
    components = {
        name: tuple(_string_tuple(names, f"component {name} joints"))
        for name, names in string_mapping(
            source.get("component_joint_names"), "component joint names"
        ).items()
    }
    objects = {
        name: tuple(_string_tuple(names, f"object {name} joints", allow_empty=True))
        for name, names in string_mapping(
            source.get("object_joint_names"), "object joint names"
        ).items()
    }
    return ControllerCompatibility(
        robot_id=text(source.get("robot_id"), "robot identity"),
        robot_asset_fingerprint=_sha256(
            source.get("robot_asset_fingerprint"), "robot asset fingerprint"
        ),
        source_robot_representation_id=source_id,
        source_robot_representation_fingerprint=source_fingerprint,
        robot_representation_id=scene_id,
        robot_representation_fingerprint=scene_fingerprint,
        representation_bridge=bridge,
        representation_consumer_contract=consumers,
        component_joint_names=components,
        object_joint_names=objects,
        control_dt_s=1.0 / float(getattr(program, "task_fps")),
        extras={
            "method": "rl_tracking",
            "retarget_backend": "unilab",
            "sim_backend": sim_backend,
            "task_name": "ReferenceTracking",
            "physical_rollout": False,
            "action_contract": dict(getattr(program, "action_contract")),
        },
    )


def assemble_training_result(
    *,
    root,
    result,
    checkpoint_path,
    checkpoint_sha256,
    policy,
    compatibility,
    trainer,
    configuration,
    runtime,
    provenance,
):
    """Assemble already validated in-memory values for training and external loading."""
    configuration_fingerprint = json_fingerprint(configuration)
    execution_metadata = {
        "method": "rl_tracking",
        "retarget_backend": "unilab",
        "sim_backend": result["sim_backend"],
        "task_name": TASK_NAME,
        "physical_rollout": False,
        "request_fingerprint": result["request_fingerprint"],
        "configuration_fingerprint": configuration_fingerprint,
        "task_clock": provenance["task_clock"],
        "source_window": provenance["source_window"],
        "scene_manifest_sha256": provenance["scene_manifest_sha256"],
    }
    if "action" in provenance:
        execution_metadata["action"] = provenance["action"]
    controller = PolicyController(
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        policy=policy,
        compatibility=compatibility,
        trainer_configuration=string_mapping(trainer.get("configuration"), "trainer configuration"),
        trainer_fingerprint=_sha256(
            trainer.get("configuration_fingerprint"), "trainer fingerprint"
        ),
        execution_metadata=execution_metadata,
        environment_lock=runtime,
        lineage={
            "request_fingerprint": result["request_fingerprint"],
            "scene_manifest_sha256": provenance["scene_manifest_sha256"],
            "scene_closure_fingerprint": provenance["scene_closure_fingerprint"],
            "source_window": provenance["source_window"],
            "configuration_fingerprint": configuration_fingerprint,
        },
    )
    return TrainingResult(
        path=root,
        result=result,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        policy=policy,
        compatibility=compatibility,
        trainer_configuration=string_mapping(trainer["configuration"], "trainer configuration"),
        configuration=configuration,
        configuration_fingerprint=configuration_fingerprint,
        runtime=runtime,
        provenance=provenance,
        controller=controller,
    )


def request_provenance(
    manifest: Mapping[str, object], task_spec: Mapping[str, object], program: object
) -> dict[str, object]:
    """Extract the P3 identities that make a controller result inspectable."""
    if manifest.get("schema_version") != "leanretarget.rl_tracking_scene.v1":
        raise ValueError("unsupported TRACKING scene manifest")
    if manifest.get("mode") != "Explore":
        raise ValueError("training accepts only Explore scene jobs")
    inputs = string_mapping(manifest.get("inputs"), "scene inputs")
    robot = string_mapping(inputs.get("robot_asset"), "scene robot asset")
    reference = string_mapping(manifest.get("reference_bundle"), "scene reference bundle")
    source_window = string_mapping(manifest.get("source_window"), "scene source window")
    clock = string_mapping(task_spec.get("clock"), "task clock")
    target = string_mapping(task_spec.get("target_object"), "task target object")
    scene = string_mapping(task_spec.get("scene"), "task scene")
    if task_spec.get("schema_version") not in {
        TASK_SPEC_SCHEMA,
    }:
        raise ValueError("task spec schema changed")
    if (
        scene.get("scene_xml") != "scene/scene.xml"
        or scene.get("scene_manifest") != "scene/scene_manifest.json"
    ):
        raise ValueError("task scene paths changed")
    component_joint_names = {
        name: list(
            _string_tuple(
                string_mapping(value, f"reference component {name}").get("joint_names"),
                f"reference component {name} joints",
            )
        )
        for name, value in string_mapping(
            reference.get("robot_components"), "reference components"
        ).items()
    }
    action_names = list(
        _string_tuple(
            string_mapping(task_spec["robot"], "task robot").get("joint_names"),
            "task robot joints",
        )
    )
    component_actions = tuple(name for names in component_joint_names.values() for name in names)
    if (
        not component_joint_names
        or len(component_actions) != len(set(component_actions))
        or set(component_actions) != set(action_names)
    ):
        raise ValueError("task robot joints differ from source component mapping")
    action_names = task_spec["control"].get("action_names", action_names)
    # Task joints address the simulator; source compatibility uses semantic names.
    roots = target.get("roots", [target])
    objects = manifest.get("objects") or {roots[0]["instance_id"]: manifest["object_bindings"]}
    joint_bindings = {
        f"{instance}/{name}": scene_name
        for instance, binding in objects.items() for name, scene_name in binding["joints"].items()
    }
    source_by_scene_joint = {scene_name: name for name, scene_name in joint_bindings.items()}
    if len(source_by_scene_joint) != len(joint_bindings):
        raise ValueError("object joint bindings must map to unique scene joints")
    scene_joint_names = _string_tuple(
        target.get("joint_names"), "target object joints", allow_empty=True
    )
    if any(name not in source_by_scene_joint for name in scene_joint_names):
        raise ValueError("task object joints are missing source bindings")
    source = {
        "robot_id": robot["robot_id"],
        "robot_asset_fingerprint": _sha256(
            robot.get("aggregate_fingerprint"), "scene robot asset fingerprint"
        ),
        "robot_representation_id": text(
            robot.get("reference_representation_id"), "source representation identity"
        ),
        "robot_representation_fingerprint": _sha256(
            robot.get("reference_representation_fingerprint"),
            "source representation fingerprint",
        ),
        "scene_representation_id": text(
            robot.get("scene_representation_id"), "scene representation identity"
        ),
        "scene_representation_fingerprint": _sha256(
            robot.get("scene_representation_fingerprint"), "scene representation fingerprint"
        ),
        "component_joint_names": component_joint_names,
        "object_joint_names": {
            root["instance_id"]: [
                name for scene_name in scene_joint_names
                for name, bound_name in objects[root["instance_id"]]["joints"].items()
                if bound_name == scene_name
            ] for root in roots
        },
        "action_names": action_names,
    }
    if int(clock.get("frame_count", 0)) != getattr(program, "frame_count"):
        raise ValueError("task clock frame count differs from finite program")
    transition = string_mapping(
        manifest.get("representation_transition"), "scene representation transition"
    )
    if (
        source["robot_representation_id"] != source["scene_representation_id"]
        and transition.get("status") != "passed_selected_frame_kinematic_check"
    ):
        raise ValueError("Controller export requires the P3 selected-frame scene check to pass")
    result = {
        "source_window": dict(source_window),
        "task_clock": dict(clock),
        **({"target_object_instance_id": roots[0]["instance_id"]} if len(roots) == 1 else
           {"target_object_instance_ids": [root["instance_id"] for root in roots]}),
        "source": source,
        "representation_transition": dict(transition),
        "action": dict(getattr(program, "action_contract")),
    }
    if "action_reference" in task_spec:
        result["action_base_source"] = "action_reference"
    result["lifecycle"] = dict(string_mapping(task_spec.get("lifecycle"), "task lifecycle"))
    return result


def validate_scene_closure(root: Path, manifest: Mapping[str, object]) -> None:
    """Verify the authored scene files before handing paths to the worker."""
    files = string_mapping(manifest.get("files"), "scene files")
    if not files:
        raise ValueError("scene manifest must describe a non-empty file closure")
    for relative, record in files.items():
        target = _scoped_file(root / "scene", relative)
        expected = string_mapping(record, f"scene file {relative}")
        if set(expected) != {"sha256"} or file_sha256(target) != _sha256(
            expected["sha256"], f"scene file {relative} checksum"
        ):
            raise ValueError(f"scene file checksum mismatch: {relative}")


def _scoped_file(root: Path, value: object) -> Path:
    """Resolve one relative regular file without traversal or symlink following."""
    relative = _relative_path(value, "protocol file path")
    path = root / relative
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    resolved = path.resolve()
    if root.resolve() not in resolved.parents:
        raise ValueError("protocol file must remain inside its root")
    return resolved


def _relative_path(value: object, label: str) -> str:
    """Validate portable slash-separated paths used in JSON records."""
    raw = text(value, label)
    relative = PurePosixPath(raw)
    if relative.is_absolute() or ".." in relative.parts or raw != relative.as_posix():
        raise ValueError(f"{label} must be a local relative path")
    return raw


def write_json(path: Path, value: Mapping[str, object]) -> None:
    """Write compact deterministic JSON only after checking finite values."""
    json_fingerprint(value)
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _sha256(value: object, label: str) -> str:
    """Require one lowercase SHA-256 digest."""
    digest = text(value, label).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return digest


def _string_tuple(value: object, label: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    """Require a JSON sequence of unique names."""
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{label} must be a list")
    result = tuple(text(item, label) for item in value)
    if (not allow_empty and not result) or len(result) != len(set(result)):
        raise ValueError(f"{label} must contain unique names")
    return result


__all__ = [
    "TrainingLaunch",
    "TrainingResult",
    "assemble_training_result",
    "controller_compatibility",
    "request_provenance",
    "runtime_metadata",
    "validate_scene_closure",
    "write_json",
]
