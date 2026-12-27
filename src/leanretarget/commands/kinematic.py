"""Command for postprocessed-human to robot kinematic retargeting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from leanretarget.artifacts import (
    RobotKinematicReferenceArtifactWriter,
    load_postprocessed_human_demo_artifact,
)
from leanretarget.commands.artifact_inputs import prepare_artifact_inputs
from leanretarget.commands.base import CommandResult, plain_mapping, section
from leanretarget.contracts import (
    ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION,
    PostprocessedHumanDemo,
)
from leanretarget.fields import integer
from leanretarget.kinematic_retarget import (
    KinematicRetargetingRequest,
)
from leanretarget.kinematic_retarget.base import (
    KinematicRetargeterRequirements,
)
from leanretarget.kinematic_retarget.registry import (
    bootstrap_kinematic_registry,
    bootstrap_robot_registry,
)


class KinematicCommand:
    """Run one independently selected kinematic method and robot asset."""

    name = "kinematic"

    def run(self, config: DictConfig) -> CommandResult:
        """Load, retarget, and persist one robot kinematic reference.

        Args:
            config: Composed demo, method, robot, seed, and artifact configuration.

        Returns:
            Result containing source and reference identities.
        """
        artifact_input = section(config, "artifact_input")
        robot = section(config, "robot")
        artifact = section(config, "artifact")
        settings = section(config, "kinematic")
        artifact_root = Path(_text(artifact.get("root"), "artifact.root")).expanduser()
        source_path = Path(_text(artifact_input.get("path"), "artifact_input.path")).expanduser()
        prepared_source_path = _prepare_artifact_inputs(
            source_path,
            artifact_root,
            artifact_input.get("store_mismatch_policy", "prompt"),
        )
        loaded = load_postprocessed_human_demo_artifact(prepared_source_path)
        if loaded.postprocessed.provenance.postprocessor == "h2r_import":
            raise ValueError(
                "this artifact is from an older import that was not postprocessed; "
                "run leanretarget import and leanretarget postprocess again"
            )
        from leanretarget.h2r.input import h2r_binding, validate_task_robot
        binding = h2r_binding(loaded.postprocessed.demo)
        source_manifest = json.loads((loaded.path / "manifest.json").read_text(encoding="utf-8"))
        source_fingerprint = _text(
            source_manifest.get("artifact_fingerprint"),
            "postprocessed artifact fingerprint",
        )
        options = dict(plain_mapping(settings.get("method"), "kinematic.method"))
        method_name = _text(options.pop("name", None), "kinematic.method.name")
        robot_configuration = dict(plain_mapping(robot, "robot"))
        robot_name = _text(robot_configuration.get("name"), "robot.name")
        method = bootstrap_kinematic_registry().create(method_name, options)
        # Contact mapping belongs to physics training, not the saved kinematic reference.
        robot_configuration.pop("contact_mapping", None)
        # The robot package is the one sealed in the demo's task, never a separate input.
        robot_configuration["source"] = {
            "task": binding["task_path"], "robot_id": binding["robot_id"]
        }
        robot_asset = bootstrap_robot_registry().create(robot_name, robot_configuration)
        validate_task_robot(loaded.postprocessed.demo, robot_asset)
        input_window = _resolve_input_window(settings, loaded.postprocessed)
        windowed_postprocessed = loaded.postprocessed
        if input_window is not None and not input_window.is_full:
            windowed_postprocessed = _slice_postprocessed_demo(loaded.postprocessed, input_window)
        _validate_postprocessing_compatibility(method.requirements, windowed_postprocessed)
        seed = config.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("config.seed must be an integer")
        reference = method.retarget(
            KinematicRetargetingRequest(
                demo=windowed_postprocessed,
                source_artifact_fingerprint=source_fingerprint,
                robot_asset=robot_asset,
                object_assets=loaded.object_assets,
                seed=seed,
                object_collision_resources=loaded.object_collision_resources,
            )
        )
        validate_task_robot(loaded.postprocessed.demo, robot_asset, reference)
        if input_window is not None and not input_window.is_full:
            reference = _decorate_reference_with_input_window(reference, input_window)
        robot_asset_source = getattr(robot_asset, "source", {})
        provenance = replace(
            reference.provenance,
            configuration={
                **reference.provenance.configuration,
                **(
                    {}
                    if not robot_asset_source
                    else {"robot_asset_source": dict(robot_asset_source)}
                ),
            },
        )
        reference = replace(
            reference,
            schema_version=ROBOT_KINEMATIC_REFERENCE_SCHEMA_VERSION,
            provenance=provenance,
        )
        writer = RobotKinematicReferenceArtifactWriter(artifact_root)
        output_path = writer.write(reference, loaded.path)
        return CommandResult(
            self.name,
            artifacts=(output_path,),
            metadata={
                "postprocessed_demo_id": loaded.postprocessed.postprocessed_demo_id,
                "reference_id": reference.reference_id,
                "kinematic": method.name,
                "robot": robot_asset.robot_id,
                "source_artifact": str(loaded.path),
                **(
                    {}
                    if input_window is None or input_window.is_full
                    else {"input_window": input_window.to_mapping()}
                ),
            },
        )


def _prepare_artifact_inputs(
    source_path: Path,
    artifact_root: Path,
    policy: object,
) -> Path:
    """Materialize the selected postprocessed input in the active artifact store."""
    prepared = prepare_artifact_inputs(
        artifact_root,
        {"artifact_input.path": source_path},
        policy,
        allow_unmarked_manifest=True,
    )
    source = prepared["artifact_input.path"]
    assert source is not None
    return source


@dataclass(frozen=True, slots=True)
class _InputWindow:
    """One validated half-open source-frame interval."""

    start: int
    end: int
    source_frame_count: int
    source_timestamps: np.ndarray

    @property
    def is_full(self) -> bool:
        """Return whether the selected interval is the complete source."""
        return self.start == 0 and self.end == self.source_frame_count

    def to_mapping(self) -> dict[str, object]:
        """Return path-free provenance for the selected source interval."""
        timestamps = np.asarray(self.source_timestamps, dtype=np.float64)
        return {
            "start": self.start,
            "end": self.end,
            "source_frame_count": self.source_frame_count,
            "selected_frame_count": self.end - self.start,
            "source_start_timestamp_s": float(timestamps[0]),
            "source_end_timestamp_s": float(timestamps[-1]),
            "selected_start_timestamp_s": float(timestamps[self.start]),
            "selected_end_timestamp_s": float(timestamps[self.end - 1]),
            "index_semantics": "source_frame_half_open",
        }


def _resolve_input_window(
    window_config: DictConfig, postprocessed: object
) -> _InputWindow | None:
    """Resolve the optional source frame bounds of the ``kinematic`` section."""
    if "start" not in window_config and "end" not in window_config:
        return None
    demo = getattr(postprocessed, "demo")
    timestamps = np.asarray(getattr(demo, "timestamps"), dtype=np.float64)
    if timestamps.ndim != 1 or timestamps.size < 1:
        raise ValueError("postprocessed demo timestamps must be a non-empty vector")
    frame_count = int(timestamps.size)
    start_value = window_config.get("start", 0)
    end_value = window_config.get("end", None)
    start = integer(start_value, "kinematic.start")
    end = frame_count if end_value is None else integer(end_value, "kinematic.end")
    if start < 0 or start >= frame_count:
        raise ValueError(
            f"kinematic.start must satisfy 0 <= start < source frame count ({frame_count})"
        )
    if end <= start or end > frame_count:
        raise ValueError(
            f"kinematic.end must satisfy start < end <= source frame count ({frame_count})"
        )
    return _InputWindow(
        start=start,
        end=end,
        source_frame_count=frame_count,
        source_timestamps=np.ascontiguousarray(timestamps),
    )


def _slice_postprocessed_demo(postprocessed: object, window: _InputWindow) -> object:
    """Build an in-memory postprocessed demo view for one source interval."""
    start, end = window.start, window.end
    demo = getattr(postprocessed, "demo")
    hands = {side: _slice_hand_trajectory(hand, start, end) for side, hand in demo.hands.items()}
    objects = {
        instance_id: _slice_object_trajectory(trajectory, start, end)
        for instance_id, trajectory in demo.objects.items()
    }
    surfaces = {
        side: _slice_hand_surface(surface, start, end)
        for side, surface in demo.hand_surfaces.items()
    }
    sliced_demo = replace(
        demo,
        timestamps=np.ascontiguousarray(np.asarray(demo.timestamps)[start:end]),
        hands=hands,
        objects=objects,
        hand_surfaces=surfaces,
    )
    contacts = postprocessed.contact_reference
    if contacts is not None:
        contacts = replace(
            contacts,
            timestamps=contacts.timestamps[start:end],
            source_frame_indices=contacts.source_frame_indices[start:end],
            objects={
                name: replace(
                    contact,
                    is_contact=contact.is_contact[start:end],
                    point_local=contact.point_local[start:end],
                    valid=contact.valid[start:end],
                )
                for name, contact in contacts.objects.items()
            },
        )
    source_start = (postprocessed.source_frame_window or (0, len(demo.timestamps)))[0]
    return replace(
        postprocessed,
        demo=sliced_demo,
        contact_reference=contacts,
        source_frame_window=(source_start + start, source_start + end),
    )


def _slice_hand_trajectory(hand: object, start: int, end: int) -> object:
    """Slice every frame-aligned hand track while preserving optional fields."""
    changes = {
        name: _slice_frames(getattr(hand, name), start, end)
        for name in ("wrist_pose", "keypoints", "validity", "orientations")
        if getattr(hand, name, None) is not None
    }
    return replace(hand, **changes)


def _slice_object_trajectory(trajectory: object, start: int, end: int) -> object:
    """Slice one canonical object trajectory."""
    changes = {
        name: _slice_frames(getattr(trajectory, name), start, end)
        for name in ("root_pose", "q", "validity")
        if getattr(trajectory, name, None) is not None
    }
    return replace(trajectory, **changes)


def _slice_hand_surface(surface: object, start: int, end: int) -> object:
    """Slice one optional frame-aligned hand surface."""
    changes = {
        name: _slice_frames(getattr(surface, name), start, end)
        for name in ("vertices", "validity")
        if getattr(surface, name, None) is not None
    }
    return replace(surface, **changes)


def _slice_frames(value: object, start: int, end: int) -> np.ndarray:
    """Return a contiguous view of a frame-major array."""
    return np.ascontiguousarray(np.asarray(value)[start:end])


def _decorate_reference_with_input_window(
    reference: object, window: _InputWindow
) -> object:
    """Add window identity to a partial reference without changing source lineage."""
    provenance = reference.provenance
    configuration = {
        **dict(provenance.configuration),
        "input_window": window.to_mapping(),
    }
    digest = hashlib.sha256(
        json.dumps(
            {"reference_id": reference.reference_id, "input_window": window.to_mapping()},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return replace(
        reference,
        reference_id=f"{reference.reference_id}::window-{digest[:16]}",
        provenance=replace(provenance, configuration=configuration),
    )


def _text(value: object, label: str) -> str:
    """Require one non-empty scalar string.

    Args:
        value: Candidate Hydra or manifest value.
        label: Human-readable configuration path.

    Returns:
        Stripped string value.
    """
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{label} must be configured")
    return result


def _validate_postprocessing_compatibility(
    requirements: KinematicRetargeterRequirements,
    postprocessed: PostprocessedHumanDemo,
) -> None:
    """Reject missing postprocessing capabilities before solver execution.

    Args:
        requirements: Selected kinematic method requirement declaration.
        postprocessed: Loaded postprocessed HumanDemo contract.

    Returns:
        None.
    """
    demo = getattr(postprocessed, "demo")
    required_schema = requirements.hand_keypoint_schema
    if getattr(demo, "keypoint_schema") != required_schema:
        raise ValueError(f"kinematic method requires hand keypoint schema {required_schema!r}")
    minimum = requirements.minimum_landmark_count
    for side, trajectory in getattr(demo, "hands").items():
        if trajectory.keypoints.shape[1] < minimum:
            raise ValueError(f"kinematic method requires at least {minimum} landmarks for {side}")
    if requirements.requires_collision_geometry and not postprocessed.object_collision_resources:
        raise ValueError("kinematic method requires postprocessed collision geometry")
