"""Bench-native TRACKING FlashSAC method backed by UniLab."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from leanretarget.contracts import (
    PHYSICS_RETARGET_SCHEMA_VERSION,
    PhysicsRetargetProduct,
    PhysicsRetargetProvenance,
)
from leanretarget.fields import boolean, json_fingerprint, positive_int, string_mapping, text
from leanretarget.physics_retarget.base import (
    ManagedPhysicsRetargetRequest,
)
from leanretarget.physics_retarget.tracking.method_options import tracking_options_from_mapping
from leanretarget.physics_retarget.tracking.scene import (
    ActionScaleOptions,
    ReferenceOptions,
    SourceWindow,
    TableSceneOptions,
    materialize_scene_job,
)
from leanretarget.physics_retarget.tracking.scene_options import (
    EnvironmentOptions,
    action_scale_options_from_mapping,
    scene_options_from_mapping,
    scene_visuals_from_mapping,
)
from leanretarget.physics_retarget.tracking.scene_smoke import run_scene_smoke_in_process
from leanretarget.physics_retarget.tracking.terms.observation import (
    observation_contract_from_profile,
)
from leanretarget.physics_retarget.tracking.terms.reset import resolve_reset_recipe
from leanretarget.physics_retarget.tracking.training.playback import (
    CheckpointPlayOptions,
)
from leanretarget.physics_retarget.tracking.training.reference_video import ReferenceOverlayOptions
from leanretarget.physics_retarget.tracking.training.runtime import (
    TrainingOutcome,
    supports_checkpoint_play,
    train_algorithm,
    validate_training_options,
)
from leanretarget.visualization.camera import camera_options_from_mapping

SUPPORTED_ROBOTS = ("vw_free_sharpa_wave", "vw_free_wuji_hand2_2")


@dataclass(slots=True)
class RLTracking:
    """Own the shared task recipe and algorithm-specific training lifecycle."""

    options: Mapping[str, object]
    robot_profile: Mapping[str, object]
    training: Mapping[str, object]
    lifecycle: Mapping[str, object]
    collector: Mapping[str, object]
    video: Mapping[str, object]
    scene_visuals: Mapping[str, object]
    observation_contract: Mapping[str, object]
    source_window: SourceWindow
    reference_options: ReferenceOptions
    table_options: TableSceneOptions
    environment_options: EnvironmentOptions
    action_scale_options: ActionScaleOptions
    contact_sensor_extra_forward: bool = False
    _training_outcome: TrainingOutcome | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> RLTracking:
        """Build one strict adapter from resolved method-owned Hydra options."""
        parts = tracking_options_from_mapping(value)
        lifecycle, collector = resolve_reset_recipe(
            parts.profile, parts.training, parts.voc_curriculum,
        )
        robot_profile = parts.profile
        training = parts.training
        source_window, reference_options, table_options, environment_options = (
            scene_options_from_mapping(robot_profile)
        )
        action_scale_options = action_scale_options_from_mapping(robot_profile)
        observation_contract = (
            observation_contract_from_profile(robot_profile, lifecycle=lifecycle)
            if "robot_contract" in robot_profile else {}
        )
        algorithm = training.get("algorithm")
        validate_training_options(algorithm, training)
        video = parts.video
        camera = camera_options_from_mapping(
            string_mapping(video["camera"], "visuals.camera"), allow_auto_distance=True,
        )
        ReferenceOverlayOptions.from_mapping(
            string_mapping(video["reference_overlay"], "visuals.reference_overlay")
        )
        scene_visuals = scene_visuals_from_mapping(parts.scene_visuals)
        _strict_json(value, "rl_tracking options")
        return cls(
            options=dict(value),
            robot_profile=dict(robot_profile),
            training=dict(training),
            lifecycle=dict(lifecycle),
            collector=dict(collector),
            video={**video, "camera": camera},
            scene_visuals=scene_visuals,
            observation_contract=observation_contract,
            source_window=source_window,
            reference_options=reference_options,
            table_options=table_options,
            environment_options=environment_options,
            action_scale_options=action_scale_options,
            contact_sensor_extra_forward=parts.contact_sensor_extra_forward,
        )

    @property
    def name(self) -> str:
        return "rl_tracking"

    @property
    def family(self) -> str:
        return "rl"

    @property
    def version(self) -> str:
        return "1"

    @property
    def upstream_commit(self) -> str:
        return "bench-native"

    @property
    def execution_model(self) -> str:
        """Launch through the Python API; FlashSAC owns a spawned collector."""
        return "in_process"

    def retarget_managed(self, request: ManagedPhysicsRetargetRequest) -> PhysicsRetargetProduct:
        """Materialize the task and train in-process without fabricating a trajectory."""
        if self._training_outcome is not None:
            raise RuntimeError("rl_tracking adapter already owns an unreleased result")
        if request.source.reference.robot_id != self.robot_profile["robot_id"]:
            raise ValueError(
                "rl_tracking robot profile does not match the input reference robot_id"
            )
        # The reference supplies the robot; Hydra only selects method settings.
        self.robot_profile = {
            **self.robot_profile, "robot_contract": request.robot_asset.configuration
        }
        self.options = {**self.options, "robot": {
            **self.options["robot"], "robot_contract": request.robot_asset.configuration,
        }}
        self.observation_contract = self._contract_of_task_hands(request.source)
        _validate_backend_snapshot(request)
        backend = request.backend_configuration
        run_dir = _run_output_dir(request.configuration)
        log_dir_value = self.training["log_dir"]
        log_dir = _resolve_path(log_dir_value, run_dir, "training.log_dir")
        if log_dir is None:
            log_dir = run_dir / "training_logs"
        device = text(backend.get("device"), "rl_train.simulator.device")
        algorithm = self.training.get("algorithm")
        job = materialize_scene_job(
            reference_path=request.source.path,
            contact_robot_configuration=request.configuration.get("robot"),
            scene_physics=request.configuration["scene_physics"],
            simulator=backend["sim_backend"],
            action_reference=request.action_reference,
            source_window=self.source_window,
            reference_options=self.reference_options,
            table_options=self.table_options,
            environment_options=self.environment_options,
            contact_sensor_extra_forward=self.contact_sensor_extra_forward,
            action_scale_options=self.action_scale_options,
            observation_contract=self.observation_contract,
            scene_visuals=self.scene_visuals,
            fingertip_contact_bodies=self.robot_profile["robot_contract"]["representations"][
                "mjcf"
            ]["semantics"].get("fingertip_contact_bodies"),
        )
        try:
            scene_smoke = run_scene_smoke_in_process(
                job=job,
                num_envs=1,
                sim_dt=self.environment_options.sim_dt_s,
                num_steps=1,
                sim_backend=str(backend["sim_backend"]),
                device=device,
                mjwarp_njmax=backend.get("mjwarp_njmax"),
            )
            if scene_smoke.get("status") != "passed":
                details = (
                    text(scene_smoke.get("error"), "scene smoke error")
                    if scene_smoke.get("error")
                    else "no scene smoke output"
                )
                raise RuntimeError("rl_tracking UniLab scene smoke failed: " + details)
            outcome = train_algorithm(
                algorithm,
                job=job,
                request=request,
                training=self.training,
                collector=self.collector,
                log_dir=log_dir,
            )
        except BaseException:
            job.cleanup()
            raise
        job.cleanup()
        self._training_outcome = outcome
        reference = request.source.reference
        controller = outcome.controller
        compatibility_fingerprint = controller.compatibility.fingerprint
        configuration = {
            "composed": dict(request.configuration),
            "physics_retarget": dict(self.options),
            "retarget_backend": _public_backend_options(backend),
        }
        return PhysicsRetargetProduct(
            schema_version=PHYSICS_RETARGET_SCHEMA_VERSION,
            product_id=f"tracking-rl-native--{reference.reference_id}--seed-{request.seed}",
            source_reference_id=reference.reference_id,
            source_artifact_fingerprint=request.source_artifact_fingerprint,
            trajectory=None,
            provenance=PhysicsRetargetProvenance(
                method=self.name,
                method_family=self.family,
                method_version=self.version,
                upstream_commit=self.upstream_commit,
                backend="unilab",
                backend_version=outcome.backend_version,
                device=device,
                scene_fingerprint=outcome.scene_fingerprint,
                seed=request.seed,
                configuration=configuration,
                compatibility={
                    "controller_compatibility_fingerprint": compatibility_fingerprint,
                    "binding": {
                        "method": self.name,
                        "training_backend": "unilab",
                    },
                    "evidence": "Configured",
                },
            ),
            diagnostics=dict(outcome.diagnostics),
            controller=controller,
        )

    def release_execution_result(self) -> None:
        """Release the transient training result after artifact publication."""
        if self._training_outcome is not None:
            if self._training_outcome.launch is not None:
                self._training_outcome.launch.cleanup()
            self._training_outcome = None

    def _contract_of_task_hands(self, reference) -> dict[str, object]:
        """Actions, observations and rewards cover the hands the task uses; a robot hand the
        task does not use stays parked in the scene."""
        return observation_contract_from_profile(
            self.robot_profile, lifecycle=self.lifecycle,
            hand_sides=tuple(reference.source.postprocessed.demo.hands),
        )

    def play_checkpoint(
        self,
        *,
        product_path: Path,
        run_dir: Path,
        device: str,
    ) -> dict[str, object]:
        """Replay one published policy checkpoint under the nominal-final profile.

        The physics-retarget artifact supplies the verified full checkpoint
        (``controller/checkpoint.pth``) unless ``recording.checkpoint_play.checkpoint``
        selects another one of the same run; the scene is re-materialized from the
        artifact's own source reference so the play setup matches training.
        """
        if not supports_checkpoint_play(self.training.get("algorithm")):
            raise ValueError("checkpoint play does not support this training algorithm")
        from leanretarget.artifacts import load_physics_retarget_artifact
        from leanretarget.contracts import PolicyController
        from leanretarget.physics_retarget.tracking.training.playback import (
            play_checkpoint as _play_checkpoint,
        )

        options = _checkpoint_play_options(self.video["checkpoint_play"], run_dir)
        loaded = load_physics_retarget_artifact(product_path)
        controller = loaded.product.controller
        if not isinstance(controller, PolicyController):
            raise ValueError("checkpoint play requires a physics-retarget policy controller")
        # Rebuild the physical task from training; this invocation owns video/device options.
        saved = loaded.product.provenance.configuration
        training_method = RLTracking.from_mapping(
            string_mapping(saved["physics_retarget"], "saved physics_retarget options")
        )
        backend = string_mapping(saved["retarget_backend"], "saved retarget_backend options")
        if (
            controller.compatibility.robot_id
            != training_method.observation_contract["robot_profile"]
        ):
            raise ValueError("checkpoint controller robot does not match this method profile")
        trainer_configuration = dict(controller.trainer_configuration)
        if json_fingerprint(trainer_configuration) != controller.trainer_fingerprint:
            raise ValueError("checkpoint trainer configuration fingerprint mismatch")
        checkpoint = _selected_checkpoint(
            self.video["checkpoint_play"].get("checkpoint"), controller
        )
        from leanretarget.physics_retarget.tracking.action_reference import (
            saved_action_reference,
        )

        scene_physics = saved["composed"]["scene_physics"]

        job = materialize_scene_job(
            reference_path=loaded.source_path,
            contact_robot_configuration=saved["composed"].get("robot"),
            scene_physics=scene_physics,
            simulator=backend["sim_backend"],
            action_reference=saved_action_reference(loaded),
            source_window=training_method.source_window,
            reference_options=training_method.reference_options,
            table_options=training_method.table_options,
            environment_options=training_method.environment_options,
            contact_sensor_extra_forward=training_method.contact_sensor_extra_forward,
            action_scale_options=training_method.action_scale_options,
            observation_contract=training_method._contract_of_task_hands(loaded.source),
            scene_visuals=training_method.scene_visuals,
        )
        try:
            return _play_checkpoint(
                task_spec_path=job.task_spec_path,
                checkpoint_path=checkpoint,
                policy=controller.policy,
                trainer_configuration=trainer_configuration,
                options=options,
                device=device,
                sim_backend=str(controller.execution_metadata["sim_backend"]),
                mjwarp_nconmax=backend.get("mjwarp_nconmax"),
                mjwarp_njmax=backend.get("mjwarp_njmax"),
                camera=self.video["camera"],
                reference_overlay=ReferenceOverlayOptions.from_mapping(
                    self.video.get("reference_overlay", {})
                ),
            )
        finally:
            job.cleanup()


def _validate_backend_snapshot(request: ManagedPhysicsRetargetRequest) -> None:
    backend = string_mapping(request.backend_configuration, "backend configuration")
    if backend.get("sim_backend") not in {
        "mujoco",
        "mjwarp",
    }:
        raise ValueError(
            "rl_tracking requires rl_train.simulator.sim_backend=mujoco or mjwarp"
        )
    forbidden = {"checkout", "runtime_python", "worker_command", "environment"}
    configured = forbidden.intersection(backend)
    if configured:
        raise ValueError(
            "UniLab uses the benchmark environment; remove legacy options: "
            + ", ".join(sorted(configured))
        )


def _public_backend_options(value: Mapping[str, object]) -> dict[str, object]:
    return {
        key: item
        for key, item in value.items()
        if key not in {"checkout", "runtime_python", "worker_command", "environment"}
    }


def _run_output_dir(configuration: Mapping[str, object]) -> Path:
    """Resolve the Hydra run directory from the benchmark artifact root."""
    try:
        from hydra.core.hydra_config import HydraConfig

        if HydraConfig.initialized():
            return Path(HydraConfig.get().runtime.output_dir).expanduser().resolve()
    except (ImportError, ValueError):
        pass
    artifact = configuration.get("artifact")
    if isinstance(artifact, Mapping) and isinstance(artifact.get("root"), str):
        return Path(artifact["root"]).expanduser().resolve().parent
    return Path.cwd().resolve()


def _resolve_path(value: object, run_dir: Path, label: str) -> Path | None:
    if value is None:
        return None
    path = Path(text(value, label)).expanduser()
    return path if path.is_absolute() else (run_dir / path).resolve()


def _checkpoint_play_options(value: object, run_dir: Path) -> CheckpointPlayOptions:
    mapping = string_mapping(value, "recording.checkpoint_play")
    viser = string_mapping(mapping.get("viser", {}), "recording.checkpoint_play.viser")
    video_path = _resolve_path(
        mapping.get("video_path"), run_dir, "recording.checkpoint_play.video_path"
    )
    if video_path is None:
        video_path = run_dir / "tracking_checkpoint_play.mp4"
    return CheckpointPlayOptions(
        steps=None
        if mapping.get("steps") is None
        else positive_int(mapping["steps"], "recording.checkpoint_play.steps"),
        num_envs=positive_int(mapping.get("num_envs"), "recording.checkpoint_play.num_envs"),
        profile=text(mapping.get("profile"), "recording.checkpoint_play.profile"),
        video_path=str(video_path),
        observation_noise=boolean(
            mapping.get("observation_noise"), "recording.checkpoint_play.observation_noise"
        ),
        observation_lag=boolean(
            mapping.get("observation_lag"), "recording.checkpoint_play.observation_lag"
        ),
        video=boolean(mapping.get("video", True), "recording.checkpoint_play.video"),
        viser=boolean(viser.get("enabled", False), "recording.checkpoint_play.viser.enabled"),
        viser_host=text(viser.get("host", "127.0.0.1"), "recording.checkpoint_play.viser.host"),
        viser_port=positive_int(
            viser.get("port", 17831), "recording.checkpoint_play.viser.port"
        ),
    )


def _selected_checkpoint(value: object, controller: object) -> Path:
    """Resolve ``recording.checkpoint_play.checkpoint``.

    None plays the artifact's controller checkpoint; an integer N plays ``model_N.pt``
    in the training run's log directory; a string is a checkpoint file path.
    """
    if value is None:
        return Path(controller.checkpoint_path)
    if isinstance(value, bool):
        raise TypeError("recording.checkpoint_play.checkpoint must be null, an int or a path")
    if isinstance(value, int):
        log_dir = controller.trainer_configuration.get("log_dir")
        if not isinstance(log_dir, str) or not log_dir:
            raise ValueError("the artifact records no training log_dir to select a checkpoint")
        path = Path(log_dir) / f"model_{positive_int(value, 'checkpoint iteration')}.pt"
    else:
        path = Path(text(value, "recording.checkpoint_play.checkpoint")).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    return path.resolve()


def _strict_json(value: object, label: str) -> None:
    try:
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} must be strictly JSON-compatible") from error


__all__ = ["RLTracking"]
