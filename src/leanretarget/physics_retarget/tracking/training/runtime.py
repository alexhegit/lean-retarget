"""Single dispatch point from a TRACKING training algorithm name to its runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from leanretarget.physics_retarget.tracking.training.results import TrainingLaunch

if TYPE_CHECKING:
    from leanretarget.contracts import PolicyController
    from leanretarget.physics_retarget.base import ManagedPhysicsRetargetRequest
    from leanretarget.physics_retarget.tracking.scene import TrackingSceneJob

ALGORITHMS = ("flashsac",)
_CHECKPOINT_PLAY_ALGORITHMS = frozenset({"flashsac"})


@dataclass(frozen=True, slots=True)
class TrainingOutcome:
    """Normalized training output consumed by the rl_tracking adapter."""

    controller: PolicyController
    diagnostics: Mapping[str, object]
    backend_version: str
    scene_fingerprint: str
    launch: TrainingLaunch | None = None


def supports_checkpoint_play(algorithm: str) -> bool:
    """Return whether one algorithm's checkpoint can replay through playback."""
    return algorithm in _CHECKPOINT_PLAY_ALGORITHMS


def validate_training_options(algorithm: str, training: Mapping[str, object]) -> None:
    """Dispatch option validation to the selected algorithm runtime."""
    if algorithm == "flashsac":
        from leanretarget.physics_retarget.tracking.training.flashsac import (
            validate_training,
        )

        validate_training(training)
    else:
        raise ValueError(f"unsupported TRACKING training algorithm: {algorithm}")


def train_algorithm(
    algorithm: str,
    *,
    job: TrackingSceneJob,
    request: ManagedPhysicsRetargetRequest,
    training: Mapping[str, object],
    collector: Mapping[str, object],
    log_dir: Path,
) -> TrainingOutcome:
    """Run one algorithm's training runtime and normalize its product output."""
    if algorithm == "flashsac":
        from leanretarget.physics_retarget.tracking.training.flashsac import (
            train_flashsac,
        )

        launch = train_flashsac(
            job_path=job.path,
            training=training,
            collector=collector,
            configuration=request.configuration,
            seed=request.seed,
            log_dir=log_dir,
        )
        return _result_outcome(launch=launch, request=request)
    raise ValueError(f"unsupported TRACKING training algorithm: {algorithm}")


def _result_outcome(
    *, launch: TrainingLaunch, request: ManagedPhysicsRetargetRequest
) -> TrainingOutcome:
    """Normalize one private-result training launch for the method adapter."""
    result = launch.result
    provenance = result.provenance
    packages = result.runtime.get("packages")
    packages = packages if isinstance(packages, Mapping) else {}
    diagnostics = {
        "primary_metric": False,
        "physical_rollout": False,
        "training": {"elapsed_s": launch.elapsed_s},
        "trainer_configuration": dict(result.trainer_configuration),
        "configuration_fingerprint": result.configuration_fingerprint,
        "runtime": dict(result.runtime),
        "provenance": dict(provenance),
        "prerequisite_validation": dict(request.prerequisite_validation_snapshot),
    }
    return TrainingOutcome(
        controller=result.controller,
        diagnostics=diagnostics,
        backend_version=str(packages.get("unilab") or "unknown"),
        scene_fingerprint=_sha256(
            provenance.get("scene_closure_fingerprint"), "scene closure fingerprint"
        ),
        launch=launch,
    )


def _sha256(value: object, label: str) -> str:
    """Require one lowercase SHA-256 digest."""
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{label} must be a non-empty string")
    digest = value.strip().lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return digest


__all__ = [
    "ALGORITHMS",
    "TrainingOutcome",
    "supports_checkpoint_play",
    "train_algorithm",
    "validate_training_options",
]
