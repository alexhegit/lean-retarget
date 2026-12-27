"""Request of the physics methods."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from leanretarget.artifacts import LoadedRobotKinematicReferenceArtifact
from leanretarget.artifacts.action_retarget import LoadedActionRetargetArtifact
from leanretarget.contracts import (
    RobotAssetSpec,
)


@dataclass(frozen=True, slots=True)
class ManagedPhysicsRetargetRequest:
    """Inputs of a training."""

    source: LoadedRobotKinematicReferenceArtifact
    source_artifact_fingerprint: str
    robot_asset: RobotAssetSpec
    seed: int
    configuration: Mapping[str, object]
    backend_configuration: Mapping[str, object]
    prerequisite_validation_snapshot: Mapping[str, object]
    action_reference: LoadedActionRetargetArtifact | None = None

    def __post_init__(self) -> None:
        """Validate managed method source identities and mappings.

        Args:
            None.

        Returns:
            None.
        """
        if not self.source_artifact_fingerprint.strip():
            raise ValueError("managed physics source fingerprint must be non-empty")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("managed physics seed must be an integer")
        for label, value in (
            ("configuration", self.configuration),
            ("backend_configuration", self.backend_configuration),
            ("prerequisite_validation_snapshot", self.prerequisite_validation_snapshot),
        ):
            if not isinstance(value, Mapping):
                raise TypeError(f"managed physics {label} must be a mapping")
