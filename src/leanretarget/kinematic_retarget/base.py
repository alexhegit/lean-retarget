"""Small contracts shared by independently selectable kinematic retargeters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from leanretarget.contracts import (
    ObjectAsset,
    ObjectConvexDecomposition,
    PostprocessedHumanDemo,
    RobotAssetSpec,
    RobotKinematicReference,
    object_asset_fingerprint,
)


@dataclass(frozen=True, slots=True)
class KinematicRetargeterRequirements:
    """Declare the inputs a kinematic method needs."""

    hand_keypoint_schema: str
    minimum_landmark_count: int
    requires_collision_geometry: bool

    def __post_init__(self) -> None:
        """Validate requirements without fixing a robot's finger count.

        Args:
            None.

        Returns:
            None.
        """
        if not self.hand_keypoint_schema.strip():
            raise ValueError("hand_keypoint_schema must be non-empty")
        if self.minimum_landmark_count < 1:
            raise ValueError("minimum_landmark_count must be positive")


@dataclass(frozen=True, slots=True)
class KinematicRetargetingRequest:
    """Bundle immutable input identity, robot choice, and deterministic seed."""

    demo: PostprocessedHumanDemo
    source_artifact_fingerprint: str
    robot_asset: RobotAssetSpec
    object_assets: Mapping[str, ObjectAsset]
    seed: int
    object_collision_resources: Mapping[str, ObjectConvexDecomposition] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate the source identity carried into output provenance.

        Args:
            None.

        Returns:
            None.
        """
        if not self.source_artifact_fingerprint.strip():
            raise ValueError("source_artifact_fingerprint must be non-empty")
        if not isinstance(self.object_assets, Mapping):
            raise TypeError("kinematic retargeting object_assets must be a mapping")
        if not isinstance(self.object_collision_resources, Mapping):
            raise TypeError("kinematic retargeting object_collision_resources must be a mapping")
        for object_instance_id, resource in self.object_collision_resources.items():
            if not isinstance(resource, ObjectConvexDecomposition):
                raise TypeError("kinematic object collision resource has an invalid type")
            try:
                trajectory = self.demo.demo.objects[object_instance_id]
                asset = self.object_assets[trajectory.asset_id]
            except KeyError as error:
                raise ValueError(
                    "kinematic object collision resource references an absent object"
                ) from error
            if (
                resource.object_asset_id != asset.asset_id
                or resource.object_asset_fingerprint != object_asset_fingerprint(asset)
            ):
                raise ValueError("kinematic object collision resource source mismatch")
            piece_parts = {piece.object_part for piece in resource.pieces}
            if not piece_parts.issubset(asset.parts) or (
                asset.joints and piece_parts != set(asset.parts)
            ):
                raise ValueError("kinematic object collision resource part mapping mismatch")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("kinematic retargeting seed must be an integer")


@runtime_checkable
class KinematicRetargeter(Protocol):
    """Convert additive human data into a backend-independent robot reference."""

    name: str
    requirements: KinematicRetargeterRequirements

    def retarget(self, request: KinematicRetargetingRequest) -> RobotKinematicReference:
        """Retarget one postprocessed demonstration to one selected robot asset.

        Args:
            request: Source demo, artifact identity, robot model, and seed.

        Returns:
            Canonical robot kinematic reference.
        """
        ...
