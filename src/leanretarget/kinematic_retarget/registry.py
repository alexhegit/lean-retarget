"""Explicit registries for kinematic methods and independently selected robots."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from leanretarget.contracts import RobotAssetSpec
from leanretarget.kinematic_retarget.base import (
    KinematicRetargeter,
)
from leanretarget.kinematic_retarget.robot_assets import (
    build_configured_robot_asset,
)

KinematicFactory = Callable[[Mapping[str, object]], KinematicRetargeter]
RobotFactory = Callable[[Mapping[str, object]], RobotAssetSpec]


class KinematicRetargeterRegistry:
    """Construct stable kinematic method identities without filesystem scanning."""

    def __init__(self) -> None:
        """Create an empty method registry.

        Args:
            None.

        Returns:
            None.
        """
        self._factories: dict[str, KinematicFactory] = {}

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered method keys in deterministic order.

        Args:
            None.

        Returns:
            Sorted method identities.
        """
        return tuple(sorted(self._factories))

    def register(self, name: str, factory: KinematicFactory) -> None:
        """Register one kinematic constructor.

        Args:
            name: Stable public method key.
            factory: Constructor consuming resolved option values.

        Returns:
            None.
        """
        if not name.strip() or name in self._factories:
            raise ValueError(f"invalid or duplicate kinematic method {name!r}")
        self._factories[name] = factory

    def create(self, name: str, options: Mapping[str, object]) -> KinematicRetargeter:
        """Construct one selected kinematic retargeter.

        Args:
            name: Stable public method key.
            options: Fully resolved method options.

        Returns:
            Constructed retargeter.
        """
        try:
            factory = self._factories[name]
        except KeyError as error:
            raise ValueError(
                f"unknown kinematic method {name!r}; available: {', '.join(self.names)}"
            ) from error
        method = factory(options)
        if method.name != name:
            raise ValueError(f"kinematic factory {name!r} constructed {method.name!r}")
        return method


class RobotAssetRegistry:
    """Construct packaged robot assets independently from method selection."""

    def __init__(self) -> None:
        """Create an empty robot registry.

        Args:
            None.

        Returns:
            None.
        """
        self._factories: dict[str, RobotFactory] = {}

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered robot keys in deterministic order.

        Args:
            None.

        Returns:
            Sorted robot identities.
        """
        return tuple(sorted(self._factories))

    def register(self, name: str, factory: RobotFactory) -> None:
        """Register one packaged robot asset constructor.

        Args:
            name: Stable public robot key.
            factory: Constructor consuming the resolved robot configuration.

        Returns:
            None.
        """
        if not name.strip() or name in self._factories:
            raise ValueError(f"invalid or duplicate robot asset {name!r}")
        self._factories[name] = factory

    def create(
        self, name: str, configuration: Mapping[str, object]
    ) -> RobotAssetSpec:
        """Construct one selected robot asset.

        Args:
            name: Stable public robot key.
            configuration: Fully resolved robot asset and component configuration.

        Returns:
            Constructed robot asset.
        """
        try:
            factory = self._factories[name]
        except KeyError as error:
            raise ValueError(
                f"unknown robot asset {name!r}; available: {', '.join(self.names)}"
            ) from error
        asset = factory(configuration)
        if asset.robot_id != name:
            raise ValueError(f"robot factory {name!r} constructed {asset.robot_id!r}")
        return asset


def bootstrap_kinematic_registry() -> KinematicRetargeterRegistry:
    """Build the explicit built-in kinematic method registry.

    Args:
        None.

    Returns:
        Fresh registry containing every built-in method identity.
    """
    registry = KinematicRetargeterRegistry()
    registry.register("lean_ik", _build_lean_ik)
    return registry


def _build_lean_ik(options: Mapping[str, object]) -> KinematicRetargeter:
    from leanretarget.kinematic_retarget.lean_ik.config import LeanIkConfig
    from leanretarget.kinematic_retarget.lean_ik.retargeter import LeanIkRetargeter

    return LeanIkRetargeter(LeanIkConfig.from_options(options))


def bootstrap_robot_registry() -> RobotAssetRegistry:
    """Build the explicit robot asset registry.

    Args:
        None.

    Returns:
        Fresh registry containing the packaged robot identities.
    """
    registry = RobotAssetRegistry()
    # Robots by their h2r name; the hands present come from the task's robot package.
    for name in ("vw_free_sharpa_wave", "vw_free_wuji_hand2_2"):
        registry.register(name, build_configured_robot_asset)
    return registry
