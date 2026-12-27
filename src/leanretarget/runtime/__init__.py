"""Benchmark-owned execution records and run lifecycle helpers.

The package surface is deliberately lazy: importing a path helper must not load
artifact/task modules or optional simulator runtimes.
"""

from typing import Any

from leanretarget.runtime.paths import register_hydra_resolvers

register_hydra_resolvers()

__all__ = [
    "default_run_dir",
    "resolve_run_path",
    "resolve_run_root",
    "write_run_manifest",
]


def __getattr__(name: str) -> Any:
    """Load one public helper only when it is requested."""
    if name in {
        "default_run_dir",
        "resolve_run_path",
        "resolve_run_root",
    }:
        from leanretarget.runtime import paths

        return getattr(paths, name)
    if name == "write_run_manifest":
        from leanretarget.runtime.run_record import write_run_manifest

        return write_run_manifest
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
