"""Shared execution-root and run-directory conventions."""

from __future__ import annotations

import math
import os
import re
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from omegaconf import OmegaConf

from leanretarget.fields import as_utc

RUN_ROOT_ENV = "LEANRETARGET_RUN_ROOT"
_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9_.-]+")
_HYDRA_RUN_DIR_RESOLVER = "leanretarget_run_dir"


def resolve_run_root(repository_root: Path | None = None) -> Path:
    """Resolve the one run root shared by all worktrees.

    Args:
        repository_root: Optional current worktree root used for Git discovery.

    Returns:
        Absolute shared run root, preferring ``LEANRETARGET_RUN_ROOT`` and otherwise
        locating the main checkout through Git's common directory.
    """
    configured = os.environ.get(RUN_ROOT_ENV, "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    current = (repository_root or Path.cwd()).expanduser().resolve()
    common_dir = _git_path(current, "rev-parse", "--git-common-dir")
    if common_dir is not None:
        return (common_dir.parent / "runs").resolve()
    return (current / "runs").resolve()


def resolve_run_path(repository_root: Path, path: Path) -> Path:
    """Resolve a run path using the shared root for ``runs/...`` values.

    Args:
        repository_root: Current worktree root for non-run relative paths.
        path: Absolute path or repository-relative path.

    Returns:
        Absolute path. Values beginning with ``runs`` are rooted at the shared
        run root; other relative values retain repository-relative semantics.
    """
    expanded = path.expanduser()
    if expanded.is_absolute():
        return expanded.resolve()
    if expanded.parts and expanded.parts[0] == "runs":
        root = resolve_run_root(repository_root)
        candidate = (root.joinpath(*expanded.parts[1:])).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"run path escapes shared run root: {path}")
        return candidate
    return (repository_root.expanduser().resolve() / expanded).resolve()


def default_run_dir(
    repository_root: Path | None,
    name: str,
    *,
    created_at: datetime | None = None,
    nonce: str | None = None,
) -> Path:
    """Create a unique run path partitioned by US Pacific date and time.

    Args:
        repository_root: Optional current worktree root used for shared-root discovery.
        name: Stable task or driver name shown in the path.
        created_at: Optional UTC timestamp for deterministic tests.
        nonce: Optional twelve-character collision-avoidance token for deterministic tests.

    Returns:
        ``runs/<YYYYMMDD>/<HHMMSS>-<nonce>-<name>`` path.
    """
    timestamp = as_utc(created_at or datetime.now(timezone.utc)).astimezone(
        ZoneInfo("America/Los_Angeles")
    )
    if nonce is not None and not re.fullmatch(r"[0-9a-f]{12}", nonce):
        raise ValueError("run nonce must be twelve lowercase hexadecimal characters")
    safe_name = _safe_name(name)
    root = resolve_run_root(repository_root)
    date_root = root / timestamp.strftime("%Y%m%d")
    for attempt in range(128):
        token = nonce if nonce is not None and attempt == 0 else secrets.token_hex(6)
        candidate = date_root / f"{timestamp.strftime('%H%M%S')}-{token}-{safe_name}"
        if not candidate.exists():
            return candidate
        if nonce is not None:
            raise FileExistsError(f"run directory already exists: {candidate}")
    raise FileExistsError(
        f"unable to allocate a unique run directory under {date_root}"
    )


def _simulation_step(hz: float) -> float:
    if isinstance(hz, bool) or not isinstance(hz, (float, int)) or not math.isfinite(hz) or hz <= 0:
        raise ValueError("robot.sim_hz must be a positive finite frequency")
    return 1.0 / hz


def _control_decimation(sim_dt_s: float, task_fps: float) -> int:
    if sim_dt_s <= 0 or task_fps <= 0:
        raise ValueError("sim_dt_s and task_fps must be positive")
    steps = 1.0 / (sim_dt_s * task_fps)
    if steps < 1 or not math.isclose(steps, round(steps), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Simulation frequency must be an integer multiple of task_fps")
    return round(steps)


def register_hydra_resolvers() -> None:
    """Register run paths and simulation clock conversions for Hydra."""
    if not OmegaConf.has_resolver("leanretarget_sim_dt"):
        OmegaConf.register_new_resolver("leanretarget_sim_dt", _simulation_step)
    if not OmegaConf.has_resolver("leanretarget_decimation"):
        OmegaConf.register_new_resolver("leanretarget_decimation", _control_decimation)
    if not OmegaConf.has_resolver(_HYDRA_RUN_DIR_RESOLVER):
        OmegaConf.register_new_resolver(
            _HYDRA_RUN_DIR_RESOLVER,
            lambda name: str(default_run_dir(Path.cwd(), str(name))),
        )


def _safe_name(value: str) -> str:
    """Normalize a task name without allowing path separators."""
    normalized = _SAFE_COMPONENT.sub("-", value.strip()).strip(".-")
    return normalized or "run"


def _git_text(root: Path, *arguments: str) -> str | None:
    """Read one Git value without making Git availability a runtime prerequisite."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip()
    return value or None


def _git_path(root: Path, *arguments: str) -> Path | None:
    """Resolve a Git path result relative to the queried worktree when needed."""
    value = _git_text(root, *arguments)
    if value is None:
        return None
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.expanduser().resolve()
    return (root / candidate).resolve()


register_hydra_resolvers()
