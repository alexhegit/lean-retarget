"""Durable records for individual commands."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from leanretarget.artifacts.store import artifact_ref, find_artifact_store
from leanretarget.commands.base import CommandResult

RUN_MANIFEST_SCHEMA_VERSION = "3"


def write_run_manifest(
    run_dir: Path,
    config: DictConfig,
    result: CommandResult | None,
    error: BaseException | None = None,
) -> Path:
    """Write one execution record after success, cancellation, or failure.

    Args:
        run_dir: Hydra runtime output directory.
        config: Fully composed task configuration.
        result: Completed task result, if task dispatch returned.
        error: Raised task exception, if execution failed.

    Returns:
        Written run manifest path.
    """
    resolved_run_dir = run_dir.expanduser().resolve()
    resolved_run_dir.mkdir(parents=True, exist_ok=True)
    plain = OmegaConf.to_container(config, resolve=True)
    if not isinstance(plain, Mapping):
        raise TypeError("composed run config must resolve to a mapping")
    config_fingerprint = _json_sha256(plain)
    outputs = [] if result is None else [_reference(path) for path in result.artifacts]
    inputs = _input_references(config)
    status = "failed" if error is not None else (result.status if result is not None else "failed")
    metadata = {} if result is None else dict(result.metadata)
    manifest: dict[str, object] = {
        "run_manifest_schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "run_id": resolved_run_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": str(config.command),
        "status": status,
        "seed": plain.get("seed"),
        "config_fingerprint": config_fingerprint,
        "config": plain,
        "inputs": inputs,
        "outputs": outputs,
        "metadata": metadata,
        "software": {
            "leanretarget_version": _package_version(),
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "git": _git_provenance(),
    }
    if error is not None:
        manifest["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
    elif result is not None and result.failure is not None:
        manifest["error"] = result.failure.to_mapping()
    path = resolved_run_dir / "run_manifest.json"
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def _reference(path: Path) -> dict[str, str]:
    """Load one verified task artifact into a serialized reference.

    Args:
        path: Task output artifact directory.

    Returns:
        Serialized artifact reference.
    """
    artifact_dir = path.expanduser().resolve()
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = artifact_dir / "asset.json"
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"artifact manifest must be a mapping: {manifest_path}")
    root = find_artifact_store(artifact_dir)
    return artifact_ref(root, artifact_dir, value).to_manifest()


def _input_references(config: DictConfig) -> list[dict[str, str]]:
    """Collect the task's direct artifact input.

    Args:
        config: Fully composed task config.
    Returns:
        Serialized input reference when the artifact is valid and available.
    """
    input_config = config.get("artifact_input")
    if not isinstance(input_config, DictConfig):
        return []
    candidate = Path(str(input_config.get("path", ""))).expanduser()
    if not candidate.exists():
        return []
    if candidate.is_file():
        candidate = candidate.parent
    try:
        return [_reference(candidate)]
    except (FileNotFoundError, ValueError, TypeError, json.JSONDecodeError):
        return []


def _json_sha256(value: object) -> str:
    """Hash one JSON-compatible value deterministically.

    Args:
        value: JSON-compatible value.

    Returns:
        SHA-256 hexadecimal digest.
    """
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _package_version() -> str:
    """Resolve the installed package version without requiring Git metadata.

    Args:
        None.

    Returns:
        Installed version or the development fallback.
    """
    try:
        return importlib.metadata.version("leanretarget")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0+local"


def _git_provenance() -> dict[str, object]:
    """Capture the invoking worktree identity without requiring Git at runtime.

    Returns:
        A compact branch, commit, worktree, and dirty-state record. Values are
        ``None`` and ``available`` is false outside a Git checkout.
    """
    available, worktree = _git_value("rev-parse", "--show-toplevel")
    if not available:
        return {
            "available": False,
            "branch": None,
            "commit": None,
            "worktree": None,
            "dirty": None,
        }
    branch_available, branch = _git_value("symbolic-ref", "--short", "-q", "HEAD")
    commit_available, commit = _git_value("rev-parse", "HEAD")
    status_available, status = _git_value("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "available": True,
        "branch": branch if branch_available and branch else None,
        "commit": commit if commit_available and commit else None,
        "worktree": Path(worktree).name if worktree else None,
        "dirty": bool(status) if status_available else None,
    }


def _git_value(*arguments: str) -> tuple[bool, str]:
    """Run one read-only Git query and return availability plus trimmed output."""
    try:
        completed = subprocess.run(
            ["git", *arguments],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False, ""
    if completed.returncode != 0:
        return False, ""
    return True, completed.stdout.strip()
