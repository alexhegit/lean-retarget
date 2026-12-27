"""Tests for the run root and the names of run directories."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from leanretarget.runtime.paths import default_run_dir, resolve_run_path, resolve_run_root

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def run_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "shared-runs"
    monkeypatch.setenv("LEANRETARGET_RUN_ROOT", str(root))
    return root.resolve()


def test_runs_paths_are_below_the_configured_root(run_root: Path) -> None:
    assert resolve_run_root(REPOSITORY_ROOT) == run_root
    assert resolve_run_path(REPOSITORY_ROOT, Path("runs/demo")) == run_root / "demo"
    with pytest.raises(ValueError, match="escapes shared run root"):
        resolve_run_path(REPOSITORY_ROOT, Path("runs/../outside"))


def test_default_run_dir_has_the_pacific_time_and_is_never_reused(run_root: Path) -> None:
    arguments = {
        "created_at": datetime(2026, 9, 2, 1, 2, 3, tzinfo=timezone.utc), "nonce": "beef01234567",
    }
    path = default_run_dir(REPOSITORY_ROOT, "pipeline/s01 box", **arguments)
    assert path == run_root / "20260901/180203-beef01234567-pipeline-s01-box"
    path.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="already exists"):
        default_run_dir(REPOSITORY_ROOT, "pipeline/s01 box", **arguments)
