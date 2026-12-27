"""The registries know every configured choice, and load an implementation only when it is used."""

import json
import subprocess
import sys
from pathlib import Path

from leanretarget.kinematic_retarget.registry import (
    bootstrap_kinematic_registry,
    bootstrap_robot_registry,
)

CONF = Path(__file__).resolve().parents[2] / "conf"


def _loaded_modules(code: str) -> set[str]:
    """The Lean IK modules that a fresh interpreter has loaded after ``code``."""
    script = (
        "import json, sys\n"
        "from leanretarget.kinematic_retarget import bootstrap_kinematic_registry\n"
        f"registry = bootstrap_kinematic_registry()\n{code}\n"
        "print(json.dumps([m for m in sys.modules if m.startswith("
        "'leanretarget.kinematic_retarget.lean_ik')]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    )
    return set(json.loads(result.stdout))


def test_registry_identities_match_configured_choices() -> None:
    methods = {path.stem for path in (CONF / "stage/kinematic").glob("*.yaml")}
    assert set(bootstrap_kinematic_registry().names) == methods
    robots = {path.stem for path in (CONF / "robot").glob("*.yaml")}
    assert set(bootstrap_robot_registry().names) == robots


def test_implementations_are_loaded_on_use_and_the_gpu_solver_only_to_solve() -> None:
    assert _loaded_modules("") == set()
    loaded = _loaded_modules(
        "from omegaconf import OmegaConf\n"
        f"options = OmegaConf.to_container(OmegaConf.load({str(CONF)!r}\n"
        "    + '/stage/kinematic/lean_ik.yaml'), resolve=True)\n"
        "registry.create(options.pop('name'), options)"
    )
    assert "leanretarget.kinematic_retarget.lean_ik.retargeter" in loaded
    assert not {name for name in loaded if ".gpu" in name}
