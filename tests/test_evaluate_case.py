"""scripts/evaluate_case.py finds the controller of a case among several pipeline runs."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/evaluate_case.py"


def _find_controller():
    spec = importlib.util.spec_from_file_location("evaluate_case", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.find_controller


def _run(directory, case, status="completed", stage="rl_train"):
    directory.mkdir(parents=True)
    physics = {"status": status, "run_dir": "case/training",
               "output": {"store_root": str(directory / "artifacts"), "path": "physics/x"}}
    (directory / "pipeline_summary.json").write_text(json.dumps({"sequences": {"case": {
        "h2r_task": f"/suite/tasks/{case}", "stages": {stage: physics}}}}))


@pytest.mark.parametrize("stage", ["rl_train", "physics"])  # the older name of the stage
def test_controller_is_found_by_case_across_runs(tmp_path, stage):
    find = _find_controller()
    _run(tmp_path / "gpu0", "taco/a/robot", stage=stage)
    _run(tmp_path / "gpu1", "taco/b/robot", status="failed", stage=stage)
    context, checkpoint = find(tmp_path, "taco/a/robot")
    run = tmp_path / "gpu0"
    assert context == run / "case/training/training_logs/deployment/deployment.json"
    assert checkpoint == run / "artifacts/physics/x/controller/checkpoint.pth"
    assert find(run, "taco/a/robot") == (context, checkpoint)
    with pytest.raises(SystemExit, match="not completed"):
        find(tmp_path, "taco/b/robot")
    with pytest.raises(SystemExit, match="found 0"):
        find(tmp_path, "taco/c/robot")
