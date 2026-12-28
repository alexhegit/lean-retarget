"""Tests for the pipeline: routing of settings, resuming and failures."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from leanretarget.artifacts import StageFailureArtifactWriter, load_stage_failure_artifact
from leanretarget.artifacts.store import ensure_artifact_store
from leanretarget.commands.base import CommandFailure
from leanretarget.runtime import pipeline
from leanretarget.runtime.pipeline import (
    PipelineError,
    PipelineRequest,
    PipelineStageError,
    _normalize_request,
    run_pipeline,
)
from leanretarget.runtime.run_record import RUN_MANIFEST_SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[2]
TYPES = {stage.name: stage.artifact_type for stage in pipeline._STAGES}


@pytest.fixture(autouse=True)
def _read_no_real_tasks(monkeypatch):
    from leanretarget.h2r import input as h2r_input

    monkeypatch.setattr(h2r_input, "load_task", lambda path: SimpleNamespace(
        dataset="arctic", profile=Path(path).name,
        task_id=hashlib.sha256(Path(path).name.encode()).hexdigest()))


@cache
def _expected(overrides: tuple[str, ...]):
    return compose(config_name="base", overrides=list(overrides), return_hydra_config=True)


@pytest.fixture(autouse=True)
def _compose_once(monkeypatch):
    """Compose what the pipeline compares with only once per setting, as this is slow."""

    def composed(*, config_name, overrides, return_hydra_config):
        # The comparison never reads the artifact root, which differs between tests.
        return _expected(tuple(o for o in overrides if not o.startswith("artifact.root=")))

    monkeypatch.setattr(pipeline, "compose", composed)


def _request(tmp_path, *overrides, sequences=("box",), **changes) -> PipelineRequest:
    tasks = tuple(tmp_path / "tasks" / name for name in sequences)
    for task in tasks:
        task.mkdir(parents=True, exist_ok=True)
    return PipelineRequest(
        run_dir=tmp_path / "run", tasks=tasks, overrides=overrides, repository_root=ROOT, **changes
    )


@cache
def _composed(settings: tuple[str, ...]) -> str:
    """The real configuration of a stage, as JSON because every test may change its copy."""
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base="1.3"):
        config = compose(config_name="base", overrides=[*settings, "artifact.root=unused"])
    return json.dumps(OmegaConf.to_container(config, resolve=True))


def _values(command) -> dict[str, str]:
    return {k.lstrip("+"): v for k, _, v in (t.partition("=") for t in command) if v}


def _load(path):
    if not (path / "manifest.json").is_file():
        raise FileNotFoundError(path)


class _FakeStages:
    """Write the run record and the artifact of a stage without computing anything."""

    def __init__(self, *, exit_at=None, fail_at=None, wrong_type_at=None):
        self.exit_at, self.fail_at, self.wrong_type_at = exit_at, fail_at, wrong_type_at
        self.commands: list[list[str]] = []

    @property
    def names(self) -> list[str]:
        return [_values(command)["stage"] for command in self.commands]

    def __call__(self, command, *, cwd, env, check):
        assert cwd == ROOT and check is False
        self.commands.append(list(command))
        values, call = _values(command), len(self.commands)
        if call == self.exit_at:
            return subprocess.CompletedProcess(command, 9)
        name, store = values["stage"], ensure_artifact_store(Path(values["artifact.root"]))
        settings = command[command.index(pipeline.STAGE_ENTRY[-1]) + 1:]
        paths = ("artifact.root=", "artifact_input.path=", "import.task=", "hydra.run.dir=")
        config = json.loads(_composed(tuple(s for s in settings if not s.startswith(paths))))
        config["artifact"]["root"] = values["artifact.root"]
        if name == "import":
            config["import"]["task"] = values["import.task"]
        inputs = []
        if name != "import":
            source = json.loads(Path(values["artifact_input.path"], "manifest.json").read_text())
            inputs = [{"fingerprint": source["artifact_fingerprint"]}]
        fingerprint = hashlib.sha256(repr((name, values.get("import.task"), inputs)).encode())
        artifact = {
            "artifact_type": "wrong" if call == self.wrong_type_at else TYPES[name],
            "artifact_schema_version": "1", "artifact_fingerprint": fingerprint.hexdigest(),
        }
        path = store / name / fingerprint.hexdigest()[:8]
        path.mkdir(parents=True, exist_ok=True)
        (path / "manifest.json").write_text(json.dumps(artifact))
        failed = call == self.fail_at
        if failed:
            path = StageFailureArtifactWriter(store).write(
                name, "f" * 64, CommandFailure("SyntheticFailure", "synthetic failed stage"),
                candidates=(), input_path=Path(values["artifact_input.path"]),
            )
            artifact = json.loads((path / "manifest.json").read_text())
        directory = Path(values["hydra.run.dir"])
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "run_manifest.json").write_text(json.dumps({
            "run_manifest_schema_version": RUN_MANIFEST_SCHEMA_VERSION,
            "command": name, "status": "failed" if failed else "completed",
            "config": config, "inputs": inputs, "outputs": [{
                "artifact_type": artifact["artifact_type"],
                "schema_version": artifact["artifact_schema_version"],
                "fingerprint": artifact["artifact_fingerprint"],
                "path": path.relative_to(store).as_posix(),
            }],
            **({"error": {"type": "SyntheticFailure", "message": "synthetic failed stage"}}
               if failed else {}),
        }))
        return subprocess.CompletedProcess(command, int(failed))


def _run(request, stages, messages=None):
    loaders = {
        **dict.fromkeys(TYPES.values(), _load), pipeline.FAILURE_TYPE: load_stage_failure_artifact
    }
    return run_pipeline(
        request, stage_runner=stages, artifact_loaders=loaders,
        reporter=(messages if messages is not None else []).append,
    )


def _summary(request):
    return json.loads((request.run_dir / "pipeline_summary.json").read_text())


def _edit_manifest(tmp_path, stage, edit):
    path = tmp_path / f"run/arctic-box/{stage}/run_manifest.json"
    manifest = json.loads(path.read_text())
    edit(manifest)
    path.write_text(json.dumps(manifest))


def test_every_task_runs_through_all_stages(tmp_path):
    request = _request(tmp_path, sequences=("ketchup", "laptop"))
    stages, messages = _FakeStages(), []
    result = _run(request, stages, messages)

    assert stages.names == list(TYPES) * 2
    first = [_values(command) for command in stages.commands[:5]]
    assert first[0]["import.task"] == str(request.tasks[0])
    assert all(command["artifact.root"] == str(tmp_path / "run/artifacts") for command in first)
    assert [Path(command["hydra.run.dir"]).name for command in first] == [
        "01-import", "02-postprocess", "03-kinematic", "04-action", "05-rl_train",
    ]
    for stage, following in zip(first, first[1:], strict=False):
        assert f"/{stage['stage']}/" in following["artifact_input.path"]
    assert sum("completed" in message for message in messages) == 10
    summary = _summary(request)
    assert summary["status"] == "completed" and len(result.final_artifacts) == 2
    assert list(summary["sequences"]) == ["arctic-ketchup", "arctic-laptop"]
    for record in summary["sequences"].values():
        assert record["status"] == "completed" and list(record["stages"]) == list(TYPES)


def test_skipped_action_stage_keeps_the_numbering(tmp_path):
    stages = _FakeStages()
    _run(_request(tmp_path, skip_action=True), stages)
    assert stages.names == ["import", "postprocess", "kinematic", "rl_train"]
    assert _values(stages.commands[-1])["hydra.run.dir"].endswith("/04-rl_train")
    with pytest.raises(PipelineError, match="skipped stage"):
        _normalize_request(_request(tmp_path, "action.max_control_ticks=3", skip_action=True))


@pytest.mark.parametrize(("override", "readers"), [
    ("import.fingertip_keypoints=native", {"import"}),
    ("kinematic.method.target_fps=90", {"kinematic"}),
    ("stage/action=ilqr", {"action"}),
    ("+scene_physics.robot.actuator_ctrl_limited=true", {"action", "rl_train"}),
    ("robot=vw_free_wuji_hand2_2", {"kinematic", "action", "rl_train"}),
    ("stage/rl_train/simulator=mujoco", {"rl_train"}),
    ("~rl_train.task.observation.phase", {"rl_train"}),
    ("seed=7", set(TYPES)),
    ("hydra.job.name=box", set(TYPES)),
])
def test_a_setting_reaches_the_stages_that_read_it(tmp_path, override, readers):
    request = _normalize_request(_request(tmp_path, override))
    stages = [s for s in pipeline._STAGES if pipeline._stage_overrides(request, s) == [override]]
    assert {stage.name for stage in stages} == readers
    for stage in stages:
        # Hydra accepts it there.
        _composed((f"+stage={stage.name}", override))


def test_every_configuration_key_has_an_owner():
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base="1.3"):
        for name in TYPES:
            keys = compose(config_name="base", overrides=[f"+stage={name}"]).keys()
            for key in set(keys) - {"command", "artifact"}:
                # These are part of every configuration but only two stages read them.
                shared = key in {"scene_physics", "initial_velocity"}
                assert name in pipeline._OWNERS[key] or shared, (name, key)


@pytest.mark.parametrize(("override", "message"), [
    ("import.task=/elsewhere", "--task"),
    ("++artifact.root=/elsewhere", "--artifact-root"),
    ("hydra.run.dir=/elsewhere", "--run-dir"),
    ("unknown.key=1", "no stage reads"),
    ("rl_train.training.seed=1,2", "sweeps"),
    ("not an override", "invalid override"),
])
def test_settings_the_pipeline_owns_or_no_stage_reads_are_rejected(tmp_path, override, message):
    with pytest.raises(PipelineError, match=message):
        _normalize_request(_request(tmp_path, override))


def test_finished_stages_are_reused_for_the_same_request_only(tmp_path):
    request = _request(tmp_path, "action.method.backward_blocks=finger")
    _run(request, _FakeStages())
    again = _FakeStages()
    _run(request, again)
    assert again.commands == []
    stages = _summary(request)["sequences"]["arctic-box"]["stages"]
    assert all(record["resumed"] is True for record in stages.values())
    for other in (
        _request(tmp_path, *request.overrides, sequences=("laptop",)),
        _request(tmp_path),
        replace(request, overrides=(), skip_action=True),
    ):
        with pytest.raises(PipelineError, match="does not match existing"):
            _run(other, again)
    assert again.commands == []


@pytest.mark.parametrize(("overrides", "key"), [
    (("~rl_train.task.observation.phase",), "rl_train.task.observation.phase"),
    (("+rl_train.audit_label=cleanup",), "rl_train.audit_label"),
    (("rl_train.training.max_iterations=10", "rl_train.training.max_iterations=20"),
     "rl_train.training.max_iterations"),
    (("stage/rl_train/simulator=mujoco",), "rl_train.simulator.sim_backend"),
])
def test_a_saved_run_must_have_used_the_requested_values(tmp_path, overrides, key):
    request = _request(tmp_path, *overrides)
    _run(request, _FakeStages())

    def change(manifest):
        config = OmegaConf.create(manifest["config"])
        OmegaConf.update(config, key, "changed", force_add=True)
        manifest["config"] = OmegaConf.to_container(config)

    _edit_manifest(tmp_path, "05-rl_train", change)
    with pytest.raises(PipelineError, match="does not match pipeline request"):
        _run(request, _FakeStages())


def test_hydra_settings_are_compared_with_the_saved_hydra_configuration(tmp_path):
    request = _request(tmp_path, "hydra.job.name=box")
    with pytest.raises(FileNotFoundError):
        _run(request, _FakeStages())

    class WithHydra(_FakeStages):
        def __call__(self, command, **options):
            directory = Path(_values(command)["hydra.run.dir"], ".hydra")
            directory.mkdir(parents=True, exist_ok=True)
            OmegaConf.save({"hydra": {"job": {"name": "box"}}}, directory / "hydra.yaml")
            return super().__call__(command, **options)

    request = replace(request, run_dir=tmp_path / "second")
    _run(request, WithHydra())
    saved = tmp_path / "second/arctic-box/05-rl_train/.hydra/hydra.yaml"
    OmegaConf.save({"hydra": {"job": {"name": "other"}}}, saved)
    with pytest.raises(PipelineError, match="hydra.job.name"):
        _run(request, WithHydra())


def test_action_result_depends_on_its_settings_but_not_on_training_only_robot_settings(tmp_path):
    """The settings of the action stage are compared without an override that names them."""
    request = _request(tmp_path)
    _run(request, _FakeStages())

    def change(*keys, value):
        def edit(manifest):
            config = manifest["config"]
            for key in keys[:-1]:
                config = config[key]
            config[keys[-1]] = value
        _edit_manifest(tmp_path, "04-action", edit)

    change("robot", "joint_scales", "rl_target_acceleration", "fingers", value=0.4)
    _run(request, _FakeStages())
    change("robot", "joint_scales", "action_retarget_acceleration", "fingers", value=0.4)
    with pytest.raises(PipelineError, match="action_retarget_acceleration"):
        _run(request, _FakeStages())
    change("action", "method", "iterations", value=99)
    with pytest.raises(PipelineError, match="'action' does not match"):
        _run(request, _FakeStages())


def test_a_failed_stage_stops_the_run(tmp_path):
    request = _request(tmp_path, sequences=("box", "laptop"))
    stages = _FakeStages(exit_at=4)
    with pytest.raises(PipelineStageError) as error:
        _run(request, stages)
    assert error.value.returncode == 9
    assert stages.names == ["import", "postprocess", "kinematic", "action"]
    summary = _summary(request)
    assert summary["status"] == "failed"
    first, second = summary["sequences"].values()
    assert first["status"] == first["stages"]["action"]["status"] == "failed"
    assert first["stages"]["action"]["error"]["returncode"] == 9
    assert second["status"] == "pending"
    # The next attempt continues after the finished stages.
    stages = _FakeStages()
    _run(request, stages)
    assert stages.names == ["action", "rl_train", *TYPES]
    assert "error" not in _summary(request)


def test_an_interrupted_run_is_marked_and_can_continue(tmp_path):
    class Interrupted(_FakeStages):
        def __call__(self, command, **options):
            if len(self.commands) == 2:
                raise KeyboardInterrupt
            return super().__call__(command, **options)

    request = _request(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        _run(request, Interrupted())
    summary = _summary(request)
    assert summary["status"] == "cancelled"
    assert summary["sequences"]["arctic-box"]["stages"]["kinematic"]["status"] == "cancelled"
    stages = _FakeStages()
    _run(request, stages)
    assert stages.names == ["kinematic", "action", "rl_train"]


def test_the_error_of_a_failed_stage_is_kept(tmp_path):
    request = _request(tmp_path)
    with pytest.raises(PipelineStageError, match="synthetic failed stage") as error:
        _run(request, _FakeStages(fail_at=2))
    assert error.value.cause == "SyntheticFailure: synthetic failed stage"
    assert error.value.failure_artifact is not None
    record = _summary(request)["sequences"]["arctic-box"]["stages"]["postprocess"]
    assert record["status"] == "failed"
    assert record["failure_artifact"]["artifact_type"] == pipeline.FAILURE_TYPE


def test_an_invalid_failure_record_does_not_hide_the_error(tmp_path, monkeypatch):
    check = pipeline._check_configuration

    def reject(request, sequence, stage, manifest):
        if manifest["status"] == "failed":
            raise PipelineError("run manifest does not match pipeline request")
        check(request, sequence, stage, manifest)

    monkeypatch.setattr(pipeline, "_check_configuration", reject)
    request = _request(tmp_path)
    with pytest.raises(PipelineStageError, match="synthetic failed stage") as error:
        _run(request, _FakeStages(fail_at=2))
    assert error.value.failure_artifact is None
    record = _summary(request)["sequences"]["arctic-box"]["stages"]["postprocess"]
    assert "does not match" in record["error"]["manifest_validation"]


def test_a_wrong_or_changed_artifact_is_rejected(tmp_path):
    with pytest.raises(PipelineError, match="unexpected artifact type 'wrong'"):
        _run(_request(tmp_path), _FakeStages(wrong_type_at=2))
    request = replace(_request(tmp_path), run_dir=tmp_path / "second")
    result = _run(request, _FakeStages())
    manifest = result.final_artifacts[0] / "manifest.json"
    manifest.write_text(manifest.read_text().replace('"1"', '"2"'))
    with pytest.raises(PipelineError, match="differs from its run record"):
        _run(request, _FakeStages())


def test_foreign_run_directories_are_left_alone(tmp_path):
    request = _request(tmp_path)
    request.run_dir.mkdir()
    (request.run_dir / "notes.txt").write_text("mine")
    with pytest.raises(PipelineError, match="lacks pipeline_summary.json"):
        _run(request, _FakeStages())
    (request.run_dir / "pipeline_summary.json").write_text(
        json.dumps({"pipeline_summary_schema_version": "1"})
    )
    with pytest.raises(PipelineError, match="another version"):
        _run(request, _FakeStages())


def test_the_short_stages_share_an_interpreter_that_ends_before_the_training(
    tmp_path, monkeypatch
):
    (tmp_path / "entry.py").write_text(
        "import json, os, sys\n"
        "def run(arguments):\n"
        "    name = arguments[0].split('=')[1]\n"
        "    if name == 'crash':\n"
        "        os._exit(7)\n"
        "    open(name + '.pid', 'w').write(str(os.getpid()))\n"
        "    return int(arguments[1])\n"
        "if sys.argv[1] == '--serve-stages':\n"
        "    for line in sys.stdin:\n"
        "        os.write(int(sys.argv[2]), f'{run(json.loads(line))}\\n'.encode())\n"
        "    open('worker.end', 'w').close()\n"
        "else:\n"
        "    assert os.path.exists('worker.end')\n"
        "    sys.exit(run(sys.argv[1:]))\n"
    )
    monkeypatch.setattr(pipeline, "STAGE_ENTRY", ("-m", "entry"))
    processes = pipeline._StageProcesses((sys.executable,))

    def run(name, code):
        return processes(
            [sys.executable, "-m", "entry", f"+stage={name}", str(code)],
            cwd=tmp_path, env=dict(os.environ), check=False,
        ).returncode

    assert [run("first", 0), run("second", 3), run("rl_train", 4)] == [0, 3, 4]
    pids = [(tmp_path / f"{name}.pid").read_text() for name in ("first", "second", "rl_train")]
    assert pids[0] == pids[1] != pids[2]
    assert run("crash", 0) == 7
    processes.close()


@pytest.mark.parametrize(("interrupts", "finished"), [(1, True), (2, False)])
def test_ctrl_c_waits_for_the_training_unless_it_is_repeated(tmp_path, interrupts, finished):
    """The training gets the same Ctrl-C; the second one also ends the processes it started."""
    (tmp_path / "training.py").write_text(
        "import pathlib, signal, subprocess, sys, time\n"
        "child = subprocess.Popen(['sleep', '60'], start_new_session=True)\n"
        "def stop(*_):\n"
        "    time.sleep(2)\n"
        "    child.kill(); child.wait()\n"
        "    pathlib.Path('cleaned').touch()\n"
        "    sys.exit(130)\n"
        "signal.signal(signal.SIGINT, stop)\n"
        "pathlib.Path('child').write_text(str(child.pid))\n"
        "pathlib.Path('ready').touch()\n"
        "time.sleep(60)\n"
    )
    (tmp_path / "driver.py").write_text(
        "import os, pathlib, sys\n"
        "from leanretarget.runtime.pipeline import _run_until_done\n"
        "_run_until_done([sys.executable, 'training.py'], pathlib.Path.cwd(), os.environ)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "driver.py"], cwd=tmp_path, start_new_session=True,
        stderr=subprocess.PIPE, text=True,
    )
    for _ in range(600):
        if (tmp_path / "ready").exists():
            break
        time.sleep(0.05)
    os.killpg(process.pid, signal.SIGINT)
    if interrupts == 2:
        time.sleep(0.8)
        os.kill(process.pid, signal.SIGINT)
    _, errors = process.communicate(timeout=20)
    assert process.returncode != 0 and "press Ctrl-C again" in errors
    assert (tmp_path / "cleaned").exists() is finished
    child = Path("/proc", (tmp_path / "child").read_text(), "status")
    assert not child.exists() or "State:\tZ" in child.read_text()
