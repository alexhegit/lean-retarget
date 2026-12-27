"""Tests for the ``leanretarget`` package command and its CUDA MPS binding."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from unilab.training.cuda_mps_cli import DaemonRecord

from leanretarget import cli
from leanretarget.commands import COMMANDS
from leanretarget.runtime import cuda_mps

GPU0 = "GPU-aaaa1111-0000-0000-0000-000000000000"
GPU1 = "GPU-bbbb2222-0000-0000-0000-000000000000"


def _daemon(name: str, gpu: str) -> DaemonRecord:
    """Build one recorded single-GPU daemon."""

    return DaemonRecord(
        name=name,
        uid=os.getuid(),
        host="host",
        topology_mode="single_gpu",
        gpu_uuids=(gpu,),
        pipe_directory=f"/tmp/uni-cumps/{name}/pipe",
        log_directory=f"/tmp/uni-cumps/{name}/log",
        pid=1,
        process_start_ticks=1,
        created_at=0.0,
    )


@pytest.fixture
def daemons(monkeypatch):
    """Replace daemon discovery with the records a test installs."""

    state = {"records": [], "live": lambda daemon: True}
    uuids = {"0": GPU0, "1": GPU1}
    monkeypatch.setattr(cuda_mps, "list_daemon_records", lambda: tuple(state["records"]))
    monkeypatch.setattr(cuda_mps, "daemon_process_is_live", lambda daemon: state["live"](daemon))
    monkeypatch.setattr(
        cuda_mps,
        "resolve_mps_visibility_entries",
        lambda entries: tuple(uuids.get(entry, entry) for entry in entries),
    )
    return state


@pytest.fixture
def stages(monkeypatch):
    """Record the Hydra overrides of stages and viewers instead of running them."""

    calls = []
    monkeypatch.setattr(cli, "_run_command", lambda name, overrides: calls.append(
        (name, list(overrides))) or 0)
    return calls


@pytest.fixture
def children(monkeypatch):
    """Record the training process instead of starting it."""

    calls = []
    monkeypatch.setattr(
        "unilab.interruption.run_process_with_graceful_interrupt",
        lambda command: calls.append(command) or 7,
    )
    return calls


def test_python_dash_m_shows_every_command() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "leanretarget"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    for name, _ in cli.COMMANDS:
        assert f"  {name} " in result.stdout


def test_every_command_has_help(capsys) -> None:
    for name, _ in cli.COMMANDS:
        with pytest.raises(SystemExit) as stop:
            cli.main([name, "--help"])
        assert stop.value.code == 0
        assert capsys.readouterr().out.startswith(f"usage: leanretarget {name}")


def test_unknown_and_renamed_commands_say_what_to_use() -> None:
    with pytest.raises(SystemExit, match="unknown command 'fly'"):
        cli.main(["fly"])
    with pytest.raises(SystemExit, match="now `leanretarget rl_train`"):
        cli.main(["train", "--input", "action"])


def test_stage_options_become_overrides(stages, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    cli.main(["import", "--task", "pour"])
    cli.main(["import"])
    cli.main(["kinematic", "--input", "demo", "kinematic.start=3", "--cfg", "job"])
    assert stages == [
        ("import", [f"import.task={tmp_path / 'pour'}"]),
        ("import", []),
        ("kinematic", [
            f"artifact_input.path={tmp_path / 'demo'}", "kinematic.start=3", "--cfg", "job",
        ]),
    ]


def test_training_runs_in_its_own_process(children, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    status = cli.main(["rl_train", "--input", "action", "--no-mps",
                       "rl_train.training.num_envs=8"])
    assert status == 7
    assert children == [[
        sys.executable, "-m", "leanretarget.runtime.hydra_entry", "+stage=rl_train",
        f"artifact_input.path={tmp_path / 'action'}",
        "rl_train.training.num_envs=8",
    ]]


@pytest.mark.parametrize("arguments", [
    ["rl_train", "--input", "a", "+view=policy"],
    ["kinematic", "--input", "a", "artifact_input.path=x"],
    ["import", "import.task=x"],
    ["view", "--robot", "a", "robot=b"],
])
def test_settings_with_an_option_are_rejected_as_overrides(arguments) -> None:
    with pytest.raises(SystemExit, match="instead of"):
        cli.main(arguments)


@pytest.mark.parametrize(("old", "new"), [
    ("physics_retarget.options.training.early_stopping.window=2",
     "rl_train.early_stopping.window=2"),
    ("+retarget_backend.options.mjwarp_nconmax=9", "+rl_train.simulator.mjwarp_nconmax=9"),
    ("retarget_backend=mujoco", "stage/rl_train/simulator=mujoco"),
    ("physics_retarget/rl_tracking/domain_randomization"
     "@physics_retarget.options.domain_randomization=wide",
     "stage/rl_train/domain_randomization=wide"),
    ("~physics_retarget.options.task.observation.phase", "~rl_train.task.observation.phase"),
])
def test_renamed_settings_say_their_new_name(old, new) -> None:
    for command in (["rl_train", "--input", "a"], ["run", "--task", "a", "--no-mps"]):
        with pytest.raises(SystemExit) as error:
            cli.main([*command, old])
        assert str(error.value) == f"leanretarget: {old!r} is now {new!r}"


def test_view_chooses_the_viewer_by_artifact_type(stages, tmp_path) -> None:
    """The artifact may stand anywhere, and its path may look like an override."""
    assert set(cli.VIEWS.values()) <= set(COMMANDS)
    artifact = tmp_path / "a=b"
    artifact.mkdir()
    artifact_type, viewer = "leanretarget.action_retarget", "view_action"
    (artifact / "manifest.json").write_text(json.dumps({"artifact_type": artifact_type}))
    cli.main(["view", str(artifact), "visualization.port=9000"])
    cli.main(["view", "visualization.port=9000", str(artifact)])
    assert stages == [
        (viewer, [f"artifact_input.path={artifact}", "visualization.port=9000"])
    ] * 2


def test_view_shows_a_robot_or_says_what_it_needs(stages, tmp_path) -> None:
    cli.main(["view", "--robot", "sharpa_d01w", "--task", str(tmp_path), "visualization.mode=x"])
    assert stages == [("view_robot", [
        "robot=sharpa_d01w", f"robot.source.task={tmp_path}", "visualization.mode=x",
    ])]
    with pytest.raises(SystemExit, match="is not an artifact"):
        cli.main(["view", str(tmp_path)])
    (tmp_path / "manifest.json").write_text(json.dumps({"artifact_type": "other"}))
    with pytest.raises(SystemExit, match="nothing shows artifacts of type 'other'"):
        cli.main(["view", str(tmp_path)])


@pytest.fixture
def requests(monkeypatch, tmp_path):
    """Record the pipeline request instead of running it."""

    from leanretarget.runtime import pipeline

    calls = []

    def run(request):
        calls.append(request)
        return pipeline.PipelineResult(tmp_path, tmp_path / "summary.json", (tmp_path / "p",))

    monkeypatch.setattr(pipeline, "run_pipeline", run)
    return calls


def test_run_passes_tasks_and_settings_to_the_pipeline(requests, tmp_path, capsys) -> None:
    status = cli.main([
        "run", "--task", str(tmp_path / "a"), "robot=x", "--task", str(tmp_path / "b"),
        "--run-dir", "out", "--no-mps", "--skip-action", "seed=7",
    ])
    assert status == 0
    (request,) = requests
    assert request.tasks == (tmp_path / "a", tmp_path / "b")
    assert request.overrides == ("robot=x", "seed=7")
    assert request.run_dir == Path("out") and request.skip_action
    output = capsys.readouterr().out
    assert "physics retarget product:" in output and "pipeline summary:" in output
    with pytest.raises(SystemExit):
        cli.main(["run", "--task", "a", "--kinematic-override", "x=1"])


@pytest.mark.parametrize(("option", "manifest", "message"), [
    ("--task", "task.json", "invalid h2r task"),
    ("--suite", "suite.json", "cannot read h2r suite"),
])
@pytest.mark.parametrize("contents", [None, "[]"])
def test_run_reports_bad_input(tmp_path, capsys, option, manifest, message, contents) -> None:
    source = tmp_path / "input"
    source.mkdir()
    if contents is not None:
        (source / manifest).write_text(contents)
    status = cli.main(
        ["run", option, str(source), "--no-mps", "--run-dir", str(tmp_path / "run")]
    )
    assert status == 1
    assert capsys.readouterr().err.startswith(f"error: {message}")


def test_mps_binding_takes_the_sole_live_daemon(daemons, capsys) -> None:
    """An unset device mask binds the only live daemon of this user."""

    daemons["records"] = [_daemon("gpu0", GPU0)]
    assert cuda_mps.mps_binding({}) == {
        "CUDA_VISIBLE_DEVICES": GPU0,
        "CUDA_MPS_PIPE_DIRECTORY": "/tmp/uni-cumps/gpu0/pipe",
        "CUDA_MPS_LOG_DIRECTORY": "/tmp/uni-cumps/gpu0/log",
    }
    assert "daemon 'gpu0'" in capsys.readouterr().err


def test_mps_binding_follows_the_first_visible_device(daemons) -> None:
    """A numeric mask selects the daemon of that GPU and is rewritten to its UUID."""

    daemons["records"] = [_daemon("gpu0", GPU0), _daemon("gpu1", GPU1)]
    assert cuda_mps.mps_binding({"CUDA_VISIBLE_DEVICES": "1"})["CUDA_VISIBLE_DEVICES"] == GPU1
    assert cuda_mps.mps_binding({"CUDA_VISIBLE_DEVICES": "1,0"})["CUDA_VISIBLE_DEVICES"] == GPU1
    with pytest.raises(SystemExit, match="CUDA_VISIBLE_DEVICES"):
        cuda_mps.mps_binding({})


def test_mps_binding_without_a_matching_daemon(daemons, capsys) -> None:
    """An explicit pipe wins, and dead or foreign records leave the environment alone."""

    daemons["records"] = [_daemon("gpu0", GPU0)]
    assert cuda_mps.mps_binding({"CUDA_MPS_PIPE_DIRECTORY": "/tmp/mps_pipe"}) == {}
    assert cuda_mps.mps_binding({"CUDA_VISIBLE_DEVICES": "1"}) == {}
    assert "running without CUDA MPS" in capsys.readouterr().err
    daemons["live"] = lambda daemon: False
    assert cuda_mps.mps_binding({}) == {}


@pytest.mark.parametrize("command", [["rl_train", "--input", "a"], ["run", "--task", "a"]])
def test_training_and_pipeline_bind_the_daemon(
    command, monkeypatch, daemons, children, requests
) -> None:
    """Both ways to train use the running daemon, unless --no-mps is given."""

    daemons["records"] = [_daemon("gpu0", GPU0)]
    monkeypatch.setattr(os, "environ", {"CUDA_VISIBLE_DEVICES": "0"})
    cli.main([*command, "--no-mps"])
    assert dict(os.environ) == {"CUDA_VISIBLE_DEVICES": "0"}
    cli.main(command)
    assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == "/tmp/uni-cumps/gpu0/pipe"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == GPU0
