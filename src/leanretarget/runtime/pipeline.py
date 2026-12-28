"""Run the five stages from an h2r task to a trained controller, resuming finished ones."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import OmegaConf

from leanretarget.artifacts import (
    load_action_retarget_artifact,
    load_human_demo_artifact,
    load_physics_retarget_artifact,
    load_postprocessed_human_demo_artifact,
    load_robot_kinematic_reference_artifact,
    load_stage_failure_artifact,
)
from leanretarget.runtime.paths import resolve_run_path
from leanretarget.runtime.run_record import RUN_MANIFEST_SCHEMA_VERSION

PIPELINE_SUMMARY_SCHEMA_VERSION = "2"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
STAGE_ENTRY = ("-m", "leanretarget.runtime.hydra_entry")
FAILURE_TYPE = "leanretarget.stage_failure"
_UNSAFE_CHARACTER = re.compile(r"[^A-Za-z0-9_.-]")
_MISSING = object()

ArtifactLoader = Callable[[Path], object]
StageRunner = Callable[..., "subprocess.CompletedProcess[Any]"]
Reporter = Callable[[str], None]


class PipelineError(RuntimeError):
    """The request, a saved run or an artifact is invalid."""


class PipelineStageError(PipelineError):
    """A stage ended with a non-zero status."""

    def __init__(
        self,
        sequence: str,
        stage: str,
        returncode: int,
        failure_artifact: Path | None = None,
        cause: str | None = None,
    ) -> None:
        self.sequence = sequence
        self.stage = stage
        self.returncode = returncode
        self.failure_artifact = failure_artifact
        self.cause = cause
        message = (
            f"pipeline stage {stage!r} failed for sequence {sequence!r} "
            f"with exit code {returncode}"
        )
        super().__init__(message if cause is None else f"{message}: {cause}")


@dataclass(frozen=True, slots=True)
class PipelineRequest:
    """One pipeline run over one or more h2r tasks."""

    run_dir: Path
    # h2r task directories, processed in order; each is one sequence.
    tasks: tuple[Path, ...]
    # Hydra overrides; each goes to the stages that own its key, see _OWNERS.
    overrides: tuple[str, ...] = ()
    artifact_root: Path | None = None
    skip_action: bool = False
    repository_root: Path = REPOSITORY_ROOT
    # Derived: a path-safe "<dataset>-<profile>" key and the task_id of each task.
    sequences: tuple[str, ...] = ()
    task_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """The index of a completed run and the artifact of each training."""

    run_dir: Path
    summary_path: Path
    final_artifacts: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class _Stage:
    """One command of the pipeline and its directory below the sequence."""

    name: str
    artifact_type: str
    directory: str = ""


@dataclass(frozen=True, slots=True)
class _Output:
    """A loaded and verified artifact with its serialized reference."""

    path: Path
    store_root: Path
    reference: Mapping[str, str]

    def to_mapping(self) -> dict[str, str]:
        return {"store_root": str(self.store_root), **self.reference}


_STAGES = (
    _Stage("import", "leanretarget.human_demo"),
    _Stage("postprocess", "leanretarget.postprocessed_human_demo"),
    _Stage("kinematic", "leanretarget.robot_kinematic_reference"),
    _Stage("action", "leanretarget.action_retarget"),
    _Stage("rl_train", "leanretarget.physics_retarget"),
)
_LOADERS: Mapping[str, ArtifactLoader] = {
    "leanretarget.human_demo": load_human_demo_artifact,
    "leanretarget.postprocessed_human_demo": load_postprocessed_human_demo_artifact,
    "leanretarget.robot_kinematic_reference": load_robot_kinematic_reference_artifact,
    "leanretarget.action_retarget": load_action_retarget_artifact,
    "leanretarget.physics_retarget": load_physics_retarget_artifact,
    FAILURE_TYPE: load_stage_failure_artifact,
}
_EVERY_STAGE = tuple(stage.name for stage in _STAGES)
# The stages that read each top-level configuration key; the settings of one stage have its name.
_OWNERS: Mapping[str, tuple[str, ...]] = {
    **{name: (name,) for name in _EVERY_STAGE},
    "scene_physics": ("action", "rl_train"),
    "robot": ("kinematic", "action", "rl_train"),
    "artifact_input": _EVERY_STAGE[1:],
    "seed": _EVERY_STAGE,
    "initial_velocity": ("action", "rl_train"),
    "hydra": _EVERY_STAGE,
}
# Set by the pipeline itself.
_RESERVED = {
    "command": "the pipeline runs every stage",
    "stage": "the pipeline runs every stage", "view": "the pipeline runs every stage",
    "import": "use --task", "import.task": "use --task",
    "artifact": "use --artifact-root", "artifact.root": "use --artifact-root",
    "artifact_input": "the pipeline connects the stages",
    "artifact_input.path": "the pipeline connects the stages",
    "hydra.run.dir": "use --run-dir",
}


class _StageWorker:
    """One interpreter that runs the stages before training one after another.

    They are short, so interpreter start and imports would be a notable part of them. It is a
    process of its own because its GPU memory must be free again when the training starts.
    """

    def __init__(self, command_prefix: Sequence[str], cwd: Path, env: Mapping[str, str]) -> None:
        read_fd, write_fd = os.pipe()
        try:
            self._process = subprocess.Popen(
                [*command_prefix, *STAGE_ENTRY, "--serve-stages", str(write_fd)],
                stdin=subprocess.PIPE, pass_fds=(write_fd,), cwd=cwd, env=env, text=True,
            )
        finally:
            os.close(write_fd)
        self._status = os.fdopen(read_fd)

    def run(self, command: Sequence[str]) -> subprocess.CompletedProcess[Any]:
        """Run one stage command in this interpreter and return its exit status."""
        arguments = list(command[command.index(STAGE_ENTRY[-1]) + 1:])
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(json.dumps(arguments) + "\n")
            self._process.stdin.flush()
            status = self._status.readline().strip()
        except BrokenPipeError:
            status = ""
        # No status line: the interpreter died inside the stage.
        returncode = int(status) if status else (self._process.wait() or 1)
        return subprocess.CompletedProcess(command, returncode)

    def close(self) -> None:
        if self._process.stdin is not None and not self._process.stdin.closed:
            try:
                self._process.stdin.close()
            except BrokenPipeError:
                pass
        self._process.wait()
        self._status.close()


class _StageProcesses:
    """Run the short stages in one shared worker and each training in its own process."""

    def __init__(self, command_prefix: Sequence[str]) -> None:
        self._prefix = command_prefix
        self._worker: _StageWorker | None = None

    def __call__(
        self, command: Sequence[str], *, cwd: Path, env: Mapping[str, str], check: bool
    ) -> subprocess.CompletedProcess[Any]:
        if "+stage=rl_train" in command:
            self.close()
            return subprocess.CompletedProcess(command, _run_until_done(command, cwd, env))
        if self._worker is None:
            self._worker = _StageWorker(self._prefix, cwd, env)
        return self._worker.run(command)

    def close(self) -> None:
        if self._worker is not None:
            self._worker.close()
            self._worker = None


def _run_until_done(command: Sequence[str], cwd: Path, env: Mapping[str, str]) -> int:
    """Run a training and give it time to stop by itself.

    Ctrl-C reaches the training as well, which then ends its simulation process. While it
    starts, it can miss the signal and go on; a second Ctrl-C ends all of its processes.
    """
    process = subprocess.Popen(command, cwd=cwd, env=env)
    try:
        return process.wait()
    except KeyboardInterrupt:
        print("stopping the training; press Ctrl-C again to end it at once", file=sys.stderr)
        try:
            process.wait()
        except KeyboardInterrupt:
            for pid in [*_descendants(process.pid), process.pid]:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
        raise


def _descendants(pid: int) -> list[int]:
    """The processes that a process started, directly or indirectly."""
    children = []
    for path in Path(f"/proc/{pid}/task").glob("*/children"):
        for child in map(int, path.read_text().split()):
            children += [child, *_descendants(child)]
    return children


def _stages(request: PipelineRequest) -> tuple[_Stage, ...]:
    selected = [stage for stage in _STAGES if stage.name != "action" or not request.skip_action]
    return tuple(
        replace(stage, directory=f"{number:02d}-{stage.name}")
        for number, stage in enumerate(selected, start=1)
    )


def run_pipeline(
    request: PipelineRequest,
    *,
    command_prefix: Sequence[str] = (sys.executable,),
    stage_runner: StageRunner | None = None,
    artifact_loaders: Mapping[str, ArtifactLoader] | None = None,
    reporter: Reporter = print,
) -> PipelineResult:
    """Run every stage for every task, reusing the finished stages of an earlier attempt.

    Args:
        request: Tasks, run directory and overrides.
        command_prefix: Interpreter that runs the stages.
        stage_runner: Replacement for the child processes in tests; called like subprocess.run.
        artifact_loaders: Loader by artifact type; replaced in tests.
        reporter: Receives progress messages.

    Raises:
        PipelineError: The request, a saved run or an artifact is invalid.
        PipelineStageError: A stage failed.
    """
    request = _normalize_request(request)
    reporter(f"pipeline run: {request.run_dir}")
    loaders = _LOADERS if artifact_loaders is None else artifact_loaders
    summary_path, summary = _open_summary(request)
    processes = _StageProcesses(command_prefix)
    runner = processes if stage_runner is None else stage_runner
    final: list[Path] = []
    # The records that a failure marks.
    active: list[dict[str, Any]] = []
    try:
        for sequence in request.sequences:
            sequence_record = summary["sequences"][sequence]
            sequence_record["status"] = "running"
            previous: _Output | None = None
            for stage in _stages(request):
                record = sequence_record["stages"].setdefault(stage.name, {"status": "pending"})
                active = [sequence_record, record]
                _write_summary(summary_path, summary)
                directory = request.run_dir / sequence / stage.directory
                manifest_path = directory / "run_manifest.json"
                resumed = _status(manifest_path) == "completed"
                if not resumed:
                    record.clear()
                    record.update(
                        status="running", resumed=False,
                        run_dir=directory.relative_to(request.run_dir).as_posix(),
                    )
                    _write_summary(summary_path, summary)
                    reporter(f"[{sequence}] running {stage.name}")
                    command = _stage_command(
                        request, sequence, stage, directory, previous, command_prefix
                    )
                    try:
                        completed = runner(
                            command, cwd=request.repository_root, env=os.environ.copy(),
                            check=False,
                        )
                    except OSError as error:
                        raise PipelineError(f"cannot start {stage.name!r}: {error}") from error
                    if completed.returncode != 0:
                        raise _stage_failure(
                            request, sequence, stage, manifest_path, previous, loaders,
                            completed.returncode, record,
                        )
                previous = _stage_output(
                    request, sequence, stage, manifest_path, previous, loaders
                )
                record.clear()
                record.update(
                    status="completed", resumed=resumed,
                    run_dir=directory.relative_to(request.run_dir).as_posix(),
                    run_manifest=manifest_path.relative_to(request.run_dir).as_posix(),
                    output=previous.to_mapping(),
                )
                _write_summary(summary_path, summary)
                done = "resumed" if resumed else "completed"
                reporter(f"[{sequence}] {done} {stage.name}: {previous.path}")
            assert previous is not None
            sequence_record["status"] = "completed"
            final.append(previous.path)
    except (Exception, KeyboardInterrupt) as error:
        status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
        cause = {"type": type(error).__name__, "message": str(error) or "pipeline interrupted"}
        for record in active:
            if record["status"] == "running":
                record["status"] = status
                record["error"] = cause
        summary.update(status=status, error=cause)
        _write_summary(summary_path, summary)
        raise
    finally:
        processes.close()
    summary["status"] = "completed"
    _write_summary(summary_path, summary)
    return PipelineResult(request.run_dir, summary_path, tuple(final))


def _normalize_request(request: PipelineRequest) -> PipelineRequest:
    """Resolve the paths, read the tasks and check every override."""
    root = request.repository_root.expanduser().resolve()
    if not (root / "conf/base.yaml").is_file():
        raise PipelineError(f"the pipeline needs a source checkout; {root} has no conf/base.yaml")
    if not request.tasks:
        raise PipelineError("at least one h2r task is required")
    from leanretarget.h2r.input import load_task

    tasks = tuple(_resolve_from(root, path) for path in request.tasks)
    try:
        loaded = [load_task(path) for path in tasks]
    except (OSError, ValueError) as error:
        raise PipelineError(f"invalid h2r task: {error}") from error
    sequences = tuple(
        _UNSAFE_CHARACTER.sub("_", f"{task.dataset}-{task.profile}") for task in loaded
    )
    if len(set(sequences)) != len(sequences):
        raise PipelineError("pipeline tasks must name distinct sequences")
    names = {stage.name for stage in _stages(request)}
    for override in request.overrides:
        key = _override_key(override)
        if key in _RESERVED:
            raise PipelineError(f"{override!r} cannot be set here: {_RESERVED[key]}")
        owners = _owners(key)
        if owners is None:
            raise PipelineError(
                f"no stage reads {override!r}; settings start with one of {', '.join(_OWNERS)}"
            )
        if not names.intersection(owners):
            raise PipelineError(f"{override!r} belongs to a skipped stage")
    run_dir = resolve_run_path(root, request.run_dir)
    return replace(
        request,
        repository_root=root,
        run_dir=run_dir,
        tasks=tasks,
        sequences=sequences,
        task_ids=tuple(task.task_id for task in loaded),
        artifact_root=(
            run_dir / "artifacts" if request.artifact_root is None
            else _resolve_from(root, request.artifact_root)
        ),
    )


def _override_key(override: str) -> str:
    """Return the configuration key that a Hydra override writes to."""
    try:
        parsed = OverridesParser.create().parse_override(override)
    except Exception as error:
        raise PipelineError(f"invalid override {override!r}: {error}") from error
    if parsed.is_sweep_override():
        raise PipelineError(f"the pipeline does not support Hydra sweeps: {override!r}")
    # A file of stage/<name>/ fills the settings of that stage: stage/rl_train/simulator=mujoco
    # writes rl_train.simulator, stage/kinematic=lean_ik writes kinematic.method.
    group = parsed.key_or_group.removeprefix("stage/")
    if group in ("kinematic", "action") and group != parsed.key_or_group:
        group = f"{group}.method"
    key = parsed.package or group.replace("/", ".")
    if not key:
        raise PipelineError(f"override must target a configuration key: {override!r}")
    return key


def _owners(key: str) -> tuple[str, ...] | None:
    return _OWNERS.get(key.split(".")[0])


def _stage_overrides(request: PipelineRequest, stage: _Stage) -> list[str]:
    return [
        override for override in request.overrides
        if stage.name in (_owners(_override_key(override)) or ())
    ]


def _stage_command(
    request: PipelineRequest,
    sequence: str,
    stage: _Stage,
    directory: Path,
    previous: _Output | None,
    command_prefix: Sequence[str] = (sys.executable,),
) -> list[str]:
    """Build the argument vector of one stage."""
    source = (
        f"import.task={request.tasks[request.sequences.index(sequence)]}"
        if previous is None else f"artifact_input.path={previous.path}"
    )
    return [
        *command_prefix, *STAGE_ENTRY, f"+stage={stage.name}", source,
        f"artifact.root={request.artifact_root}", *_stage_overrides(request, stage),
        f"hydra.run.dir={directory}",
    ]


def _stage_output(
    request: PipelineRequest,
    sequence: str,
    stage: _Stage,
    manifest_path: Path,
    previous: _Output | None,
    loaders: Mapping[str, ArtifactLoader],
    status: str = "completed",
) -> _Output:
    """Check a run record against the request and load the single artifact it names."""
    manifest = _read_mapping(manifest_path)
    if manifest.get("run_manifest_schema_version") != RUN_MANIFEST_SCHEMA_VERSION:
        raise PipelineError(f"unsupported run manifest schema: {manifest_path}")
    if manifest.get("command") != stage.name or manifest.get("status") != status:
        raise PipelineError(f"not a {status} run of {stage.name!r}: {manifest_path}")
    _check_configuration(request, sequence, stage, manifest)
    if previous is not None:
        inputs = manifest.get("inputs") or []
        if [entry.get("fingerprint") for entry in inputs] != [previous.reference["fingerprint"]]:
            raise PipelineError(f"run manifest input lineage mismatch: {manifest_path}")
    outputs = manifest.get("outputs") or []
    if len(outputs) != 1:
        raise PipelineError(f"stage must record exactly one output: {manifest_path}")
    fields = ("artifact_type", "schema_version", "fingerprint", "path")
    reference = {name: str(outputs[0].get(name, "")) for name in fields}
    expected_type = stage.artifact_type if status == "completed" else FAILURE_TYPE
    if reference["artifact_type"] != expected_type:
        raise PipelineError(
            f"stage {stage.name!r} produced unexpected artifact type "
            f"{reference['artifact_type']!r}"
        )
    store = request.artifact_root
    assert store is not None
    path = (store / reference["path"]).resolve()
    if not reference["path"] or not path.is_relative_to(store):
        raise PipelineError(f"artifact output escapes its store: {manifest_path}")
    try:
        loaders[expected_type](path)
    except Exception as error:
        raise PipelineError(f"artifact loader rejected {path}: {error}") from error
    artifact = _read_mapping(path / "manifest.json")
    actual = (
        artifact.get("artifact_type"), artifact.get("artifact_schema_version"),
        artifact.get("artifact_fingerprint"),
    )
    if actual != tuple(reference[name] for name in fields[:3]):
        raise PipelineError(f"artifact differs from its run record: {path}")
    return _Output(path, store, reference)


def _check_configuration(
    request: PipelineRequest, sequence: str, stage: _Stage, manifest: Mapping[str, Any]
) -> None:
    """Confirm that a saved run used what this request asks for.

    Only the requested values are compared, so that an unrelated change of a default keeps
    finished stages. The action stage is compared in full: training depends on its settings.
    """
    config = manifest["config"]
    if _resolve_from(request.repository_root, Path(config["artifact"]["root"])) != (
        request.artifact_root
    ):
        raise PipelineError("run manifest artifact root does not match pipeline request")
    if stage.name == "import":
        task = request.tasks[request.sequences.index(sequence)]
        if Path(str(config["import"]["task"])).resolve() != task:
            raise PipelineError("run manifest h2r task does not match pipeline request")
    overrides = _stage_overrides(request, stage)
    # A chosen robot is identified by its name; its settings are compared where they matter.
    keys = [
        "robot.name" if key == "robot" else key for key in map(_override_key, overrides)
    ]
    if stage.name == "action":
        # Of the robot, only what this stage reads: changes for the training keep its result.
        keys += [
            "action", "robot.name",
            "robot.joint_scales.action_retarget_acceleration",
            "robot.joint_scales.action_retarget_position",
            "robot.joint_scales.action_retarget_velocity",
        ]
    if not keys:
        return
    # Hydra itself resolves groups, additions, deletions and interpolations.
    with initialize_config_dir(
        config_dir=str(request.repository_root / "conf"), version_base="1.3"
    ):
        expected = compose(
            config_name="base",
            overrides=[
                f"+stage={stage.name}", f"artifact.root={request.artifact_root}", *overrides,
            ],
            return_hydra_config=True,
        )
    for key in keys:
        saved: object = config
        if key.startswith("hydra."):
            directory = request.run_dir / sequence / stage.directory
            saved = OmegaConf.to_container(
                OmegaConf.load(directory / ".hydra/hydra.yaml"), resolve=False
            )
        for part in key.split("."):
            saved = saved.get(part, _MISSING) if isinstance(saved, Mapping) else _MISSING
        value = OmegaConf.select(expected, key, default=_MISSING)
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
        if saved != value:
            raise PipelineError(f"run manifest {key!r} does not match pipeline request")


def _stage_failure(
    request: PipelineRequest,
    sequence: str,
    stage: _Stage,
    manifest_path: Path,
    previous: _Output | None,
    loaders: Mapping[str, ArtifactLoader],
    returncode: int,
    record: dict[str, Any],
) -> PipelineStageError:
    """Record why a stage failed; its own error comes first, then the exit code."""
    error: dict[str, Any] = {
        "type": "SubprocessError", "message": f"child process exited with {returncode}",
        "returncode": returncode,
    }
    failure = cause = None
    if _status(manifest_path) == "failed":
        record["run_manifest"] = manifest_path.relative_to(request.run_dir).as_posix()
        cause = _saved_error(manifest_path)
        try:
            failure = _stage_output(
                request, sequence, stage, manifest_path, previous, loaders, status="failed"
            )
            error = dict(_read_mapping(manifest_path)["error"])
            record["failure_artifact"] = failure.to_mapping()
        except PipelineError as invalid:
            # An invalid record must not replace the failure of the stage itself.
            error["manifest_validation"] = str(invalid)
    record.update(status="failed", error=error)
    return PipelineStageError(
        sequence, stage.name, returncode, None if failure is None else failure.path, cause
    )


def _saved_error(manifest_path: Path) -> str | None:
    """The error type and first message line of a failed run."""
    error = _read_mapping(manifest_path).get("error")
    if not isinstance(error, Mapping):
        return None
    lines = [line.strip() for line in str(error.get("message", "")).splitlines() if line.strip()]
    kind = str(error.get("type", "")) or "Error"
    return f"{kind}: {lines[0]}" if lines else kind


def _open_summary(request: PipelineRequest) -> tuple[Path, dict[str, Any]]:
    """Start the index of a new run, or continue the one of the same request."""
    path = request.run_dir / "pipeline_summary.json"
    identity = {
        "h2r_tasks": [str(task) for task in request.tasks],
        "h2r_task_ids": list(request.task_ids),
        "artifact_root": str(request.artifact_root),
        "stages": [stage.name for stage in _stages(request)],
        "overrides": list(request.overrides),
    }
    if path.is_file():
        summary = dict(_read_mapping(path))
        if summary.get("pipeline_summary_schema_version") != PIPELINE_SUMMARY_SCHEMA_VERSION:
            raise PipelineError(
                f"{path} was written by another version; finish that run with the same code"
            )
        if summary.get("request") != identity:
            raise PipelineError(
                f"pipeline request does not match existing run directory: {request.run_dir}; "
                "use a new run for changed tasks or settings"
            )
        summary["status"] = "running"
        summary.pop("error", None)
        return path, summary
    if request.run_dir.exists() and any(request.run_dir.iterdir()):
        raise PipelineError(
            f"non-empty pipeline run directory lacks pipeline_summary.json: {request.run_dir}"
        )
    request.run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "pipeline_summary_schema_version": PIPELINE_SUMMARY_SCHEMA_VERSION,
        "pipeline_run_id": request.run_dir.name,
        "created_at_utc": _now(),
        "status": "running",
        "request": identity,
        "sequences": {
            sequence: {"h2r_task": str(task), "status": "pending", "stages": {}}
            for sequence, task in zip(request.sequences, request.tasks, strict=True)
        },
    }
    _write_summary(path, summary)
    return path, summary


def _write_summary(path: Path, summary: dict[str, Any]) -> None:
    """Replace the index atomically."""
    summary["updated_at_utc"] = _now()
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _status(manifest_path: Path) -> str | None:
    if not manifest_path.is_file():
        return None
    return str(_read_mapping(manifest_path).get("status", ""))


def _read_mapping(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PipelineError(f"cannot read {path}: {error}") from error
    if not isinstance(value, Mapping):
        raise PipelineError(f"{path} must contain a mapping")
    return value


def _resolve_from(root: Path, path: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (root / expanded).resolve()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
