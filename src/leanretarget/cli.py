"""The ``leanretarget`` command."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

# (command, summary); the first five are the stages of the pipeline.
COMMANDS = (
    ("run", "run the five stages below for one or more h2r tasks"),
    ("import", "1. read an h2r task"),
    ("postprocess", "2. add features to the imported demonstration"),
    ("kinematic", "3. retarget the human motion to the robot"),
    ("action", "4. turn the robot motion into commands"),
    ("rl_train", "5. train a controller"),
    ("view", "show the result of any stage, or a robot"),
    ("eval", "connect a controller to an h2r-bench evaluation"),
)
# What each artifact is shown with.
VIEWS = {
    "leanretarget.human_demo": "view_demo",
    "leanretarget.postprocessed_human_demo": "view_demo",
    "leanretarget.robot_kinematic_reference": "view_reference",
    "leanretarget.action_retarget": "view_action",
    "leanretarget.physics_retarget": "view_policy",
}
# Settings renamed on December 26, 2026, longer names first.
RENAMED = (
    ("physics_retarget/rl_tracking/domain_randomization", "stage/rl_train/domain_randomization"),
    ("physics_retarget/rl_tracking/early_stopping", "stage/rl_train/early_stopping"),
    ("physics_retarget/rl_tracking/training", "stage/rl_train/training"),
    ("physics_retarget.options.training.early_stopping", "rl_train.early_stopping"),
    ("physics_retarget.options", "rl_train"),
    ("retarget_backend.options", "rl_train.simulator"),
    ("retarget_backend", "stage/rl_train/simulator"),
    ("kinematic_retarget.options", "kinematic.method"),
    ("kinematic_retarget", "stage/kinematic"),
    ("action_retarget.options", "action.method"),
    ("action_retarget", "stage/action"),
    ("postprocessing.options", "postprocess"),
    ("task.h2r_task", "import.task"),
    ("task.fingertip_keypoints", "import.fingertip_keypoints"),
    ("task.start", "kinematic.start"),
    ("task.end", "kinematic.end"),
)
OVERRIDES = "Other arguments are Hydra overrides (key=value) or options such as --cfg job."


def _parser(name: str, description: str) -> argparse.ArgumentParser:
    # No abbreviations: they would swallow options meant for Hydra.
    return argparse.ArgumentParser(
        prog=f"leanretarget {name}", description=description, allow_abbrev=False
    )


def _run_command(name: str, overrides: Sequence[str]) -> int:
    """Run one stage or viewer in this process."""
    from leanretarget.commands import selection
    from leanretarget.runtime import hydra_entry

    sys.argv = ["leanretarget", selection(name), *overrides]
    hydra_entry.main()
    hydra_entry.exit_without_teardown()
    return 0


def _reject(overrides: Sequence[str], keys: dict[str, str]) -> None:
    """Refuse overrides of settings that have an option of their own or an outdated name."""
    keys = {**keys, "command": "leanretarget <command>", "stage": "leanretarget <command>",
            "view": "leanretarget <command>"}
    for override in overrides:
        key, equals, value = override.partition("=")
        name = key.strip().lstrip("+~")
        if name in keys:
            raise SystemExit(f"leanretarget: use {keys[name]} instead of {override!r}")
        for old, new in RENAMED:
            if name == old or name.startswith((f"{old}.", f"{old}@")):
                rest = name[len(old):] if name.startswith(f"{old}.") else ""
                mark = key[: len(key) - len(key.lstrip("+~"))]
                raise SystemExit(
                    f"leanretarget: {override!r} is now {f'{mark}{new}{rest}{equals}{value}'!r}"
                )


def _bind_mps(enabled: bool) -> None:
    if enabled:
        from leanretarget.runtime.cuda_mps import mps_binding

        os.environ.update(mps_binding(os.environ))


def run_main(argv: Sequence[str]) -> int:
    """Run the whole pipeline."""
    parser = _parser(
        "run",
        "Run all stages for one or more h2r tasks. Other arguments are Hydra overrides "
        "(key=value); each one goes to the stages that read it.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--task", type=Path, action="append",
                        help="h2r task directory; repeat for several tasks")
    source.add_argument("--suite", type=Path, help="h2r suite directory; runs all of its cases")
    parser.add_argument("--run-dir", type=Path,
                        help="output directory; an existing one of the same command is resumed")
    parser.add_argument("--artifact-root", type=Path,
                        help="where the artifacts go (default: <run-dir>/artifacts)")
    parser.add_argument("--skip-action", action="store_true",
                        help="train from the kinematic reference")
    parser.add_argument("--no-mps", action="store_true",
                        help="do not use a running uni-cumps CUDA MPS daemon")
    args, overrides = parser.parse_known_args(argv)
    if options := [override for override in overrides if override.startswith("-")]:
        parser.error(f"unknown options: {' '.join(options)}")
    _reject(overrides, {"import.task": "--task"})

    from leanretarget.runtime import default_run_dir
    from leanretarget.runtime.pipeline import (
        REPOSITORY_ROOT,
        PipelineError,
        PipelineRequest,
        PipelineStageError,
        run_pipeline,
    )

    try:
        if args.suite is None:
            tasks = tuple(path.expanduser().resolve() for path in args.task)
        else:
            import h2r_io

            try:
                suite = h2r_io.load_suite(args.suite.expanduser())
            except (OSError, ValueError) as error:
                raise PipelineError(f"cannot read h2r suite {args.suite}: {error}") from error
            tasks = tuple(case.task for case in suite.cases)
        _bind_mps(not args.no_mps)
        result = run_pipeline(PipelineRequest(
            run_dir=args.run_dir or default_run_dir(REPOSITORY_ROOT, "run"),
            tasks=tasks,
            overrides=tuple(overrides),
            artifact_root=args.artifact_root,
            skip_action=args.skip_action,
        ))
    except PipelineStageError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.returncode if error.returncode > 0 else 1
    except PipelineError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: pipeline interrupted", file=sys.stderr)
        return 130
    print(f"pipeline completed: {result.run_dir}")
    print(f"pipeline summary: {result.summary_path}")
    for path in result.final_artifacts:
        print(f"physics retarget product: {path}")
    return 0


def import_main(argv: Sequence[str]) -> int:
    """Run the first stage."""
    parser = _parser("import", f"Read an h2r task. {OVERRIDES}")
    parser.add_argument("--task", type=Path, help="h2r task (default: $LEANRETARGET_H2R_TASK)")
    args, overrides = parser.parse_known_args(argv)
    _reject(overrides, {"import.task": "--task"})
    if args.task is not None:
        overrides = [f"import.task={args.task.expanduser().resolve()}", *overrides]
    return _run_command("import", overrides)


def stage_main(name: str, argv: Sequence[str]) -> int:
    """Run one of the stages that continue from an artifact."""
    summary = dict(COMMANDS)[name].split(". ", 1)[1]
    parser = _parser(name, f"{summary[0].upper()}{summary[1:]}. {OVERRIDES}")
    parser.add_argument("--input", type=Path, required=True,
                        help="artifact of the stage before"
                        + (", or a kinematic reference" if name == "rl_train" else ""))
    if name == "rl_train":
        parser.add_argument("--no-mps", action="store_true",
                            help="do not use a running uni-cumps CUDA MPS daemon")
    args, overrides = parser.parse_known_args(argv)
    _reject(overrides, {"artifact_input.path": "--input"})
    overrides = [f"artifact_input.path={args.input.expanduser().resolve()}", *overrides]
    if name != "rl_train":
        return _run_command(name, overrides)
    from unilab.interruption import run_process_with_graceful_interrupt

    from leanretarget.runtime.pipeline import STAGE_ENTRY

    _bind_mps(not args.no_mps)
    return run_process_with_graceful_interrupt(
        [sys.executable, *STAGE_ENTRY, "+stage=rl_train", *overrides]
    )


def view_main(argv: Sequence[str]) -> int:
    """Show an artifact with the viewer for its type, or a robot."""
    parser = _parser(
        "view",
        "Show the result of a stage: a page in the browser, or a video for a trained "
        f"controller. {OVERRIDES}",
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("artifact", type=Path, nargs="?", help="artifact directory")
    target.add_argument("--robot", help="show this robot of conf/robot/ instead")
    parser.add_argument("--task", type=Path,
                        help="with --robot: h2r task that holds the robot "
                             "(default: $LEANRETARGET_H2R_TASK)")
    # The first argument is the artifact; a key=value argument is always an override.
    overrides = [argument for argument in argv if _is_override(argument)]
    args, options = parser.parse_known_args([a for a in argv if not _is_override(a)])
    overrides += options
    _reject(overrides, {
        "robot": "--robot", "artifact_input.path": "leanretarget view <artifact>",
    })
    if args.robot is not None:
        source = [] if args.task is None else [
            f"robot.source.task={args.task.expanduser().resolve()}"
        ]
        return _run_command("view_robot", [f"robot={args.robot}", *source, *overrides])
    if args.task is not None:
        parser.error("--task belongs to --robot")
    path = args.artifact.expanduser().resolve()
    manifest = path / "manifest.json"
    if not manifest.is_file():
        raise SystemExit(f"leanretarget view: {path} is not an artifact (no manifest.json)")
    artifact_type = json.loads(manifest.read_text(encoding="utf-8")).get("artifact_type")
    if artifact_type not in VIEWS:
        raise SystemExit(f"leanretarget view: nothing shows artifacts of type {artifact_type!r}")
    return _run_command(VIEWS[artifact_type], [f"artifact_input.path={path}", *overrides])


def _is_override(argument: str) -> bool:
    return "=" in argument and not argument.startswith("-") and not Path(argument).exists()


def eval_main(argv: Sequence[str]) -> int:
    """Run the h2r evaluation client."""
    from leanretarget.h2r import evaluation

    return evaluation.main(argv, prog="leanretarget eval") or 0


def _usage() -> str:
    width = max(len(name) for name, _ in COMMANDS)
    lines = [f"  {name:<{width}}  {summary}" for name, summary in COMMANDS]
    return "\n".join([
        "usage: leanretarget <command> [options] [key=value ...]", "", *lines, "",
        "`leanretarget <command> --help` lists the options of a command.",
    ])


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0
    name, rest = argv[0], argv[1:]
    if name == "train":
        raise SystemExit("leanretarget: `train` is now `leanretarget rl_train`")
    if name not in dict(COMMANDS):
        raise SystemExit(f"leanretarget: unknown command {name!r}\n\n{_usage()}")
    special = {"run": run_main, "import": import_main, "view": view_main, "eval": eval_main}
    return special[name](rest) if name in special else stage_main(name, rest)
