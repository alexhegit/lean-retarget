"""Pick checkpoints of finished long trainings by stopping rule, one rule for every case.

Every case was trained once under h2r-bench ``time-stage``; its build record lists a milestone
per validated checkpoint, beside which ``validation.jsonl`` lies. A rule is replayed on those
validations: it sees only what had been measured when it stops, and its time runs to the stop.

Compare candidate rules, then export the chosen ones for evaluation:

    python scripts/select_checkpoints.py --build-record 'runs/long/{case_id}/build.jsonl' \
        --rule fast=first_hit,window=0,consecutive=1 --rule balanced=first_hit \
        --rule accurate=plateau,window=3
    ... --rule fast=first_hit,window=0,consecutive=1 --export runs/long/selected \
        --h2r-bench /path/to/h2r-bench

A rule is ``name=preset[,field=value...]``: a preset of
``conf/stage/rl_train/early_stopping`` with fields of ``StoppingRule`` replaced.
Export writes ``<export>/<name>/<case_id>/`` with ``selection.json``, ``checkpoint.pt`` (a link)
and ``build.jsonl``. Choose rules before looking at bench scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from omegaconf import OmegaConf

from leanretarget.physics_retarget.tracking.training.early_stopping import (
    RATES,
    Candidate,
    StoppingRule,
    milestone_name,
)

PRESETS = Path(__file__).resolve().parents[1] / "conf/stage/rl_train/early_stopping"


@dataclass(frozen=True)
class Case:
    case_id: str
    record: Path
    runs: list[dict]
    validation: Path
    history: list[Candidate]
    rows: dict[int, dict]


def parse_rule(text: str) -> tuple[str, StoppingRule]:
    name, _, spec = text.partition("=")
    preset, *overrides = spec.split(",")
    if not re.fullmatch(r"[\w.-]+", name) or not (PRESETS / f"{preset}.yaml").is_file():
        raise argparse.ArgumentTypeError(f"not name=preset[,field=value...]: {text}")
    values = OmegaConf.to_container(
        OmegaConf.merge(
            *(OmegaConf.load(PRESETS / f"{part}.yaml") for part in ("common", preset)),
            OmegaConf.from_dotlist(overrides),
        )
    )
    known = {field.name for field in fields(StoppingRule)}
    if unknown := {item.partition("=")[0] for item in overrides} - known:
        raise argparse.ArgumentTypeError(f"unknown rule fields {sorted(unknown)} in {text}")
    try:
        return name, StoppingRule(**{key: values[key] for key in known})
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text}: {error}") from error


def find_records(pattern: str) -> dict[str, Path]:
    """``{case_id}`` in the pattern matches any path part or parts; ``*`` stays within one."""
    if pattern.count("{case_id}") != 1:
        raise ValueError("--build-record must contain {case_id} once")
    pattern = str(Path(pattern).absolute())
    before, after = (re.escape(part).replace(r"\*", "[^/]*") for part in pattern.split("{case_id}"))
    expression = re.compile(f"{before}(.+?){after}")
    fixed = pattern[: re.search(r"[*{]", pattern).start()].rpartition("/")[0]
    records: dict[str, Path] = {}
    for path in sorted(Path(fixed).rglob(Path(pattern).name)):
        if match := expression.fullmatch(str(path)):
            if match[1] in records:
                raise ValueError(f"Two build records for {match[1]}: {records[match[1]]}, {path}")
            records[match[1]] = path
    if not records:
        raise ValueError(f"No build record matches {pattern}")
    return records


def load_case(case_id: str, record: Path) -> Case:
    runs = [json.loads(line) for line in record.read_text().splitlines() if line.strip()]
    trained = [run for run in runs if run["stage"] == "train" and run.get("milestones")]
    if not trained:
        raise ValueError(f"{record} has no training milestones")
    # A resumed training starts its log with the validations it continues.
    log = Path(trained[-1]["milestones"][-1]["artifact"]["path"]).with_name("validation.jsonl")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    return Case(
        case_id, record, runs, log, [Candidate.from_row(row) for row in rows],
        {row["iteration"]: row for row in rows},
    )


def offline_seconds(runs: list[dict], stop_at: str) -> float:
    """Build time with training stopped at a milestone, counted as h2r-bench counts it:
    successful runs, the failed runs they continued, and the run's own finishing up."""
    total = 0.0
    for stage in ("prepare", "train"):
        stage_runs = [run for run in runs if run["stage"] == stage]
        walls = [run["wall_s"] for run in stage_runs]
        done = [run["status"] == "succeeded" for run in stage_runs]
        if stage == "train":
            reports = [
                (index, milestone["wall_s"])
                for index, run in enumerate(stage_runs)
                for milestone in run.get("milestones", [])
                if milestone["name"] == stop_at
            ]
            if not reports:
                raise ValueError(f"The build record has no milestone {stop_at}")
            stop, reached = reports[-1]  # a resumed run replaces what it repeats
            walls[stop] += reached - stage_runs[stop]["milestones"][-1]["wall_s"]
            walls, done = walls[: stop + 1], [*done[:stop], True]
        counted = set()
        for index in (i for i, ok in enumerate(done) if ok):
            counted.add(index)
            while stage_runs[index].get("continues") and index and not done[index - 1]:
                index -= 1
                counted.add(index)
        total += sum(walls[index] for index in counted)
    return total


def compare(cases: list[Case], rules: list[tuple[str, StoppingRule]]) -> None:
    print(f"{len(cases)} cases; means over cases, on the training-side validation\n")
    print("| rule | AUC10-All | " + " | ".join(RATES)
          + " | stop iter | delivered iter | offline min | not triggered |")
    print("| --- |" + " ---: |" * (len(RATES) + 5))
    missed = {}
    for name, rule in rules:
        outcomes = [(case, *rule.replay(case.history)) for case in cases]
        columns = [
            [chosen.auc10_all for _, _, chosen, _ in outcomes],
            *([case.rows[chosen.iteration][rate] for case, _, chosen, _ in outcomes]
              for rate in RATES),
            [stop.iteration for _, stop, _, _ in outcomes],
            [chosen.iteration for _, _, chosen, _ in outcomes],
            [offline_seconds(case.runs, milestone_name(stop.iteration)) / 60
             for case, stop, _, _ in outcomes],
        ]
        means = [sum(column) / len(column) for column in columns]
        missed[name] = [case.case_id for case, _, _, triggered in outcomes if not triggered]
        cells = [f"{means[0]:.2f}", *(f"{value:.3f}" for value in means[1:5]),
                 *(f"{value:.0f}" for value in means[5:7]), f"{means[7]:.1f}"]
        print(f"| {name} | " + " | ".join(cells) + f" | {len(missed[name])} |")
    for name, rule in rules:
        print(f"\n{name}: {asdict(rule)}")
        if missed[name]:
            print(f"  not triggered by the end of training: {', '.join(missed[name])}")


def export(cases, rules, output: Path, bench: Path) -> None:
    for name, _ in rules:
        if (output / name).exists():
            raise FileExistsError(output / name)

    def one(job):
        (name, rule), case = job
        stop, chosen, triggered = rule.replay(case.history)
        directory = output / name / case.case_id
        directory.mkdir(parents=True)
        record = directory / "build.jsonl"
        subprocess.run(
            [bench, "cut-build-record", "--record", case.record, "--output", record,
             "--stop-at", milestone_name(stop.iteration),
             "--artifact", milestone_name(chosen.iteration)],
            check=True, stdout=subprocess.DEVNULL,
        )
        stages = [json.loads(line) for line in record.read_text().splitlines()]
        cut = next(stage for stage in stages if "cut" in stage)
        checkpoint = Path(chosen.checkpoint)
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != cut["artifact"]["sha256"]:
            raise ValueError(f"{checkpoint} changed since training reported it")
        (directory / "checkpoint.pt").symlink_to(checkpoint)
        selection = {
            "case_id": case.case_id,
            "rule": {"name": name, **asdict(rule)},
            "triggered": triggered,
            "stop_iteration": stop.iteration,
            "selected_iteration": chosen.iteration,
            "selected_checkpoint": str(checkpoint),
            "selected_checkpoint_sha256": digest,
            "selected_auc10_all": chosen.auc10_all,
            "offline_s": offline_seconds(case.runs, milestone_name(stop.iteration)),
            "validation": str(case.validation),
            "build_record": str(case.record),
        }
        (directory / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, ((rule, case) for rule in rules for case in cases)))
    print(f"\nExported {len(rules)} rules for {len(cases)} cases to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--build-record", required=True, help="path containing {case_id}")
    parser.add_argument("--rule", action="append", required=True, type=parse_rule)
    parser.add_argument("--export", type=Path, help="write the selections of every --rule here")
    parser.add_argument("--h2r-bench", type=Path, help="h2r-bench executable, for --export")
    args = parser.parse_args()
    if len({name for name, _ in args.rule}) != len(args.rule):
        parser.error("rule names must differ")
    if args.export and not args.h2r_bench:
        parser.error("--export needs --h2r-bench")
    cases = [load_case(*item) for item in find_records(args.build_record).items()]
    compare(cases, args.rule)
    if args.export:
        export(cases, args.rule, args.export.absolute(), args.h2r_bench)


if __name__ == "__main__":
    main()
