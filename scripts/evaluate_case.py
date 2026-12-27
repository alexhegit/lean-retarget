"""Evaluate the controller that a pipeline run trained for one case of an h2r-bench suite.

Meant for `h2r-bench evaluate-suite --controller-command`; see docs/reproduce.md.
"""

import argparse
import json
from pathlib import Path

from leanretarget.h2r import evaluation


def find_controller(runs: Path, case_id: str) -> tuple[Path, Path]:
    """The deployment file and the checkpoint of a case.

    ``runs`` is a pipeline run directory or holds several, for example one per GPU.
    """
    found = []
    name = "pipeline_summary.json"
    for summary_path in [*runs.glob(name), *runs.glob(f"*/{name}")]:
        for sequence in json.loads(summary_path.read_text())["sequences"].values():
            # A suite keeps the task of a case in tasks/<case_id>.
            if not sequence["h2r_task"].endswith(f"/tasks/{case_id}"):
                continue
            stages = sequence["stages"]
            # Runs before December 26, 2026 call the training stage "physics".
            physics = stages.get("rl_train") or stages.get("physics", {})
            if physics.get("status") != "completed":
                raise SystemExit(f"{case_id}: training is not completed in {summary_path.parent}")
            run, output = summary_path.parent / physics["run_dir"], physics["output"]
            found.append((
                run / "training_logs/deployment/deployment.json",
                Path(output["store_root"]) / output["path"] / "controller/checkpoint.pth",
            ))
    if len(found) != 1:
        raise SystemExit(
            f"{case_id}: expected one trained controller below {runs}, found {len(found)}"
        )
    return found[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True,
                        help="pipeline run directory, or a directory that contains several")
    parser.add_argument("--case", required=True, help="case_id of the suite")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="directory for the outputs of all cases; this case adds a new one")
    args = parser.parse_args()
    context, checkpoint = find_controller(args.runs.resolve(), args.case)
    evaluation.main([
        "--socket", args.socket, "--context", str(context), "--checkpoint", str(checkpoint),
        "--output", str(args.output.resolve() / args.case),
    ])


if __name__ == "__main__":
    main()
