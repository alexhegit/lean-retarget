# Scripts

All stages, viewers and the evaluation are commands of the package, `uv run --no-sync leanretarget <command>`; see the [workflow](../docs/workflow.md). Without arguments it lists all commands. This directory only holds helper scripts. Run them from the repository root with `uv run --no-sync python scripts/<script>`.

| Script | Purpose |
| --- | --- |
| `select_checkpoints.py` | [Several checkpoints from one training](../docs/training.md#several-checkpoints-from-one-training): compares stopping rules and exports checkpoints |
| `plot_segment_diagnostics.py` | [Diagnostics by segment](../docs/monitoring.md#finding-the-difficult-part-of-a-demonstration) |
| `evaluate_case.py` | Called by `evaluate-suite` of h2r-bench; finds the controller that a pipeline trained and evaluates it, see [reproducing the results](../docs/reproduce.md) |
