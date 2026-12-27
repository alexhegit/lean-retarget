# Focused tests

In the [environment of the installation](../docs/install.md), with the development packages (`uv sync --locked --inexact`), choose the tests that match the change, for example for the pipeline and the configuration:

```bash
uv run --no-sync pytest -q tests/runtime/test_pipeline.py tests/configuration/test_hydra_config.py
```

Tests of general contracts, artifacts and model boundaries use synthetic input. Tests that need real robot meshes take an h2r suite from `LEANRETARGET_H2R_SUITE` and pick a task with the hand model and hands they need. They are skipped if it is not set or has no matching task; a configured but broken input still fails. To run them in the same environment:

```bash
uv run --no-sync pytest -q tests/kinematic_retarget/lean_ik/test_single_hand.py tests/kinematic_retarget/lean_ik/test_solve.py
```

The tests do not load `.env` by themselves, do not import code from neighboring checkouts, and download neither data nor licenses.
