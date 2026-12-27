# Reproducing the benchmark results

This guide trains a controller for each of the 50 tasks of DexRetargetBench set 1 (suite v0.4) and evaluates them, as was done for the LeanRetarget entry on the [leaderboard](https://dexretargetbench.github.io/). The default settings are the ones of that entry; there are no settings for individual tasks.

**What to expect.** Training on a GPU is not reproducible bit for bit, even with the same seed. Your controllers will differ from ours and the scores will vary a little. On one RTX 5090, a task took about 10 minutes on average, so all 50 take roughly 8 GPU hours. The first run is slower because it compiles GPU kernels.

## 1. Install

Install [LeanRetarget](../README.md#install) and [h2r-bench](evaluation.md#installing-the-benchmark). Use the version of h2r-bench that the entry was evaluated with:

```bash
git -C ../h2r-bench checkout 3793625abe3feb899710dcf5956d4fd34e878660
(cd ../h2r-bench && uv sync --locked --extra evaluation --extra preprocess --extra viser --extra video)
```

## 2. Build the tasks

Follow [h2r-bench: set 1](https://github.com/DexRetargetBench/h2r-bench/blob/main/docs/suites/set1.md) to download the datasets and build suite v0.4. ARCTIC, HOT3D and the MANO hand model require registration. Check the result with `h2r-bench check-suite`; it must be the released suite, otherwise the scores are not comparable. Then set:

```bash
export SUITE=/path/to/h2r_suite_v0.4
export RUNS=$PWD/runs/reproduce
```

## 3. Train

On one GPU:

```bash
uv run --no-sync uni-cumps start --gpus 0 --name repro-0
CUDA_VISIBLE_DEVICES=0 uv run --no-sync leanretarget run --suite "$SUITE" --run-dir "$RUNS/gpu0"
uv run --no-sync uni-cumps stop --name repro-0
```

On several GPUs, give each one its own share of the tasks, its own MPS service and its own run directory:

```bash
GPUS=(0 1 2 3)
TASKS=("$SUITE"/tasks/*/*/*)
for i in "${!GPUS[@]}"; do
  args=()
  for ((t = i; t < ${#TASKS[@]}; t += ${#GPUS[@]})); do args+=(--task "${TASKS[t]}"); done
  uv run --no-sync uni-cumps start --gpus "${GPUS[i]}" --name "repro-$i"
  CUDA_VISIBLE_DEVICES="${GPUS[i]}" uv run --no-sync leanretarget run "${args[@]}" \
    --run-dir "$RUNS/gpu$i" > "repro-$i.log" 2>&1 &
done
wait
for i in "${!GPUS[@]}"; do uv run --no-sync uni-cumps stop --name "repro-$i"; done
```

If a run is interrupted, start it again with the same command; finished stages are reused.

## 4. Evaluate

h2r-bench runs every controller in its own simulation with 10 seeds. [scripts/evaluate_case.py](../scripts/evaluate_case.py) finds the trained controller of each task. The policies run on the CPU.

```bash
export BATCH=$(cd ../h2r-bench && realpath "$("$BENCH" create-evaluation-batch --label leanretarget-reproduce)")
CUDA_VISIBLE_DEVICES= "$BENCH" evaluate-suite --batch "$BATCH" --suite "$SUITE" \
  --method leanretarget --training-seed 42 --training-backend mjwarp --jobs 4 \
  --controller-command "$PWD/.venv/bin/python $PWD/scripts/evaluate_case.py --runs $RUNS --case {case_id} --socket {socket} --output $BATCH/controllers"
```

`--jobs` is the number of tasks evaluated at the same time; adjust it to your CPU. To try a few tasks first, add `--case <dataset>/<sequence>/vw_free_sharpa_wave` for each.

The scores are in `$BATCH/reports/<id>/results.md`. Compare them with the LeanRetarget entry on the [leaderboard](https://dexretargetbench.github.io/). The exact conditions of that entry are listed in its [submission](https://github.com/DexRetargetBench/h2r-bench/issues/33).

To measure the time as on the leaderboard, run the training under [`time-stage`](https://github.com/DexRetargetBench/h2r-bench/blob/main/docs/evaluation/README.md#build-time-time-stage) and add `--timing` to `evaluate-suite`.
