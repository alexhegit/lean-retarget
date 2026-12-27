# Evaluation

[h2r-bench](https://github.com/DexRetargetBench/h2r-bench) evaluates the controller in its own simulation and computes the scores. LeanRetarget only runs the policy: two programs, one from each environment, talk through a socket.

## Installing the benchmark

h2r-bench has its own environment. From the root of LeanRetarget:

```bash
git clone https://github.com/DexRetargetBench/h2r-bench.git ../h2r-bench
(cd ../h2r-bench && uv sync --locked --extra evaluation --extra preprocess --extra viser --extra video)
export BENCH="$(cd ../h2r-bench && pwd)/.venv/bin/h2r-bench"
```

## Evaluating one task

This evaluates a controller for the task of the [quick start](../README.md#quick-start). The end of the training log shows the two paths to fill in:

```bash
PHYSICS=/path/to/result                          # after "physics retarget product:"
PHYSICS_RUN=$(ls -d /path/to/run/*/*-rl_train)   # after "pipeline completed:"
```

Create a batch and copy the task into it:

```bash
export BATCH=$(cd ../h2r-bench && realpath "$("$BENCH" create-evaluation-batch --label leanretarget)")
export TASK="$BATCH/inputs/tasks/cuboid"
mkdir -p "$BATCH/inputs/tasks" && cp -r examples/dexterhand_cuboid "$TASK"
```

Then run the evaluation:

```bash
"$BENCH" prepare-metrics task="$TASK" batch="$BATCH" name=cuboid
"$BENCH" declare-evaluation --batch "$BATCH" --method leanretarget --case cuboid \
  --task inputs/tasks/cuboid --spec inputs/metric-specs/cuboid --run-prefix cuboid-leanretarget \
  --backend mujoco --modes sim --seeds 0 1 --training-seed 42
"$BENCH" evaluate-server task="$TASK" spec="$BATCH/inputs/metric-specs/cuboid" mode=sim backend=mujoco \
  'seeds=[0,1]' training_seed=42 socket=/tmp/h2r-cuboid.sock batch="$BATCH" name=cuboid-leanretarget-sim &
until [ -S /tmp/h2r-cuboid.sock ] || ! kill -0 $! 2>/dev/null; do sleep 1; done

uv run --no-sync leanretarget eval --socket /tmp/h2r-cuboid.sock \
  --context "$PHYSICS_RUN/training_logs/deployment/deployment.json" \
  --checkpoint "$PHYSICS/controller/checkpoint.pth" --output /tmp/cuboid-controller
wait

"$BENCH" summarize-evaluations --batch "$BATCH"
```

The scores are in `$BATCH/reports/<id>/results.md`. If `ffmpeg` is installed, there is also a video of each seed in `$BATCH/rollouts/cuboid-leanretarget-sim/seed-N/`. To browse the results or watch a rollout in 3D:

```bash
"$BENCH" view-evaluation-results --root "$(dirname "$BATCH")"
"$BENCH" view-evaluation --run "$BATCH/rollouts/cuboid-leanretarget-sim" --seed 0
```

- The example uses two of the ten evaluation seeds. For all ten, use `--seeds 0 1 2 3 4 5 6 7 8 9` and `'seeds=[0,1,2,3,4,5,6,7,8,9]'`.
- `--training-seed` is the seed of the training, 42 by default.
- Names cannot be reused. To evaluate again, create a new batch, or change `--run-prefix` and `name`.
- A rollout marked `complete` ran to its end; that does not mean that the task succeeded. Only the scores tell you that.

For all tasks of a suite, use `evaluate-suite`, as in [reproducing the benchmark results](reproduce.md); see also [h2r-bench: a whole suite](https://github.com/DexRetargetBench/h2r-bench/blob/main/docs/evaluation/README.md#a-whole-suite).

## The controller command

```bash
uv run --no-sync leanretarget eval \
  --socket /path/to/eval.sock \
  --context /path/to/training_logs/deployment/deployment.json \
  --checkpoint /path/to/controller/checkpoint.pth \
  --output /path/to/new-directory
```

- Start `evaluate-server` first. Both programs must be able to reach the socket. Its path must be shorter than 108 characters; if it is not, use a symbolic link such as `/tmp/h2r-ipc`.
- Keep all [files that the evaluation needs](workflow.md#what-the-evaluation-needs) at their paths.
- `--step-log` records every observation and action. It slows the controller down, which counts in the measured control time.

It supports policies from RL tracking that control the arms and hands without time scaling, and does not use contact observations.

## Common errors

| Error | Reason |
| --- | --- |
| The task IDs differ | The controller was trained on another task, or the task was rebuilt. Train on the task that you evaluate |
| The initial state differs | The reference does not start where the task starts (tolerance 5 mm and 50 mrad). Regenerate it from the same task |
| The artifact has no task binding | It was made by a much older version. Start again from the task |

## Notes on the results

- The robot starts at the first frame of the reference, the objects at rest in theirs. There is no warm-up phase.
- The policy acts 30 times per second, while the evaluation simulates at 300 Hz. This is independent of the physics rate in training.
- Seeds differ only by small disturbances, so results for different seeds can be very similar. Repeating one seed can also give slightly different results because of the GPU.
- Training videos, the metrics in TensorBoard and [playback](training.md#playing-back-a-checkpoint) show how the method behaves in its own simulation. They do not replace the evaluation.

## Extras

### Showing the IK result in evaluation videos

Export the kinematic reference, then set `video.references.robot_hand.path` in h2r-bench to the output directory:

```bash
uv run --no-sync python -m leanretarget.h2r.robot_reference \
  /path/to/kinematic_references/<dataset>/<profile>/<reference> /path/to/new-directory
```

### Reporting the performance in the training simulator

h2r-bench can also show how a controller performs in the simulator it was trained in (`method-sim`). This is reported by the authors and not ranked. Create the package, then import it with `import-method-rollout` in h2r-bench:

```bash
uv run --no-sync python -m leanretarget.h2r.method_rollout \
  --context /path/to/training_logs/deployment/deployment.json \
  --checkpoint /path/to/controller/checkpoint.pth \
  --task /path/to/the/same/task --training-seed 42 \
  --output /path/to/new-directory --device cuda:0
```

The rollout starts at the first frame, without noise, randomization or resets, and continues to the end even after a failure. MJWarp is not exactly reproducible, so it runs 10 times; CPU MuJoCo runs once. Export and scoring were tested with FlashSAC on MJWarp only.
