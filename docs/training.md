# Training

`rl_tracking` trains a policy that corrects the commands from action retargeting so that the robot moves the objects as in the demonstration. The objects follow real physics during training. The default algorithm is FlashSAC on the MJWarp simulator.

## Starting a training

[Set the task](install.md#setting-the-task-once) and run:

```bash
uv run --no-sync uni-cumps start --gpus 0
MUJOCO_GL=egl uv run --no-sync leanretarget rl_train --input /path/to/action-artifact
uv run --no-sync uni-cumps stop
```

`--input` is the result of action retargeting, or of kinematic retargeting if you skip that stage. Every training needs [CUDA MPS](cuda-mps.md); check that the log contains `CUDA MPS via uni-cumps daemon`.

All further arguments are settings, for example:

```bash
leanretarget rl_train --input ... robot=vw_free_sharpa_wave \
  rl_train.training.num_envs=4096
```

| Common setting under `rl_train.training` | Meaning |
| --- | --- |
| `num_envs` | Number of parallel environments |
| `max_iterations` | Upper limit of the training length |
| `save_interval` | Iterations between checkpoints |
| `logger` | Where metrics are logged |

- The defaults are in [rl_train.yaml](../conf/stage/rl_train.yaml), [training/](../conf/stage/rl_train/training/) and [conf/robot/](../conf/robot/). For what the task settings do, see [training options](training-options.md).
- The robot must be the one of the input.
- The training uses the GPU in `LEANRETARGET_RETARGET_DEVICE`, or `cuda:0`. FlashSAC needs a GPU.
- Training on a GPU is not reproducible bit for bit, even with a fixed seed.

## When training stops

Every 1,000 iterations, FlashSAC tests the policy on 100 rollouts with the physics rate and the small object disturbances of h2r-bench. A checkpoint **qualifies** if all four success rates are at least 95%. The rule `first_hit` then stops the training after two validations in a row in which

- the checkpoint qualifies, and
- its tracking accuracy (AUC) is at most one point better than the best before, so further training gains little.

The result is the qualifying checkpoint with the best AUC. If none qualifies before `max_iterations`, it is the one with the best AUC. The settings are in [early_stopping/](../conf/stage/rl_train/early_stopping/).

### Several checkpoints from one training

To compare a fast and an accurate variant, train once with the rule `plateau`, which continues until the AUC hardly improves, and pick the checkpoints afterwards. Run the training under `time-stage` of h2r-bench, which records the time of every validation as a [milestone](https://github.com/DexRetargetBench/h2r-bench/blob/main/docs/evaluation/README.md#milestones):

```bash
/path/to/h2r-bench time-stage --record "$RUNS/$CASE_ID/build.jsonl" --stage train -- \
  leanretarget rl_train --input /path/to/action-artifact \
  stage/rl_train/early_stopping=plateau
```

Once all trainings are done, compare stopping rules and export the checkpoints they would have chosen:

```bash
uv run --no-sync python scripts/select_checkpoints.py --build-record "$RUNS/{case_id}/build.jsonl" \
  --rule fast=first_hit,window=0,consecutive=1 --rule accurate=plateau,window=3 \
  --export "$RUNS/selected" --h2r-bench /path/to/h2r-bench   # leave out this line to compare only
```

- A rule is `name=preset[,setting=value...]`. `window=0` stops at the first qualifying checkpoint.
- Use the same rule for all tasks, and choose it before you look at benchmark scores.
- A rule must stop earlier than the training did, otherwise it just gives the end of the training.
- Keep all `model_N.pt` files until the evaluation is done. The export contains a `build.jsonl` for each variant, for `declare-evaluation --variant <name> --build-record`.
- Do not combine `plateau` with the [VOC curriculum](training-options.md#virtual-object-control-voc).

## Choosing the training simulator

`stage/rl_train/simulator=mjwarp` (default) simulates on the GPU. `stage/rl_train/simulator=mujoco` simulates on the CPU, with physics that is exactly reproducible. Everything else in the task is the same. The simulator of the evaluation is chosen separately in h2r-bench.

If the training log shows `nefc overflow`, MJWarp ran out of space for contact constraints and dropped some. Give it more, at the cost of GPU memory (the defaults are 1024 and 512):

```text
rl_train.simulator.mjwarp_njmax=2048 +rl_train.simulator.mjwarp_nconmax=1024
```

## Playing back a checkpoint

Training records no videos. To make one from a finished training:

```bash
MUJOCO_GL=egl uv run --no-sync leanretarget view /path/to/physics-artifact
```

This writes `tracking_checkpoint_play.mp4`. It uses the simulator and settings of the training, without noise, and is no substitute for the evaluation.

Settings under `rl_train.recording.checkpoint_play`:

| Setting | Meaning |
| --- | --- |
| `checkpoint` | `null` for the delivered checkpoint, a number N for `model_N.pt`, or a path |
| `video` | Write the video |
| `viser.enabled` | Show the rollout in 3D in the browser until Ctrl-C, with the reference in translucent cyan |

The camera follows the scene automatically; set `lookat`, `distance` (m), `elevation` and `azimuth` (degrees) in `rl_train.visuals.camera` to change the view. Runs made with much older code have to be played back with the commit they were trained with.

## Speeding up training

The defaults are already the fast settings. These switches mainly help with troubleshooting. All are under `rl_train.training`.

| Setting | Default | Effect |
| --- | --- | --- |
| `early_stopping.asynchronous` | on | Validates in a separate process while training continues |
| `collector_early_start` | on | Starts the simulation process while the learner is still compiling |
| `collector_reset_graph` | off | Compiles environment resets into one GPU graph. About 15% faster per iteration without MPS, but only about 2% with it |
| `algo_params.use_whole_cycle_cuda_graph` | on | Runs the learner update as one GPU graph |
| `algo_params.use_compile` | on | Compiles the networks. Off also turns off the graph |
| `algo_params.fuse_learner_steps` | on | Merges the small optimizer steps into a few GPU kernels, without changing the result of the update |
