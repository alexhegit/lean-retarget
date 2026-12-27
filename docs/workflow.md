# Workflow: from a task to a controller

A **task** is a directory from h2r-bench that combines a demonstration, a robot and a physics scene. The pipeline turns it into a controller in five stages:

| Stage | `leanretarget` command | Result |
| --- | --- | --- |
| 1. Import | `import` | The human demonstration with its objects and table, in LeanRetarget's format |
| 2. Postprocess | `postprocess` | The demonstration prepared for the next stages, with points on the objects |
| 3. Kinematic retargeting | `kinematic` | Joint trajectories that imitate the human hands |
| 4. Action retargeting | `action` | Joint commands that make the simulated robot follow these trajectories |
| 5. Physics retargeting | `rl_train` | A trained policy |

## Running everything

```bash
uv run --no-sync uni-cumps start --gpus 0
uv run --no-sync leanretarget run --task /path/to/task
uv run --no-sync uni-cumps stop
```

Training needs [CUDA MPS](cuda-mps.md), which the first and last lines start and stop. Settings are added as `key=value`; each one goes to the stages that read it.

| To | Do this |
| --- | --- |
| Resume an interrupted run | Repeat the command with `--run-dir /path/to/that/run`. Finished stages are reused |
| Run several tasks | Repeat `--task`, or use `--suite /path/to/suite` |
| Use another GPU | Put `CUDA_VISIBLE_DEVICES=1` before the command, and start the MPS service [for that GPU](cuda-mps.md#several-gpus) |
| Use another robot | `robot=<name>`; it must match the robot of the task, see [robots](robots.md) |
| Change a setting | For example `kinematic.method.target_fps=90` or `rl_train.training.num_envs=4096` |
| Extract human contact for [contact rewards](training-options.md#contact-rewards) | `postprocess.contacts.enabled=true` |
| Skip action retargeting | `--skip-action rl_train.task.observation.action_base=kinematic_reference` |

Use a separate run directory for each pipeline that runs at the same time, and for each robot.

At the end, the log prints two paths that you need for the evaluation:

- `physics retarget product:` is the directory with the checkpoint. Below it is called `PHYSICS`.
- `pipeline completed:` is the directory of the run. In it, `<task>/05-rl_train` (`04-rl_train` without action retargeting) is the directory of the training. Below it is called `PHYSICS_RUN`.

## Running one stage at a time

[Set the task](install.md#setting-the-task-once) in the environment first. Each stage prints the path of its result after `artifact:`; pass it to the next stage.

```bash
uv run --no-sync leanretarget import
uv run --no-sync leanretarget postprocess --input "$IMPORTED"
uv run --no-sync leanretarget kinematic --input "$POSTPROCESSED"
uv run --no-sync leanretarget action --input "$KINEMATIC"

uv run --no-sync uni-cumps start --gpus 0
uv run --no-sync leanretarget rl_train --input "$ACTION"
uv run --no-sync uni-cumps stop
```

- To look at the result of any stage, run `leanretarget view <artifact>`. It opens a page in the browser; for a trained policy it [records a video](training.md#playing-back-a-checkpoint). In a container, add `visualization.host=0.0.0.0` and publish the port (`visualization.port`, 17831).
- After action retargeting, check that `diagnostics.complete_reference` is `true` in the `manifest.json` of the result.
- Action retargeting and training must use the same physics step (1/120 s by default) and control period (1/30 s). If you change the robot or its settings, use the same ones in all stages.
- Append `--cfg job` to the command of a stage to print its settings without running it. Every run directory keeps its settings in `.hydra/config.yaml` and its status in `run_manifest.json`.
- Actions generated with MuJoCo 3 are rejected by MuJoCo 4. Generate them again from the same kinematic reference.

## What the evaluation needs

Keep these files readable at their original paths until the [evaluation](evaluation.md) is done:

| What | Where |
| --- | --- |
| Checkpoint | `$PHYSICS/controller/checkpoint.pth`, or another one from the same training |
| Deployment files | The whole directory `$PHYSICS_RUN/training_logs/deployment/` |
| Reference and task | The `reference_path` in `deployment.json`, its parent artifacts and the original task |
