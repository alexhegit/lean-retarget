# Action retargeting

A robot does not reach a commanded position instantly: it lags behind and sags under its own weight. Action retargeting simulates the robot and finds commands with which it actually follows the kinematic result. Training then starts from these commands.

In this stage the objects simply follow the demonstration, so a good result does not yet mean that the robot can hold them. If you do not need this stage, you can [skip it](../workflow.md#running-everything).

```bash
uv run --no-sync leanretarget action --input /path/to/kinematic-reference
```

To view the result:

```bash
uv run --no-sync leanretarget view /path/to/action-artifact hydra.run.dir=/tmp/action-view
```

## The method

The commands are found with iLQR over the whole trajectory, on the CPU and without contacts. The first run compiles a small C++ library with `g++` and stores it in `~/.cache/leanretarget/action_native`, or in `LEANRETARGET_NATIVE_CACHE`.

## Common settings

They are under `action.method`:

| Setting | Meaning |
| --- | --- |
| `joint_position_weight`, `joint_velocity_weight` | How closely the reference is followed |
| `control_acceleration_weight` | Smoothness of the commands; 0 turns it off |

The [joint scales](../robots.md#joint-scales) of the robot distribute these weights over the joints. `backward_blocks=finger` treats each finger separately, which is faster but less exact. More settings are in [conf/stage/action/ilqr.yaml](../../conf/stage/action/ilqr.yaml).

## Checking the result

The `manifest.json` of the result contains `diagnostics`:

| Field | Meaning |
| --- | --- |
| `complete_reference` | Must be `true` before training. `false` means that only a part was solved |
| `fingertip_rmse_m`, `wrist_position_rmse_m`, `wrist_rotation_rmse_rad` | How far the simulated hand is from the reference |
| `finger_rmse_rad`, `arm_translation_rmse_m`, `arm_rotation_rmse_rad` | The same for the joints |

Use the same robot settings, physics step and control period in the training. Pipeline runs that solved this stage with an older version cannot be resumed; run the stage again.
