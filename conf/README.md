# Configuration

`leanretarget <command>` starts from [base.yaml](base.yaml) and adds one file of `stage/` or `view/`. The pipeline has five stages, in this order:

| Stage | Settings | Options to choose from |
| --- | --- | --- |
| 1. `import` | [import.yaml](stage/import.yaml) | |
| 2. `postprocess` | [postprocess.yaml](stage/postprocess.yaml) | |
| 3. `kinematic` | [kinematic.yaml](stage/kinematic.yaml) | [kinematic/](stage/kinematic/): the method, Lean IK |
| 4. `action` | [action.yaml](stage/action.yaml) | [action/](stage/action/): the method, iLQR |
| 5. `rl_train` | [rl_train.yaml](stage/rl_train.yaml): task, rewards, observations, resets | [rl_train/](stage/rl_train/): `simulator`, `training`, `domain_randomization`, `early_stopping` |

- [robot/](robot/) describes the robots; stages 3 to 5 use it.
- [view/](view/) has the viewers behind `leanretarget view`.

The settings of a stage start with its name. Change a single one with `rl_train.training.num_envs=4096`, or choose another file with `stage/rl_train/simulator=mujoco` or `robot=vw_free_wuji_hand2_2`. `leanretarget <stage> ... --cfg job` prints the result without running it.
