# LeanRetarget documentation

New here? Start with the [README quick start](../README.md#quick-start), then read the guides in this order.

| Guide | What it covers |
| --- | --- |
| [Installation](install.md) | Requirements, optional components, environment variables |
| [Workflow](workflow.md) | Running the whole pipeline or one stage at a time |
| [Tasks and inputs](inputs.md) | What a task contains and how it is imported |
| [Robots](robots.md) | Choosing and configuring a robot, viewing it, mapping contacts |
| [Training](training.md) | Starting a training, early stopping, backends, playback |
| [Training options](training-options.md) | Rewards, observations, randomization, curricula |
| [Monitoring](monitoring.md) | TensorBoard metrics and finding out why a training fails |
| [CUDA MPS](cuda-mps.md) | The GPU sharing service that every training needs |
| [Evaluation](evaluation.md) | Scoring a controller in h2r-bench |
| [Reproducing the benchmark results](reproduce.md) | Training and evaluating all 50 tasks |

## Methods

Each stage has a default method, which you can replace independently of the others.

| Stage | Default | Alternatives |
| --- | --- | --- |
| Kinematic retargeting | [Lean IK](methods/lean-ik.md) | None |
| Action retargeting | [iLQR](methods/action.md) | Skip the stage |
| Training | [RL tracking with FlashSAC](training.md) | None |

## For developers

[Scripts](../scripts/README.md) · [tests](../tests/README.md)
