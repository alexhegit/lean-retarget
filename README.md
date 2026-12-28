<div align="center">

# LeanRetarget

**From a human hand–object demonstration to a dexterous robot controller.**

[![Project Page](https://img.shields.io/badge/project-page-285780)](https://lean-retarget.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.40583-b31b1b)](https://arxiv.org/abs/2612.40583)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](pyproject.toml)
[![DexRetargetBench](https://img.shields.io/badge/benchmark-DexRetargetBench-2EA44F)](https://dexretargetbench.github.io/)
[![Retarget Gallery](https://img.shields.io/badge/gallery-Retarget_Gallery-285780)](https://github.com/lean-retarget/retarget-gallery)

English | [简体中文](README_zh.md)

</div>

<a href="https://lean-retarget.github.io/#video"><img src="https://lean-retarget.github.io/assets/media/teaser.jpg" alt="One recipe, 50 tasks: robot hands controlled by LeanRetarget in all 50 tasks of DexRetargetBench, one task per tile."></a>

<p align="center"><sub>Our controllers for all 50 benchmark tasks, in simulation. <a href="https://lean-retarget.github.io/#video">Watch the video</a></sub></p>

LeanRetarget takes a task from [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench) (a human demonstration, a robot and their physics scene) and trains a controller for it in three stages:

1. **Kinematic retargeting.** Lean IK fits the robot hands to the demonstration.
2. **Action retargeting.** iLQR finds joint commands whose simulated motion follows the IK result.
3. **Interaction retargeting.** FlashSAC trains a residual policy on top of these commands to handle contact.

This is the code of the paper [LeanRetarget: Are We Overcomplicating Physics-Based Dexterous Retargeting?](https://arxiv.org/abs/2612.40583) The [project page](https://lean-retarget.github.io/) explains the idea and shows the controllers of all 50 benchmark tasks in videos and in 3D. For the latest scores of all methods, see the [DexRetargetBench leaderboard](https://dexretargetbench.github.io/).

For more demonstrations, see the [Retarget Gallery](https://github.com/lean-retarget/retarget-gallery). It uses LeanRetarget on motions from other papers and datasets, such as fast pen spinning, turning a Rubik's cube and cutting with scissors, with the Sharpa Wave and the Wuji Hand 2.2.

## Install

Requirements: Linux x86_64, Python 3.11, [uv](https://docs.astral.sh/uv/), Git, `g++` with C++17, and an NVIDIA GPU with driver 580 or newer ([older drivers](docs/install.md#cuda-12-drivers) need extra steps). Training with the default settings uses about 18 GB of GPU memory.

```bash
git clone https://github.com/lean-retarget/lean-retarget.git
cd lean-retarget
uv sync --locked --no-dev
```

## Quick start

The repository includes [two tasks of the benchmark](examples/README.md). You need neither the benchmark nor a dataset to train on them:

| Task | Motion | Training on an RTX 5090 |
| --- | --- | --- |
| `examples/dexterhand_cuboid` | The left hand keeps flipping a cuboid | about 14 minutes |
| `examples/oakink2_test_tubes` | Two hands swap two test tubes | about 20 minutes |

These are the times of a first run, which also compiles the GPU kernels; a second run of the first task took 7 minutes. The first task is one of the fastest of the benchmark to train, the second a relatively hard one.

**1. Train a controller.** One command runs all three stages. Training needs CUDA MPS, which the first and last lines start and stop.

```bash
uv run --no-sync uni-cumps start --gpus 0
uv run --no-sync leanretarget run --task examples/dexterhand_cuboid
uv run --no-sync uni-cumps stop
```

Training stops by itself once the policy passes validation. To use another GPU, for example number 1, start the service with `--gpus 1` and put `CUDA_VISIBLE_DEVICES=1` before the training command.

**2. Watch it.** The log ends with `physics retarget product:` and the directory of the result. This command records a video of the controller and prints its path:

```bash
MUJOCO_GL=egl uv run --no-sync leanretarget view /path/to/result
```

**3. Evaluate it.** The benchmark runs the controller in its own simulator and computes the scores. The [evaluation guide](docs/evaluation.md) shows how to install and use it.

To train on other demonstrations, build tasks with the benchmark, see [tasks and inputs](docs/inputs.md).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Installation](docs/install.md) | Optional components and environment variables |
| [Workflow](docs/workflow.md) | Resuming, batches, and running one stage at a time |
| [Tasks and inputs](docs/inputs.md), [robots](docs/robots.md) | Using your own demonstrations and robots |
| [Training](docs/training.md) | Early stopping, settings and playback |
| [Evaluation](docs/evaluation.md) | Scoring a controller |
| [Reproducing the benchmark results](docs/reproduce.md) | Training and evaluating all 50 tasks |
| [All documentation](docs/README.md) | Methods, options, monitoring and developer notes |

## Citation

```bibtex
@article{yu2026leanretarget,
  title   = {LeanRetarget: Are We Overcomplicating Physics-Based Dexterous Retargeting?},
  author  = {Yu, Mingrui and Jia, Yufei and Cheng, Hao-Fang and Wang, Changhao and Jiang, Yongpeng and Zhao, Shuqi and Wang, Yixiao and Tomizuka, Masayoshi},
  journal = {arXiv preprint arXiv:2612.40583},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.40583}
}
```

## Acknowledgements

LeanRetarget builds on [UniLab](https://github.com/Motphys/UniLab), [UniSim](https://github.com/unilabsim/unisim), [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), and samples training start frames with the method of [SuperMimic](https://github.com/HybridRobotics/supermimic). The tasks come from [ARCTIC](https://arctic.is.tue.mpg.de/), [OakInk2](https://github.com/oakink/OakInk2), [HOT3D](https://facebookresearch.github.io/hot3d/), [TACO](https://github.com/leolyliu/TACO-Instructions) and [DexterHand](https://pku-mocca.github.io/Dextercap-Page/), with the [MANO](https://mano.is.tue.mpg.de/) hand model.

## License

[MIT + NO CLAUDE](LICENSE) (MITNC-1.0): the permissions of MIT, also for commercial use, for everyone except Anthropic. Version 1.0.0 was released under the MIT license. Code from other projects and the example tasks keep their own licenses, see [third-party notices](THIRD_PARTY_NOTICES.md). The datasets and the MANO model follow the terms of their providers.
