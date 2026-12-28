<div align="center">

# LeanRetarget

**从人手与物体交互的示范，到灵巧机器人手的控制器。**

[![Project Page](https://img.shields.io/badge/project-page-285780)](https://lean-retarget.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.40583-b31b1b)](https://arxiv.org/abs/2612.40583)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](pyproject.toml)
[![DexRetargetBench](https://img.shields.io/badge/benchmark-DexRetargetBench-2EA44F)](https://dexretargetbench.github.io/)
[![Retarget Gallery](https://img.shields.io/badge/gallery-Retarget_Gallery-285780)](https://github.com/lean-retarget/retarget-gallery)

[English](README.md) | 简体中文

</div>

<a href="https://lean-retarget.github.io/#video"><img src="https://lean-retarget.github.io/assets/media/teaser.jpg" alt="一套方法，50 个任务：LeanRetarget 控制机器人手完成 DexRetargetBench 的全部 50 个任务，每格一个任务。"></a>

<p align="center"><sub>基准全部 50 个任务的控制器，均在仿真中运行。<a href="https://lean-retarget.github.io/#video">观看视频</a></sub></p>

LeanRetarget 读入 [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench) 的一个 task（一段人类示范、一个机器人，以及二者组成的物理场景），分三个阶段为它训练控制器：

1. **运动学重定向**：Lean IK 让机器人手贴合示范。
2. **动作重定向**：iLQR 求出关节指令，使仿真中的运动跟上 IK 结果。
3. **交互重定向**：FlashSAC 在这些指令之上训练残差策略，处理接触。

本仓库是论文 [LeanRetarget: Are We Overcomplicating Physics-Based Dexterous Retargeting?](https://arxiv.org/abs/2612.40583) 的代码。[项目主页](https://lean-retarget.github.io/)介绍了方法的思路，并以视频和 3D 展示基准全部 50 个任务的控制器。各方法的最新分数见 [DexRetargetBench 排行榜](https://dexretargetbench.github.io/)。

更多示范见 [Retarget Gallery](https://github.com/lean-retarget/retarget-gallery)：用 LeanRetarget 重定向其他论文和数据集中的动作，例如快速转笔、转魔方和用剪刀裁剪，机器手有 Sharpa Wave 和 Wuji Hand 2.2。

## 安装

需要 Linux x86_64、Python 3.11、[uv](https://docs.astral.sh/uv/)、Git、支持 C++17 的 `g++`，以及驱动版本不低于 580 的 NVIDIA GPU（[更旧的驱动](docs/install.md#cuda-12-drivers)需要额外步骤）。默认设置训练约占用 18 GB 显存。

```bash
git clone https://github.com/lean-retarget/lean-retarget.git
cd lean-retarget
uv sync --locked --no-dev
```

## 快速开始

仓库自带[基准中的两个 task](examples/README.md)，用它们训练不需要安装基准，也不需要下载数据集：

| Task | 动作 | 在 RTX 5090 上的训练时间 |
| --- | --- | --- |
| `examples/dexterhand_cuboid` | 左手持续翻转一个长方体 | 约 14 分钟 |
| `examples/oakink2_test_tubes` | 两只手交换手中的试管 | 约 20 分钟 |

以上是首次运行的时间，包括编译 GPU kernel；前一个 task 第二次运行只用了 7 分钟。前一个是基准中训练最快的 task 之一，后一个相对较难。

**1. 训练控制器。** 一条命令完成三个阶段。训练需要 CUDA MPS，由首尾两行启动和停止。

```bash
uv run --no-sync uni-cumps start --gpus 0
uv run --no-sync leanretarget run --task examples/dexterhand_cuboid
uv run --no-sync uni-cumps stop
```

策略通过验证后训练自动停止。要换用别的 GPU（例如 1 号），启动服务时用 `--gpus 1`，并在训练命令前加 `CUDA_VISIBLE_DEVICES=1`。

**2. 查看效果。** 日志末尾的 `physics retarget product:` 后面是结果目录。下面的命令把控制器的运行过程录成视频，并打印视频路径：

```bash
MUJOCO_GL=egl uv run --no-sync leanretarget view /path/to/result
```

**3. 评估。** 基准在自己的仿真器里运行控制器并计算分数，安装和使用方法见[评估指南](docs/evaluation.md)。

要用其他示范训练，需先用基准构建 task，见[任务与输入](docs/inputs.md)。

## 文档

文档为英文。

| 文档 | 内容 |
| --- | --- |
| [安装](docs/install.md) | 可选组件与环境变量 |
| [流程](docs/workflow.md) | 恢复中断、批量运行、逐阶段运行 |
| [任务与输入](docs/inputs.md)、[机器人](docs/robots.md) | 使用自己的示范和机器人 |
| [训练](docs/training.md) | 早停、设置与回放 |
| [评估](docs/evaluation.md) | 为控制器打分 |
| [复现基准结果](docs/reproduce.md) | 训练并评估全部 50 个任务 |
| [全部文档](docs/README.md) | 方法、选项、监控与开发说明 |

## 引用

```bibtex
@article{yu2026leanretarget,
  title   = {LeanRetarget: Are We Overcomplicating Physics-Based Dexterous Retargeting?},
  author  = {Yu, Mingrui and Jia, Yufei and Cheng, Hao-Fang and Wang, Changhao and Jiang, Yongpeng and Zhao, Shuqi and Wang, Yixiao and Tomizuka, Masayoshi},
  journal = {arXiv preprint arXiv:2612.40583},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.40583}
}
```

## 致谢

LeanRetarget 建立在 [UniLab](https://github.com/Motphys/UniLab)、[UniSim](https://github.com/unilabsim/unisim)、[MuJoCo](https://github.com/google-deepmind/mujoco) 和 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 之上，训练起始帧的采样采用 [SuperMimic](https://github.com/HybridRobotics/supermimic) 的方法。任务取自 [ARCTIC](https://arctic.is.tue.mpg.de/)、[OakInk2](https://github.com/oakink/OakInk2)、[HOT3D](https://facebookresearch.github.io/hot3d/)、[TACO](https://github.com/leolyliu/TACO-Instructions) 和 [DexterHand](https://pku-mocca.github.io/Dextercap-Page/)，并使用 [MANO](https://mano.is.tue.mpg.de/) 手模型。

## 许可证

[MIT + NO CLAUDE](LICENSE)（MITNC-1.0）：除 Anthropic 外，所有人都享有 MIT 的许可，包括商业用途。1.0.0 版以 MIT 许可发布。其中来自其他项目的代码和示例 task 保留各自的许可证，见[第三方声明](THIRD_PARTY_NOTICES.md)。数据集和 MANO 模型遵循其提供方的条款。
