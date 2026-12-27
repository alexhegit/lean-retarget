# CUDA MPS

FlashSAC uses two processes on one GPU: one simulates, the other learns. Without help, the GPU keeps switching between them. NVIDIA MPS lets both run at the same time.

**Turn it on for every training.** Training also runs without it and reports no error, so check that it is active: `leanretarget` prints `CUDA MPS via uni-cumps daemon`, and `nvidia-smi` shows the training processes with type `M+C`.

MPS changes the speed, not the results. In one measurement (4096 environments, RTX 4090 48G), an iteration took 246 ms instead of 285 ms, and 6,000 iterations about 24.5 instead of 28.5 minutes.

## Use

`uni-cumps` is installed with LeanRetarget and needs no root access.

```bash
uv run --no-sync uni-cumps start --gpus 0
MUJOCO_GL=egl uv run --no-sync leanretarget rl_train --input /path/to/action-artifact
uv run --no-sync uni-cumps stop    # after the training has ended
```

`leanretarget rl_train` and `leanretarget run` find the service by themselves.

## Several GPUs

Start one service per GPU and give each a name:

```bash
uv run --no-sync uni-cumps start --gpus 1 --name train-gpu1
CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl uv run --no-sync leanretarget rl_train --input /path/to/action-artifact
uv run --no-sync uni-cumps stop --name train-gpu1
```

The training then sees only that GPU, as `cuda:0`. With several services running, always choose one with `CUDA_VISIBLE_DEVICES`. `leanretarget run` works the same way and uses that GPU for all stages.

## Problems

| Problem | Solution |
| --- | --- |
| `Permission denied` on a shared machine | Another user owns `/tmp/uni-cumps`. Use your own directories, see below |
| You want to train without MPS once, to compare or to find a problem | `leanretarget rl_train --no-mps` |
| A service does not appear in `uni-cumps status` and cannot be stopped | `echo quit \| CUDA_MPS_PIPE_DIRECTORY=/tmp/uni-cumps/<name>/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/uni-cumps/<name>/log nvidia-cuda-mps-control` |
| `uni-cumps` does not see all GPUs | Run it in a shell where `CUDA_VISIBLE_DEVICES` is not set |

```bash
mkdir -p -m 700 /tmp/$USER-mps/gpu1/{pipe,log}
uv run --no-sync uni-cumps start --gpus 1 --name train-gpu1 \
  --pipe-dir /tmp/$USER-mps/gpu1/pipe --log-dir /tmp/$USER-mps/gpu1/log
```

If you started an MPS daemon yourself and `CUDA_MPS_PIPE_DIRECTORY` is set, `leanretarget rl_train` uses it as it is.
