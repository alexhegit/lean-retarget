# Installation

You need Linux x86_64, Python 3.11, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), `g++` with C++17, an NVIDIA GPU with driver 580 or newer (for older ones, see [CUDA 12 drivers](#cuda-12-drivers)), and an EGL runtime for rendering videos without a display.

```bash
git clone https://github.com/lean-retarget/lean-retarget.git
cd lean-retarget
uv sync --locked --no-dev
```

This creates `.venv` with everything that the default methods need, including the CUDA build of PyTorch, so expect a large download. Afterwards, run commands with `uv run --no-sync`.

The repository includes two [example tasks](../examples/README.md). For other tasks and for the evaluation you need [h2r-bench](https://github.com/DexRetargetBench/h2r-bench), which has [its own environment](evaluation.md#installing-the-benchmark). LeanRetarget itself installs only the small reader package `h2r-io` from it.

## Setting the task once

Commands that run a single stage take the task from the environment. Copy the template and load it in every new terminal. It uses the first example task; for another one, change `LEANRETARGET_H2R_TASK`:

```bash
test -e .env || cp .env.example .env
set -a; source .env; set +a
test -r "$LEANRETARGET_H2R_TASK/task.json" && echo "task found"
```

The tasks of a suite share files, so keep the directory structure of the suite.

## Optional components

The default workflow needs none of these.

| For | Install |
| --- | --- |
| [Contact rewards](inputs.md#human-contact) | chumpy (below), and the licensed MANO models in `LEANRETARGET_MANO_ASSETS_ROOT` |
| The MANO viewer | chumpy and manotorch (below), and the MANO models |
| A dependency that fails to import `torchvision` | torchvision (below) |

A later `uv sync` removes these packages again, unless you add `--inexact`.

```bash
# chumpy
uv pip install --python .venv/bin/python pip==24.3.1 wheel==0.45.1
uv pip install --python .venv/bin/python --no-build-isolation --no-deps \
  'chumpy @ git+https://github.com/mattloper/chumpy@9b045ff5d6588a24a0bab52c83f032e2ba433e17'

# manotorch, after chumpy
uv pip install --python .venv/bin/python --no-build-isolation --no-deps \
  'manotorch @ git+https://github.com/lixiny/manotorch@a2a70c591f91551078b7bb2af9b5d9f275b626e0' \
  deprecation==2.1.0 opencv-python-headless==4.14.0.94

# torchvision
uv --no-config pip install --python .venv/bin/python --no-deps \
  --index https://download.pytorch.org/whl/cu128 torchvision==0.24.0+cu128
```

## CUDA 12 drivers

The Warp package that `uv sync` installs needs CUDA 13, so it does not find the GPU with a driver older than 580. If you cannot update the driver, replace Warp by its build for CUDA 12. Repeat this after every `uv sync`:

```bash
uv pip install --python .venv/bin/python --no-deps \
  'https://github.com/NVIDIA/warp/releases/download/v1.20.1/warp_lang-1.20.1+cu12-py3-none-manylinux_2_28_x86_64.whl'
```

If `nvidia-smi` shows a CUDA version below 12.8, training then still ends with a segmentation fault. It needs the CUDA 12.8 driver libraries, which can be used without installing them (on Debian and Ubuntu):

```bash
curl -fL -o /tmp/cuda-compat.deb \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-compat-12-8_570.211.01-0ubuntu1_amd64.deb
dpkg-deb -x /tmp/cuda-compat.deb .venv/cuda-compat
export LD_LIBRARY_PATH="$PWD/.venv/cuda-compat/usr/local/cuda-12.8/compat"    # in every new terminal
```

To check, this must list `cuda:0`:

```bash
uv run --no-sync python -c 'import warp as wp; print(wp.get_cuda_devices())'
```

We use both steps with driver 560 (CUDA 12.6). NVIDIA supports these libraries only for [certain GPUs and drivers](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html), and driver 560 is not one of them. Other combinations are untested.

## Without direct access to GitHub

`h2r-io` is installed from the h2r-bench repository. To use a local checkout that has the tag `h2r-io-v0.2.0` instead (Git 2.31 or later):

```bash
GIT_CONFIG_COUNT=1 \
GIT_CONFIG_KEY_0="url.file://$(realpath ../h2r-bench).insteadOf" \
GIT_CONFIG_VALUE_0=https://github.com/DexRetargetBench/h2r-bench.git \
uv sync --locked --no-dev
```
