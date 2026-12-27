"""Keep TRACKING's learner, simulator and video renderer on the selected GPU."""

from __future__ import annotations

import ctypes
import os


def configure_process_device(sim_backend: str, device: str) -> None:
    """Bind Torch before simulator setup, including the CPU MuJoCo backend.

    Inductor's CUDA Graph recording calls synchronize() without a device;
    explicit tensor devices alone do not keep that call off the default GPU.
    """
    from unilab.base.process_device import configure_backend_process_device

    if device.split(":", 1)[0] == "cuda":
        import torch

        torch.cuda.set_device(device)
    configure_backend_process_device(sim_backend, device)


def configure_egl_device(device: str) -> None:
    """Resolve the learner's CUDA ordinal in EGL's independent device list.

    EGL_NV_device_cuda reports CUDA ordinals in this process's visibility
    namespace, including CUDA_VISIBLE_DEVICES remapping. EGL list positions
    need not match those ordinals. Set the MuJoCo selector before UniSim's
    renderer import and let its spawned render workers inherit it.
    """
    if os.environ.get("MUJOCO_GL", "").strip().lower() != "egl":
        return

    import torch

    selected = torch.device(device)
    if selected.type != "cuda":
        return
    cuda_index = selected.index if selected.index is not None else torch.cuda.current_device()

    from mujoco.egl import egl_ext as egl

    address = egl.eglGetProcAddress("eglQueryDeviceAttribEXT")
    if not address:
        raise RuntimeError("EGL device queries are unavailable; cannot select the training GPU")
    query_attribute = ctypes.CFUNCTYPE(
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)
    )(address)
    for egl_index, egl_device in enumerate(egl.eglQueryDevicesEXT()):
        ordinal = ctypes.c_ssize_t(-1)
        # EGL_CUDA_DEVICE_NV from EGL_NV_device_cuda.
        if not query_attribute(egl_device, 0x323A, ctypes.byref(ordinal)):
            # Non-CUDA devices and GPUs hidden by CUDA_VISIBLE_DEVICES do not
            # expose this attribute. Clear their EGL error before rendering.
            egl.eglGetError()
            continue
        if ordinal.value == cuda_index:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_index)
            return
    raise RuntimeError(f"No EGL device matches the selected CUDA device {device!r}")
