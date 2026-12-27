"""Compile and load the C++ kernels once per source, flags, linked libraries and host CPU."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import mujoco
import scipy


def _host_cpu():
    """-march=native binaries are valid only on the CPU model that built them."""
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return platform.processor()
    keys = ("model name", "flags")
    return "\n".join(next((x for x in lines if x.startswith(k)), "") for k in keys)


def _file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return f"{path}:{stat.st_size}:{stat.st_mtime_ns}"


class NativeLibrary:
    """ctypes function table of ``derivatives.cpp``.

    Build through :meth:`build`, which caches the shared object under
    ``$LEANRETARGET_NATIVE_CACHE`` or ``~/.cache/leanretarget/action_native``.
    Concurrent builders write private temporary files and atomically publish
    identical outputs.
    """

    def __init__(self, path: str):
        self.path = path
        library = ctypes.CDLL(path)
        p = ctypes.c_void_p
        self.feedback_rollout = library.feedback_rollout
        self.feedback_rollout.argtypes = [
            p,  # model
            p,  # data
            ctypes.c_int,  # count
            p,  # steps
            p,  # controls
            p,  # nominal
            p,  # feedforward
            p,  # feedback
            ctypes.c_int,  # groups
            p,  # sizes
            p,  # zi
            p,  # ui
            p,  # sx
            p,  # su
            p,  # ranges
            ctypes.c_double,  # alpha
            p,  # previous
            p,  # states
            p,  # actions
            p,  # warm
            ctypes.c_int,  # capture_groups
            p,  # capture_sizes
            p,  # capture_indices
            p,  # dynamics
            p,  # ctrl_columns
            ctypes.c_int,  # servos
            p,  # servo_joints
            p,  # servo_gains
        ]
        self.feedback_rollout.restype = ctypes.c_int
        self.inverse_seed_batch = library.inverse_seed_batch
        self.inverse_seed_batch.argtypes = [p, p, ctypes.c_int, p, p, p, p, ctypes.c_int, p, p]
        self.inverse_seed_batch.restype = None
        self.captured_batch = library.captured_batch
        self.captured_batch.argtypes = [
            p,
            ctypes.c_int,
            p,
            p,
            p,
            p,
            ctypes.c_int,
            p,
            p,
            p,
            p,  # dof coefficients
        ]
        self.captured_batch.restype = ctypes.c_int
        self.compact_riccati = library.compact_riccati
        self.compact_riccati.argtypes = [ctypes.c_int] * 3 + [p] * 9 + [ctypes.c_double] + [p] * 3
        self.compact_riccati.restype = ctypes.c_int

    @classmethod
    def build(cls) -> NativeLibrary:
        """Compile once per source, flags, linked libraries and host CPU; reuse afterwards."""
        root = Path(mujoco.__file__).parent
        source = Path(__file__).with_name("derivatives.cpp")
        shared = next(root.glob("libmujoco.so.*"))
        blas = next((Path(scipy.__file__).parent.parent / "scipy.libs").glob("*openblas*.so"))
        compiler = shutil.which("g++")
        if compiler is None:
            raise RuntimeError("native action solver requires g++")
        flags = [
            "-O3",
            "-march=native",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-I" + str(root / "include"),
            "-Wl,-rpath," + str(root),
            "-Wl,-rpath," + str(blas.parent),
        ]
        digest = hashlib.sha256()
        for part in (
            source.read_bytes(),
            *map(str.encode, flags),
            mujoco.__version__.encode(),
            *(_file_identity(path).encode() for path in (shared, blas, compiler)),
            platform.machine().encode(),
            _host_cpu().encode(),
        ):
            digest.update(len(part).to_bytes(8, "little") + part)
        directory = os.environ.get("LEANRETARGET_NATIVE_CACHE") or (
            Path.home() / ".cache/leanretarget/action_native"
        )
        directory = Path(directory)
        library = directory / f"action_derivatives-{digest.hexdigest()[:16]}.so"
        if library.is_file():
            return cls(str(library))
        directory.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".build-", suffix=".so", dir=directory)
        os.close(handle)
        try:
            subprocess.run(
                [compiler, *flags[:5], str(source), flags[5], str(shared), str(blas), *flags[6:]]
                + ["-o", temporary],
                check=True,
            )
            os.replace(temporary, library)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return cls(str(library))
