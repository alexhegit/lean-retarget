"""Bind the processes of a training to a running ``uni-cumps`` CUDA MPS daemon."""

from __future__ import annotations

import sys
from collections.abc import Mapping

from unilab.training.cuda_mps_cli import (
    daemon_process_is_live,
    environment_for_daemon,
    list_daemon_records,
)
from unilab.training.cuda_process_sharing import (
    canonicalize_gpu_uuid,
    resolve_mps_visibility_entries,
)


def mps_binding(env: Mapping[str, str]) -> dict[str, str]:
    """Select the live ``uni-cumps`` daemon that covers the training GPU.

    An explicit ``CUDA_MPS_PIPE_DIRECTORY`` is left alone. Otherwise the first
    ``CUDA_VISIBLE_DEVICES`` entry selects the daemon, and an unset mask takes
    the sole live daemon of this user. No matching daemon yields an empty
    binding and a notice, so training proceeds without MPS.

    Args:
        env: Launcher environment.

    Returns:
        Environment variables that route CUDA contexts through the daemon.

    Raises:
        SystemExit: Several live daemons match the selection.
    """
    if env.get("CUDA_MPS_PIPE_DIRECTORY"):
        return {}
    daemons = [daemon for daemon in list_daemon_records() if daemon_process_is_live(daemon)]
    mask = [entry.strip() for entry in env.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    mask = [entry for entry in mask if entry and entry != "all"]
    if daemons and mask:
        try:
            gpu = canonicalize_gpu_uuid(resolve_mps_visibility_entries(mask[:1])[0])
        except ValueError as error:
            raise SystemExit(str(error)) from error
        daemons = [
            daemon
            for daemon in daemons
            if any(canonicalize_gpu_uuid(uuid) == gpu for uuid in daemon.gpu_uuids)
        ]
    if not daemons:
        print(
            "leanretarget: no live uni-cumps daemon for this GPU; running without CUDA MPS. "
            "`uv run uni-cumps start` enables it.",
            file=sys.stderr,
        )
        return {}
    if len(daemons) > 1:
        names = ", ".join(daemon.name for daemon in daemons)
        raise SystemExit(
            f"several live uni-cumps daemons match ({names}); select the training GPU "
            "with CUDA_VISIBLE_DEVICES=<index or UUID>, or set CUDA_MPS_PIPE_DIRECTORY."
        )
    print(f"leanretarget: CUDA MPS via uni-cumps daemon '{daemons[0].name}'", file=sys.stderr)
    return environment_for_daemon(daemons[0])
