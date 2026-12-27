"""Hydra entry of the stages and viewers.

``python -m leanretarget.runtime.hydra_entry +stage=<name> key=value ...`` runs one command.
Users call it through ``leanretarget <command>``; the pipeline starts it in child processes.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
import threading
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from leanretarget.commands import run_command
from leanretarget.runtime.run_record import write_run_manifest

LOGGER = logging.getLogger("leanretarget")
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = REPOSITORY_ROOT / "conf"


@hydra.main(version_base="1.3", config_path=str(CONFIG_ROOT), config_name="base")
def main(config: DictConfig) -> None:
    """Execute ``config.command`` and record the run."""
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    try:
        result = run_command(config)
    except Exception as error:
        write_run_manifest(run_dir, config, result=None, error=error)
        raise
    write_run_manifest(run_dir, config, result=result)
    if result.status == "cancelled":
        LOGGER.info("cancelled: %s", result.name)
    elif result.status == "failed":
        LOGGER.error("failed: %s: %s", result.name, result.failure.message)
    else:
        LOGGER.info("completed: %s", result.name)
    for artifact in result.artifacts:
        LOGGER.info("artifact: %s", artifact)
    for key, value in sorted(result.metadata.items()):
        LOGGER.info("%s: %s", key, value)
    if result.status == "failed":
        raise SystemExit(1)


def exit_without_teardown() -> None:
    """End the process once the command has completed, skipping interpreter teardown.

    After a GPU stage, unloading the CUDA libraries takes about 1.5 s. Exit and log handlers
    still run. A profiler, a tracer or a running non-daemon thread keeps the ordinary exit.

    Returns:
        None.
    """
    if sys.getprofile() is not None or sys.gettrace() is not None:
        return
    others = [thread for thread in threading.enumerate() if thread is not threading.main_thread()]
    if any(not thread.daemon for thread in others):
        return
    atexit._run_exitfuncs()
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _serve_stages(status_fd: int) -> None:
    """Run consecutive stages in this process for the pipeline driver.

    Each line on stdin is the JSON argument list of one stage. Its exit code is written
    to ``status_fd`` when the stage ends, so stages share the interpreter start and the
    imports instead of paying them once each.

    Args:
        status_fd: Inherited descriptor that receives one exit code per line.

    Returns:
        None.
    """
    import json
    import traceback

    from hydra.core.global_hydra import GlobalHydra

    program = sys.argv[0]
    for line in sys.stdin:
        sys.argv = [program, *json.loads(line)]
        GlobalHydra.instance().clear()
        try:
            main()
            code = 0
        except SystemExit as exit_request:
            code = exit_request.code if isinstance(exit_request.code, int) else 1
        except BaseException:
            traceback.print_exc()
            code = 1
        sys.stdout.flush()
        sys.stderr.flush()
        os.write(status_fd, f"{code}\n".encode())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve-stages":
        _serve_stages(int(sys.argv[2]))
    else:
        main()
    exit_without_teardown()
