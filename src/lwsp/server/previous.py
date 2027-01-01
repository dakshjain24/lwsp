"""Stop the server left by an earlier run of the setup script, and nothing else."""

from __future__ import annotations

import sys
from pathlib import Path

import psutil


def is_runner(args: list[str], work_dir: str, port: int) -> bool:
    """Whether a command line is an lwsp server for this folder and port."""
    from lwsp.settings import ServerConfig

    if args[1:4] != ["-m", "lwsp.server.runner", "--config"] or len(args) < 5:
        return False
    try:
        config = ServerConfig.model_validate_json(args[4])
    except ValueError:
        return False
    return config.work_dir == work_dir and config.port == port


def stop_previous(pidfile: Path, work_dir: str, port: int) -> None:
    try:
        pid = int(pidfile.read_text())
    except (OSError, ValueError):
        return  # no earlier run, or an incomplete record of one
    if pid <= 0:
        return
    try:
        old = psutil.Process(pid)
        if is_runner(old.cmdline(), work_dir, port):
            old.terminate()
            try:
                old.wait(timeout=30)
            except psutil.TimeoutExpired:
                old.kill()
                old.wait(timeout=10)
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        pass
    except (psutil.AccessDenied, psutil.TimeoutExpired, OSError) as exc:
        sys.exit(f"Cannot verify or stop prior runner PID {pid} on port {port}: {exc}")


if __name__ == "__main__":
    stop_previous(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
