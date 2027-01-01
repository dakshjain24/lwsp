"""The `lwsp` command. Each module adds its commands to `app`."""

from __future__ import annotations

from lwsp.cli.options import app

# `lwsp --help` lists commands in the order these are imported.
# isort: off
from lwsp.cli import launch  # noqa: F401
from lwsp.cli import sessions  # noqa: F401
from lwsp.cli import checkpoints  # noqa: F401
from lwsp.cli import serve  # noqa: F401
# isort: on


def main() -> None:
    app()


__all__ = ["app", "main"]
