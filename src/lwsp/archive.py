"""Unpacking archives that may come from anywhere."""

from __future__ import annotations

import tarfile
from pathlib import Path


def extract_tar(archive: Path, folder: Path) -> None:
    """Extract a tar file, refusing links and anything that would land outside `folder`."""
    root = folder.resolve()
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Refusing to extract non-regular tar entry: {member.name!r}")
            if not (root / member.name).resolve().is_relative_to(root):
                raise ValueError(f"Refusing to extract path outside destination: {member.name!r}")
        tar.extractall(path=folder, members=members, filter="data")
