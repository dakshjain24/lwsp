"""Reading `index.json`, the list of saved versions. Needs only the standard library."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

RELOCATE = "__relocate__"  # stands in for `model_dir` while a saved session moves to another machine


def load_repo_manifest(repo_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    """Find and parse `index.json` in a downloaded session. Returns the folder that holds it, and its contents."""
    root = Path(repo_dir).resolve()
    for path in (root / "index.json", root / "ckpts" / "index.json"):
        if path.is_file():
            return path.parent, json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"No lwsp checkpoint manifest (index.json) found under {root}")


def resolve_ref(ref: str, *, active_id: int, tags: Mapping[str, int], ids: Collection[int]) -> int:
    """Turn `current`, a tag, `#3` or `3` into a checkpoint ID."""
    ref = ref.strip()
    if ref == "current":
        return active_id
    if ref in tags:
        return tags[ref]
    number = ref.removeprefix("#")
    if number.isdigit() and int(number) in ids:
        return int(number)
    raise KeyError(f"Unknown checkpoint ref: {ref!r} (available tags={list(tags)}, max=#{max(ids, default=0)})")


def resolve_manifest_ref(manifest: dict[str, Any], ref: str) -> int:
    return resolve_ref(
        ref,
        active_id=int(manifest.get("active_id", 0)),
        tags={k: int(v) for k, v in manifest.get("tags", {"base": 0}).items()},
        ids={int(k) for k in manifest.get("checkpoints", {})},
    )


def validate_tag_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or cleaned.startswith("#") or cleaned in ("current", "base") or any(c.isspace() for c in cleaned):
        raise ValueError(f"Invalid tag name: {name!r}")
    return cleaned
