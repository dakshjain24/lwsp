"""The `lwsp-delta/v1` file format: a safetensors file that stores only what changed.

Each changed tensor is stored in one of four ways, told apart by the end of its key:

    name                      dense       added to the weight
    name::rows, name::delta   row_sparse  added to some rows
    name::U, name::V          low_rank    U @ V.T, added to the weight
    name::raw                 raw         replaces the stored tensor
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lwsp.errors import InvalidEditError
from lwsp.types import DELTA_FORMAT_VERSION, LowRank, RawOverride, RowSparse

ROWS, DELTA, U, V, RAW = "::rows", "::delta", "::U", "::V", "::raw"
_SUFFIXES = (ROWS, DELTA, U, V, RAW)


@dataclass
class DeltaEntry:
    """The saved change to one parameter, relative to the base model."""

    kind: str  # "dense" | "row_sparse" | "low_rank" | "raw"
    tensor: torch.Tensor | None = None  # dense (fp32) or raw (native)
    rows: torch.Tensor | None = None  # int64[k]
    row_delta: torch.Tensor | None = None  # fp32[k, d]
    U: torch.Tensor | None = None  # fp32[m, r]
    V: torch.Tensor | None = None  # fp32[n, r]

    def tensors(self) -> dict[str, torch.Tensor]:
        """What is stored for this change, by key suffix."""
        parts = {
            "dense": {"": self.tensor},
            "row_sparse": {ROWS: self.rows, DELTA: self.row_delta},
            "low_rank": {U: self.U, V: self.V},
            "raw": {RAW: self.tensor},
        }[self.kind]
        return {suffix: t for suffix, t in parts.items() if t is not None}

    def values(self) -> list[torch.Tensor]:
        return [t for suffix, t in self.tensors().items() if suffix != ROWS]


def _to_tensor(val: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.detach().cpu()
    elif isinstance(val, np.ndarray):
        t = torch.from_numpy(val)
    else:
        t = torch.as_tensor(val)
    return t.to(dtype or t.dtype).contiguous()


def to_entry(name: str, val: Any) -> DeltaEntry:
    """Check one value of an edit, such as `lwsp.low_rank(U, V)`, and convert it."""
    if name.endswith(_SUFFIXES):
        raise ValueError(f"Parameter name {name!r} uses a reserved lwsp-delta suffix")
    if isinstance(val, RawOverride):
        return DeltaEntry(kind="raw", tensor=_to_tensor(val.tensor))
    if isinstance(val, RowSparse):
        rows = _to_tensor(val.rows, torch.int64).reshape(-1)
        delta = _to_tensor(val.delta, torch.float32)
        if delta.ndim == 1 and rows.numel() == 1:
            delta = delta.unsqueeze(0)
        if delta.ndim != 2 or delta.shape[0] != rows.numel():
            raise ValueError(f"RowSparse shape mismatch for {name!r}: rows={tuple(rows.shape)}, delta={tuple(delta.shape)}")
        entry = DeltaEntry(kind="row_sparse", rows=rows, row_delta=delta)
    elif isinstance(val, LowRank):
        u, v = _to_tensor(val.U, torch.float32), _to_tensor(val.V, torch.float32)
        if u.ndim != 2 or v.ndim != 2 or u.shape[1] != v.shape[1]:
            raise ValueError(f"LowRank shape mismatch for {name!r}: U={tuple(u.shape)}, V={tuple(v.shape)}")
        entry = DeltaEntry(kind="low_rank", U=u, V=v)
    else:
        entry = DeltaEntry(kind="dense", tensor=_to_tensor(val, torch.float32))
    if not all(torch.isfinite(t).all() for t in entry.values()):
        raise ValueError(f"Non-finite values in the {entry.kind} edit to {name!r}")
    return entry


def from_entry(entry: DeltaEntry) -> LowRank | RowSparse | RawOverride | torch.Tensor:
    """The opposite of `to_entry`: the value a user would pass to `lwsp.edit`."""
    if entry.kind == "raw":
        return RawOverride(tensor=entry.tensor)
    if entry.kind == "row_sparse":
        return RowSparse(rows=entry.rows, delta=entry.row_delta)
    if entry.kind == "low_rank":
        return LowRank(U=entry.U, V=entry.V)
    assert entry.tensor is not None
    return entry.tensor


def write_entries(entries: dict[str, DeltaEntry], out_path: str | Path, metadata: dict[str, str]) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tensors = {name + suffix: t.contiguous() for name, e in entries.items() for suffix, t in e.tensors().items()}
    tmp = out.with_name(f".{out.name}.{uuid.uuid4().hex}.tmp")
    try:
        save_file(tensors, str(tmp), metadata=metadata)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def encode_patch_to_file(deltas: dict[str, Any], out_path: str | Path, *, metadata: dict[str, str] | None = None) -> Path:
    """Write an edit, `{name: tensor | rows(...) | low_rank(...) | raw(...)}`, to a file."""
    entries = {name: to_entry(name, val) for name, val in deltas.items()}
    return write_entries(entries, out_path, {"format": DELTA_FORMAT_VERSION, **(metadata or {})})


def decode_patch_file(path: str | Path, names: Iterable[str] | None = None) -> dict[str, DeltaEntry]:
    """Read the saved changes in a file: all of them, or only those to `names`."""
    entries: dict[str, DeltaEntry] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())

        def pair(name: str, first: str, second: str) -> list[torch.Tensor]:
            if name + second not in keys:
                raise ValueError(f"Missing {name + second!r} matching {name + first!r}")
            return [f.get_tensor(name + first), f.get_tensor(name + second)]

        # `::delta` and `::V` are read together with their partners.
        found = {k.removesuffix(RAW).removesuffix(ROWS).removesuffix(U) for k in keys if not k.endswith((DELTA, V))}
        for name in sorted(found if names is None else found & set(names)):
            if name + RAW in keys:
                entries[name] = DeltaEntry(kind="raw", tensor=f.get_tensor(name + RAW))
            elif name + ROWS in keys:
                rows, delta = pair(name, ROWS, DELTA)
                entries[name] = DeltaEntry(kind="row_sparse", rows=rows.to(torch.int64), row_delta=delta.to(torch.float32))
            elif name + U in keys:
                u, v = pair(name, U, V)
                entries[name] = DeltaEntry(kind="low_rank", U=u.to(torch.float32), V=v.to(torch.float32))
            else:
                entries[name] = DeltaEntry(kind="dense", tensor=f.get_tensor(name).to(torch.float32))
    return entries


def read_patch_metadata(path: str | Path) -> dict[str, str]:
    """Read a file's metadata without loading any tensors."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def scale_entry(entry: DeltaEntry, scale: float, name: str) -> DeltaEntry:
    if scale == 1.0:
        return entry
    if entry.kind == "raw":
        raise InvalidEditError(f"Cannot scale raw native override on {name!r}")
    if entry.kind == "low_rank":
        assert entry.U is not None
        return DeltaEntry(kind="low_rank", U=entry.U * scale, V=entry.V)
    if entry.kind == "row_sparse":
        assert entry.row_delta is not None
        return DeltaEntry(kind="row_sparse", rows=entry.rows, row_delta=entry.row_delta * scale)
    assert entry.tensor is not None
    return DeltaEntry(kind="dense", tensor=entry.tensor * scale)
