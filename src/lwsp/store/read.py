"""Reading one tensor of one version, without loading the whole model or waking the GPU."""

from __future__ import annotations

from pathlib import Path

import torch

from lwsp.store.apply import native_tensor, real_weights
from lwsp.store.base_model import LazyIndex, verify_base_model
from lwsp.store.format import DeltaEntry, decode_patch_file, from_entry
from lwsp.types import LowRank, RawOverride, RowSparse


def read_single_tensor(
    model_dir: str | Path, name: str, *, ckpt_file: str | Path | None = None, real: bool = False
) -> torch.Tensor:
    """One parameter of the version in `ckpt_file`, or of the base model without one.

    With `real=True`, FP8 weights are unpacked to FP32 instead of returned as stored.
    """
    index = LazyIndex(model_dir)
    if not index.has_param(name):
        raise KeyError(f"Unknown model parameter: {name!r}")
    entries: dict[str, DeltaEntry] = {}
    if ckpt_file is not None:
        needed = set(index.parameters[name].names)
        verify_base_model(index, ckpt_file, names=needed)
        entries = decode_patch_file(ckpt_file, needed)
    return real_weights(index, entries, name) if real else native_tensor(index, entries, name)


def read_single_entry(
    model_dir: str | Path, name: str, *, ckpt_file: str | Path | None = None
) -> LowRank | RowSparse | RawOverride | torch.Tensor | None:
    """The saved change to `name`, exactly as stored, or None if this version doesn't change it."""
    if not LazyIndex(model_dir).has_param(name):
        raise KeyError(f"Unknown model parameter: {name!r}")
    entry = decode_patch_file(ckpt_file, [name]).get(name) if ckpt_file is not None else None
    return from_entry(entry) if entry is not None else None


def read_single_delta(
    model_dir: str | Path, name: str, *, ref_ckpt_file: str | Path | None = None, vs_ckpt_file: str | Path | None = None
) -> torch.Tensor:
    """What really changed in one parameter between two versions, after rounding, in FP32."""
    new = read_single_tensor(model_dir, name, ckpt_file=ref_ckpt_file, real=True).to(torch.float32)
    if ref_ckpt_file == vs_ckpt_file:
        return torch.zeros_like(new)
    return new - read_single_tensor(model_dir, name, ckpt_file=vs_ckpt_file, real=True).to(torch.float32)
