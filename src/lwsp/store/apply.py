"""Working out a model's weights after saved edits, in the model's own number format."""

from __future__ import annotations

import torch

from lwsp.store.base_model import BaseModelIndex
from lwsp.store.codecs import codec_for
from lwsp.store.codecs import entry_to_dense as to_dense
from lwsp.store.format import DeltaEntry


def validate_entries(
    base_index: BaseModelIndex,
    entries: dict[str, DeltaEntry],
    parent: dict[str, DeltaEntry] | None = None,
) -> None:
    seen = set()
    for name, entry in entries.items():
        spec = base_index.parameters[name]
        codec = codec_for(base_index, name)
        codec.validate(name, entry, base_index.parameters.edit_shape(name, entry))
        if spec.name not in seen:
            codec.validate_group(spec, entries, parent or {})
            seen.add(spec.name)


def _merge_row_sparse(a: DeltaEntry, b: DeltaEntry) -> DeltaEntry:
    assert a.rows is not None and a.row_delta is not None
    assert b.rows is not None and b.row_delta is not None
    all_rows = torch.cat([a.rows, b.rows], dim=0)
    all_deltas = torch.cat([a.row_delta, b.row_delta], dim=0)
    uniq_rows, inv = torch.unique(all_rows, sorted=True, return_inverse=True)
    merged = torch.zeros((uniq_rows.numel(), all_deltas.shape[1]), dtype=torch.float32)
    merged.index_add_(0, inv, all_deltas)
    # Drop rows whose accumulated delta cancelled back to exact zero
    nz_mask = merged.abs().amax(dim=1) > 0
    if not nz_mask.any():
        return DeltaEntry(kind="row_sparse", rows=uniq_rows[:0], row_delta=merged[:0])
    return DeltaEntry(kind="row_sparse", rows=uniq_rows[nz_mask], row_delta=merged[nz_mask])


def merge_entries(prev: DeltaEntry | None, incoming: DeltaEntry, shape: list[int]) -> DeltaEntry:
    if incoming.kind == "raw" or prev is None:
        return incoming
    if prev.kind == "raw":
        raise ValueError(
            "Cannot apply an additive FP32 delta on top of a raw native override; "
            "use replace={...}, reset=[...], or branch from a non-raw checkpoint."
        )
    if prev.kind == "row_sparse" and incoming.kind == "row_sparse":
        return _merge_row_sparse(prev, incoming)
    if prev.kind == "low_rank" and incoming.kind == "low_rank":
        assert prev.U is not None and prev.V is not None
        assert incoming.U is not None and incoming.V is not None
        r_total = prev.U.shape[1] + incoming.U.shape[1]
        if r_total <= max(1, min(shape) // 4):
            return DeltaEntry(
                kind="low_rank",
                U=torch.cat([prev.U, incoming.U], dim=1),
                V=torch.cat([prev.V, incoming.V], dim=1),
            )
    # Fallback: promote both to dense FP32 so any combination composes losslessly
    d_prev = to_dense(prev, shape)
    d_inc = to_dense(incoming, shape)
    return DeltaEntry(kind="dense", tensor=d_prev + d_inc)


def touched_names(index: BaseModelIndex, entries: dict[str, DeltaEntry]) -> list[str]:
    """Include every component for fingerprinting and atomic updates."""
    grouped: dict[str, None] = {}
    single = []
    for name in entries:
        members = index.parameters[name].names
        if len(members) == 1:
            single.append(name)
        else:
            grouped.update(dict.fromkeys(members))
    return [*grouped, *single]


def native_group(index: BaseModelIndex, entries: dict[str, DeltaEntry], name: str) -> dict[str, torch.Tensor]:
    owner = index.parameters[name].name
    return codec_for(index, owner).materialize(entries, index=index, name=owner)


def native_tensor(index: BaseModelIndex, entries: dict[str, DeltaEntry], name: str) -> torch.Tensor:
    return native_group(index, entries, name)[name]


def real_weights(index: BaseModelIndex, entries: dict[str, DeltaEntry], name: str) -> torch.Tensor:
    if name != index.parameters[name].name:
        return native_tensor(index, entries, name)
    return codec_for(index, name).decode(index.parameters[name], native_group(index, entries, name))


def same_entry(a: DeltaEntry, b: DeltaEntry) -> bool:
    x, y = a.tensors(), b.tensors()
    return a.kind == b.kind and all(
        x[k].dtype == y[k].dtype
        and x[k].shape == y[k].shape
        and torch.equal(x[k].contiguous().view(torch.uint8), y[k].contiguous().view(torch.uint8))
        for k in x
    )
