"""Measuring edits: what changed, and how much of it is left after rounding."""

from __future__ import annotations

import torch

from lwsp.store.base_model import chunks, is_float, sum_sq
from lwsp.store.base_model import norm as frob_norm
from lwsp.store.format import DeltaEntry
from lwsp.types import EditSurvival, TensorDiffStats


def tensor_stats(
    name: str,
    kind: str,
    stored: torch.Tensor,
    new: torch.Tensor,
    old: torch.Tensor,
    *,
    old_norm: float | None = None,
    only_rows: torch.Tensor | None = None,
) -> TensorDiffStats:
    """The difference between two versions of one tensor. `stored` gives the shape and dtype to report."""
    common = {"name": name, "kind": kind, "shape": list(stored.shape), "dtype": str(stored.dtype).removeprefix("torch.")}
    if not is_float(new.dtype):  # numbers we can't interpret, so only count the bytes that differ
        return TensorDiffStats(n_changed_params=int((new.view(torch.uint8) != old.view(torch.uint8)).sum()), **common)
    old_norm = frob_norm(old) if old_norm is None else old_norm
    if only_rows is not None:
        rows = torch.unique(only_rows)  # a repeated row still changes once
        new, old = new[rows], old[rows]
    a, b = new.reshape(-1), old.reshape(-1)
    changed, sq, peak = 0, 0.0, 0.0
    for part in chunks(a.numel()):  # in parts, to avoid a full FP32 copy
        d = a[part].to(torch.float32) - b[part].to(torch.float32)
        changed += int((d != 0).sum())
        sq += sum_sq(d)
        peak = max(peak, float(d.abs().max()))
    return TensorDiffStats(
        n_changed_params=changed,
        frob_norm=round(sq**0.5, 6),
        rel_frob_norm=round(sq**0.5 / max(old_norm, 1e-12), 6),
        max_abs=round(peak, 6),
        **common,
    )


def edit_survival(entry: DeltaEntry, new: torch.Tensor, old: torch.Tensor) -> EditSurvival | None:
    """Compare the change that was asked for with the change left after rounding."""
    if entry.kind == "raw":
        return None
    if entry.kind == "row_sparse":
        assert entry.rows is not None and entry.row_delta is not None
        rows, inverse = torch.unique(entry.rows, return_inverse=True)
        asked = torch.zeros((rows.numel(), new.shape[1])).index_add_(0, inverse, entry.row_delta)
        new, old = new[rows], old[rows]
        get = lambda part: asked.reshape(-1)[part]  # noqa: E731
        step, total = 1 << 24, asked.numel()
        new, old = new.reshape(-1), old.reshape(-1)
    elif entry.kind == "low_rank":
        assert entry.U is not None and entry.V is not None
        u, vt = entry.U, entry.V.T
        get = lambda part: u[part] @ vt  # noqa: E731
        step, total = max(1, (1 << 24) // max(1, new.shape[1])), new.shape[0]
    else:
        assert entry.tensor is not None
        flat = entry.tensor.reshape(-1)
        get = lambda part: flat[part]  # noqa: E731
        step, total = 1 << 24, flat.numel()
        new, old = new.reshape(-1), old.reshape(-1)
    asked_sq = overlap = error_sq = 0.0
    for part in chunks(total, step):
        want = get(part)
        got = new[part].to(torch.float32) - old[part].to(torch.float32)
        asked_sq += sum_sq(want)
        overlap += float((got * want).sum(dtype=torch.float64))
        error_sq += sum_sq(got - want)
    if asked_sq == 0:
        return None
    return EditSurvival(
        requested_norm=round(asked_sq**0.5, 6),
        kept=round(overlap / asked_sq, 4),
        rounding_error=round((error_sq / asked_sq) ** 0.5, 4),
    )
