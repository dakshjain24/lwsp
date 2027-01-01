"""Turning a trained checkpoint (a LoRA, a full model or a delta file) into an edit of the base model."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import torch

from lwsp.errors import InvalidEditError
from lwsp.store.apply import real_weights
from lwsp.store.base_model import BaseModelIndex, resolve_model_dir, verify_base_model
from lwsp.store.codecs import codec_for
from lwsp.store.format import DeltaEntry, decode_patch_file, scale_entry
from lwsp.store.measure import edit_survival
from lwsp.store.peft import load_lora_entries, lora_base_model_warning
from lwsp.store.source import classify_checkpoint_source
from lwsp.types import WARN_LOSS, EditSurvival


@dataclass
class Imported:
    """An outside checkpoint, expressed as changes to the base model."""

    entries: dict[str, DeltaEntry]
    note: str
    warnings: list[str] = field(default_factory=list)
    survival: dict[str, EditSurvival] = field(default_factory=dict)  # tensors cut down to a lower rank


def read_checkpoint(
    base: BaseModelIndex, source: str | Path, *, model_id: str, scale: float, rank: int | None, atol: float
) -> Imported:
    if not math.isfinite(scale):
        raise InvalidEditError(f"scale must be finite, got {scale!r}")
    if rank is not None and rank < 1:
        raise InvalidEditError(f"rank must be >= 1, got {rank!r}")
    if atol < 0 or not math.isfinite(atol):
        raise InvalidEditError(f"atol must be >= 0, got {atol!r}")

    if classify_checkpoint_source(source) == "delta":
        path = Path(source).expanduser().resolve()
        verify_base_model(base, path, warn_if_unknown=True)
        entries = {name: scale_entry(e, scale, name) for name, e in decode_patch_file(path).items()}
        if not entries:
            raise InvalidEditError(f"Delta file contains no tensors: {path}")
        return Imported(entries, f"Imported delta {path.name}")

    folder = resolve_model_dir(source)
    if (folder / "adapter_config.json").is_file():
        found = Imported(load_lora_entries(folder, scale=scale, base_index=base), f"Imported LoRA {source}")
        if warning := lora_base_model_warning(folder, model_id, base.model_dir):
            found.warnings.append(warning)
    elif (folder / "config.json").is_file() or any(folder.glob("*.safetensors")):
        found = _diff_model(base, folder, scale=scale, rank=rank, atol=atol)
        found.note = f"Imported model {source}" + (f" (rank={rank})" if rank is not None else "")
    else:
        raise InvalidEditError(f"Source {str(source)!r} ({folder}) is neither a PEFT LoRA nor a Hugging Face model directory")
    for warning in found.warnings:
        warnings.warn(warning, stacklevel=2)
    return found


def _diff_model(base: BaseModelIndex, folder: Path, *, scale: float, rank: int | None, atol: float) -> Imported:
    """Compare a full model with the base model, tensor by tensor."""
    src_index = BaseModelIndex(folder, cache_max_bytes=0)
    source_names = src_index.parameters.logical_names()
    base_names = base.parameters.logical_names()
    extra_params = sorted(source_names - base_names)
    if extra_params:
        preview = ", ".join(repr(n) for n in extra_params[:5])
        more = f" (+{len(extra_params) - 5} more)" if len(extra_params) > 5 else ""
        raise InvalidEditError(
            f"Imported model {folder} has {len(extra_params)} extra parameter(s) not present in the base model: "
            f"{preview}{more}. lwsp can only import models with the same architecture as the base model."
        )

    entries: dict[str, DeltaEntry] = {}
    survival: dict[str, EditSurvival] = {}
    for name in sorted(base_names):
        if name not in source_names:
            raise InvalidEditError(f"Imported model {folder} is missing parameter {name!r}")
        source_shape = src_index.parameters[name].shape
        base_shape = base.parameters[name].shape
        if source_shape != base_shape:
            raise InvalidEditError(
                f"Shape mismatch on {name!r}: base={list(base_shape)}, imported={list(source_shape)}"
            )
        if not codec_for(base, name).capabilities.additive:
            base_t = base.get_tensor(name)
            src_t = src_index.get_tensor(name)
            if not torch.equal(base_t.view(torch.uint8), src_t.view(torch.uint8)):
                if scale != 1.0:
                    raise InvalidEditError(f"Cannot scale non-floating parameter {name!r}")
                entries[name] = DeltaEntry(kind="raw", tensor=src_t.contiguous())
            continue
        w_base = real_weights(base, {}, name).to(torch.float32)
        w_src = real_weights(src_index, {}, name).to(torch.float32)
        diff = (w_src - w_base) * float(scale)
        if diff.numel() == 0 or float(diff.abs().max()) <= atol:
            continue
        if not torch.isfinite(diff).all():
            raise InvalidEditError(f"Non-finite values in imported model parameter {name!r}")
        if rank is not None and diff.ndim == 2 and rank < min(diff.shape):
            entries[name] = _low_rank(diff, rank)
            # Compare with the full difference, so the loss counts both the lower rank and the rounding.
            rounded = real_weights(base, entries, name).to(torch.float32)
            if (kept := edit_survival(DeltaEntry(kind="dense", tensor=diff), rounded, w_base)) is not None:
                survival[name] = kept
        else:
            entries[name] = DeltaEntry(kind="dense", tensor=diff.contiguous())
    if not entries:
        raise InvalidEditError(f"Imported model {folder} has no weight differences from base (atol={atol})")
    found = Imported(entries, "", survival=survival)
    if lost := {name: s for name, s in survival.items() if s.lost > WARN_LOSS}:
        worst = min(lost, key=lambda name: lost[name].kept)
        found.warnings.append(
            f"Rank-{rank} SVD truncation dropped more than {WARN_LOSS:.0%} of the weight diff on "
            f"{len(lost)} tensor(s) (worst: {worst} kept {lost[worst].kept:.0%}, "
            f"lost {lost[worst].lost:.0%}). Increase rank or omit it for an exact diff."
        )
    return found


def _low_rank(diff: torch.Tensor, rank: int) -> DeltaEntry:
    """The closest change of at most this rank."""
    if min(diff.shape) <= 512:
        u, s, vh = torch.linalg.svd(diff, full_matrices=False)
        v = vh.T
    else:
        u, s, v = torch.svd_lowrank(diff, q=min(rank + 8, min(diff.shape)), niter=4)
    return DeltaEntry(kind="low_rank", U=(u[:, :rank] * s[:rank]).contiguous(), V=v[:, :rank].contiguous())
