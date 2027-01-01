"""Turn the difference between two saved versions into a LoRA adapter that an engine can serve."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from lwsp.errors import InvalidEditError
from lwsp.store.apply import to_dense
from lwsp.store.base_model import BaseModelIndex
from lwsp.store.format import DeltaEntry
from lwsp.types import LowRank

# Layers that both engines can apply a LoRA to. Engines fuse the ones in a group, so they are sent together.
_FUSED = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_MAX_RESIDUAL = 1e-3  # share of a dense change that a LoRA may leave out


def lora_between(
    index: BaseModelIndex,
    live: dict[str, DeltaEntry],
    target: dict[str, DeltaEntry],
    *,
    max_rank: int,
) -> dict[str, LowRank]:
    """Low-rank factors that turn the `live` version into `target`. Raises if any tensor can't be a LoRA."""
    names = [n for n in sorted(live.keys() | target.keys()) if not _same_entry(live.get(n), target.get(n))]
    # First what can never be a LoRA, because working out the factors of a big matrix takes many seconds.
    for name in names:
        old, new = live.get(name), target.get(name)
        if any(e is not None and e.kind == "raw" for e in (old, new)):
            raise InvalidEditError(f"{name} was replaced with lwsp.raw(), which can't be served as a LoRA. Serve it as the live version instead")
        if not _can_be_lora(name) and (old is None or new is None or _dense_difference(index, name, old, new).any()):
            raise InvalidEditError(
                f"{name} differs, and only attention and MLP layers can be served as a LoRA "
                f"({', '.join(TARGET_MODULES)}). Serve it as the live version instead"
            )
    out: dict[str, LowRank] = {}
    for name in filter(_can_be_lora, names):
        factors = _factor_difference(index, name, live.get(name), target.get(name), max_rank)
        if factors is not None:
            out[name] = factors
    return out


def _can_be_lora(name: str) -> bool:
    module = name.removesuffix(".weight")
    return module != name and module.rsplit(".", 1)[-1] in TARGET_MODULES and ".experts." not in name


def _same_entry(old: DeltaEntry | None, new: DeltaEntry | None) -> bool:
    """Whether two saved changes are the same, or the only one there is changes nothing."""
    if old is None or new is None:
        entry = old or new
        return entry is None or (entry.kind != "raw" and not all(t.any() for t in entry.values()))
    a, b = old.values(), new.values()
    if old.kind == "row_sparse" and new.kind == "row_sparse":
        a, b = [*a, old.rows], [*b, new.rows]
    return old.kind == new.kind and all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def _dense_difference(index: BaseModelIndex, name: str, old: DeltaEntry | None, new: DeltaEntry | None) -> torch.Tensor:
    shape = index.shapes[name]
    diff = torch.zeros(shape, dtype=torch.float32)
    for entry, sign in ((new, 1.0), (old, -1.0)):
        if entry is not None:
            diff += sign * to_dense(entry, shape)
    return diff


def _factor_difference(
    index: BaseModelIndex, name: str, old: DeltaEntry | None, new: DeltaEntry | None, max_rank: int
) -> LowRank | None:
    if all(e is None or e.kind == "low_rank" for e in (old, new)):
        us, vs = [], []
        for entry, sign in ((new, 1.0), (old, -1.0)):
            if entry is not None:
                assert entry.U is not None and entry.V is not None
                us.append(entry.U.double() * sign)
                vs.append(entry.V.double())
        scale = sum(float(u.norm() * v.norm()) for u, v in zip(us, vs, strict=True))
        qu, ru = torch.linalg.qr(torch.cat(us, dim=1))
        qv, rv = torch.linalg.qr(torch.cat(vs, dim=1))
        a, s, bh = torch.linalg.svd(ru @ rv.T)
        rank = int((s > scale * 1e-9).sum())  # what both versions share cancels out here
        if rank > max_rank:
            raise InvalidEditError(f"{name} needs rank {rank}, and this session allows {max_rank}. Launch with a higher --lora-rank")
        u, v = qu @ a[:, :rank], qv @ bh[:rank].T
    else:
        diff = _dense_difference(index, name, old, new)
        shape = diff.shape
        size = float(diff.norm())
        if size == 0:
            return None
        if diff.ndim != 2:
            raise InvalidEditError(f"{name} is not a matrix, so it can't be served as a LoRA. Serve it as the live version instead")
        if min(shape) <= 512:
            u, s, vh = torch.linalg.svd(diff, full_matrices=False)
            v = vh.T
        else:
            u, s, v = torch.svd_lowrank(diff, q=min(max_rank + 8, min(shape)), niter=4)
        rank = min(max_rank, int((s > s[0] * 1e-6).sum()))
        u, s, v = u[:, :rank], s[:rank], v[:, :rank]
        if float((diff - (u * s) @ v.T).norm()) > _MAX_RESIDUAL * size:
            raise InvalidEditError(
                f"{name} is not a rank-{max_rank} change, so it can't be served as a LoRA. "
                "Serve it as the live version instead, or launch with a higher --lora-rank"
            )
    if rank == 0:
        return None
    root = s[:rank].sqrt()  # split evenly, so neither factor gets tiny or huge
    return LowRank(U=(u * root).float().contiguous(), V=(v * root).float().contiguous())


def write_adapter(factors: dict[str, LowRank], index: BaseModelIndex, out_dir: Path) -> None:
    """Write a PEFT LoRA folder. Every layer is padded to one rank, so the scaling is always 1."""
    rank = max(f.V.shape[1] for f in factors.values())
    tensors: dict[str, torch.Tensor] = {}
    for name in factors:
        module = name.removesuffix(".weight")
        parent, _, leaf = module.rpartition(".")
        group = next((g for g in _FUSED if leaf in g), (leaf,))
        for member in group:
            weight = f"{parent}.{member}.weight"
            if weight not in index.shapes:
                continue
            rows, cols = index.shapes[weight]
            a, b = torch.zeros(rank, cols), torch.zeros(rows, rank)
            if (own := factors.get(weight)) is not None:
                r = own.V.shape[1]
                a[:r], b[:, :r] = own.V.T, own.U
            tensors[f"base_model.model.{parent}.{member}.lora_A.weight"] = a
            tensors[f"base_model.model.{parent}.{member}.lora_B.weight"] = b
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": rank,
        "bias": "none",
        "target_modules": sorted({key.split(".")[-3] for key in tensors}),
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(config))
