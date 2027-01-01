"""Reading trained PEFT LoRA adapters as edits to the base model."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from lwsp.errors import InvalidEditError
from lwsp.store.apply import real_weights
from lwsp.store.base_model import BaseModelIndex, resolve_model_dir
from lwsp.store.format import DeltaEntry, from_entry
from lwsp.types import LowRank, RawOverride


def _peft_pattern_lookup(pattern: dict[str, Any], mod: str, default: Any) -> Any:
    if not pattern:
        return default
    for key in sorted(pattern.keys(), key=len, reverse=True):
        if mod == key or mod.endswith(f".{key}") or re.search(rf"(^|\.){key}$", mod):
            return pattern[key]
    return default


_PEFT_LINEAR_RE = re.compile(r"^(?P<mod>.+)\.lora_(?P<ab>[AB])(?:\.[^.]+)?\.weight$")
_PEFT_EMBED_RE = re.compile(r"^(?P<mod>.+)\.lora_embedding_(?P<ab>[AB])(?:\.[^.]+)?$")
_PEFT_SAVE_RE = re.compile(r"^(?P<mod>.+)\.modules_to_save\.[^.]+\.(?P<param>.+)$")


def _strip_peft_prefix(key: str) -> str:
    if key.startswith("base_model.model."):
        return key[len("base_model.model.") :]
    if key.startswith("base_model."):
        return key[len("base_model.") :]
    return key


def _resolve_base_param_name(name: str, base_index: BaseModelIndex | None) -> str:
    if base_index is None or base_index.has_param(name):
        return name
    prefixed = f"model.{name}"
    if base_index.has_param(prefixed):
        return prefixed
    return name


def _canonical_model_ref(raw: str) -> str:
    cleaned = raw.strip().rstrip("/")
    for part in Path(cleaned).parts:
        if part.startswith("models--"):
            return part.removeprefix("models--").replace("--", "/")
    return cleaned


def lora_base_model_warning(
    source: str | Path,
    loaded_model_id: str,
    loaded_model_dir: str | Path | None = None,
) -> str | None:
    """Return a warning message if a PEFT LoRA's `base_model_name_or_path` disagrees with the loaded base model."""
    root = resolve_model_dir(source)
    cfg_path = root / "adapter_config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    lora_base = str(cfg.get("base_model_name_or_path") or "").strip()
    if not lora_base:
        return None

    lora_canon = _canonical_model_ref(lora_base).casefold()
    candidates: set[str] = set()
    if loaded_model_id and loaded_model_id.strip():
        candidates.add(_canonical_model_ref(loaded_model_id).casefold())
    if loaded_model_dir is not None:
        dir_str = str(loaded_model_dir)
        candidates.add(_canonical_model_ref(dir_str).casefold())
        try:
            lora_p = Path(lora_base).expanduser()
            if lora_p.exists() and lora_p.resolve() == Path(loaded_model_dir).resolve():
                return None
        except OSError:
            pass
    if lora_canon in candidates:
        return None
    loaded_label = loaded_model_id or str(loaded_model_dir or "")
    return (
        f"LoRA adapter_config.json specifies base_model_name_or_path={lora_base!r}, "
        f"which differs from the loaded base model {loaded_label!r}."
    )


def load_lora_entries(
    source: str | Path,
    *,
    scale: float = 1.0,
    base_index: BaseModelIndex | None = None,
) -> dict[str, DeltaEntry]:
    if not math.isfinite(scale):
        raise InvalidEditError(f"scale must be finite, got {scale!r}")
    root = resolve_model_dir(source)
    cfg_path = root / "adapter_config.json"
    if not cfg_path.is_file():
        raise InvalidEditError(f"Missing adapter_config.json in PEFT LoRA directory: {root}")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise InvalidEditError(f"Invalid adapter_config.json in {root}: {exc}") from exc

    peft_type = str(cfg.get("peft_type", "")).upper()
    if peft_type != "LORA":
        raise InvalidEditError(f"Unsupported PEFT adapter type {peft_type!r} (only 'LORA' is supported)")
    if cfg.get("use_dora"):
        raise InvalidEditError("DoRA adapters (use_dora=True) are not supported")
    if cfg.get("layer_replication"):
        raise InvalidEditError("PEFT layer_replication is not supported")
    if cfg.get("use_qalora"):
        raise InvalidEditError("QA-LoRA adapters are not supported")

    r_default = int(cfg.get("r") or 0)
    alpha_default = float(cfg.get("lora_alpha", r_default))
    use_rslora = bool(cfg.get("use_rslora", False))
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
    alpha_pattern = dict(cfg.get("alpha_pattern") or {})

    weights_path = root / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise InvalidEditError(
            f"Missing adapter_model.safetensors in {root} (convert PyTorch .bin adapters to safetensors first)"
        )

    linear_pairs: dict[str, dict[str, torch.Tensor]] = {}
    embed_pairs: dict[str, dict[str, torch.Tensor]] = {}
    saved_modules: dict[str, torch.Tensor] = {}

    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for raw_key in sorted(f.keys()):
            key = _strip_peft_prefix(raw_key)
            if ".original_module." in key:
                continue
            if m := _PEFT_LINEAR_RE.match(key):
                linear_pairs.setdefault(m.group("mod"), {})[m.group("ab")] = f.get_tensor(raw_key)
            elif m := _PEFT_EMBED_RE.match(key):
                embed_pairs.setdefault(m.group("mod"), {})[m.group("ab")] = f.get_tensor(raw_key)
            elif m := _PEFT_SAVE_RE.match(key):
                saved_modules[f"{m.group('mod')}.{m.group('param')}"] = f.get_tensor(raw_key)
            else:
                raise InvalidEditError(f"Unsupported PEFT LoRA tensor key: {raw_key!r}")

    entries: dict[str, DeltaEntry] = {}
    # Embedding layers, and layers saved with fan_in_fan_out, store their weights the other way around.
    pairs = [(mod, pair, fan_in_fan_out) for mod, pair in linear_pairs.items()]
    pairs += [(mod, pair, True) for mod, pair in embed_pairs.items()]
    for mod, pair, transposed in pairs:
        if "A" not in pair or "B" not in pair:
            raise InvalidEditError(f"Incomplete LoRA A/B pair for module {mod!r}")
        a, b = pair["A"].to(torch.float32), pair["B"].to(torch.float32)
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise InvalidEditError(f"Invalid LoRA A/B shapes for {mod!r}: A={tuple(a.shape)}, B={tuple(b.shape)}")
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise InvalidEditError(f"Non-finite values in LoRA weights for {mod!r}")
        rank = a.shape[0]
        if rank < 1:
            raise InvalidEditError(f"Invalid LoRA rank {rank} for {mod!r}")
        alpha = float(_peft_pattern_lookup(alpha_pattern, mod, alpha_default))
        s = alpha / (math.sqrt(rank) if use_rslora else rank) * scale
        u, v = (a.T * s, b) if transposed else (b * s, a.T)
        name = _resolve_base_param_name(f"{mod}.weight", base_index)
        entries[name] = DeltaEntry(kind="low_rank", U=u.contiguous(), V=v.contiguous())

    for raw_param, tensor in saved_modules.items():
        param = _resolve_base_param_name(raw_param, base_index)
        if base_index is not None:
            if not base_index.has_param(param):
                raise InvalidEditError(f"modules_to_save parameter {param!r} not found in base model")
            base_real = real_weights(base_index, {}, param).to(torch.float32)
            diff = (tensor.to(torch.float32) - base_real) * float(scale)
            if not torch.isfinite(diff).all():
                raise InvalidEditError(f"Non-finite values in modules_to_save tensor {param!r}")
            entries[param] = DeltaEntry(kind="dense", tensor=diff.contiguous())
        else:
            if scale != 1.0:
                raise InvalidEditError(
                    f"Cannot scale modules_to_save parameter {param!r} without base weights; "
                    "use lwsp.import_checkpoint(..., scale=...) instead."
                )
            entries[param] = DeltaEntry(kind="raw", tensor=tensor.contiguous())

    if not entries:
        raise InvalidEditError(f"PEFT LoRA adapter contains no weights: {root}")
    return entries


def read_lora(source: str | Path, *, scale: float = 1.0) -> dict[str, LowRank | RawOverride]:
    """Load a PEFT LoRA directory (or HF Hub repo) into `{param_name: LowRank | RawOverride}`."""
    entries = load_lora_entries(source, scale=scale)
    return {name: from_entry(entry) for name, entry in entries.items()}  # type: ignore[misc]
