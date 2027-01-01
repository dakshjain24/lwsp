"""Applying saved edits to a model that is already loaded in PyTorch."""

from __future__ import annotations

import torch

from lwsp.store.apply import native_group, real_weights
from lwsp.store.base_model import BaseModelIndex, is_float
from lwsp.store.codecs import codec_for
from lwsp.store.format import DeltaEntry


def apply_to_hf_model(
    model: torch.nn.Module, index: BaseModelIndex, entries: dict[str, DeltaEntry]
) -> list[str]:
    """Change the model's weights in place. Returns the names that were changed."""
    # Keep tied parameter aliases (e.g. `lm_head.weight` tied to `model.embed_tokens.weight`)
    # and include buffers so auxiliary components are updated too.
    state_tensors: dict[str, torch.Tensor] = dict(model.named_buffers(remove_duplicate=False))
    state_tensors.update(model.named_parameters(remove_duplicate=False))

    def _resolve_target(name: str) -> str:
        if name not in state_tensors and name.startswith("model.language_model."):
            candidate = "model." + name.removeprefix("model.language_model.")
            if candidate not in index.weight_map:
                return candidate
        return name

    applied: list[str] = []
    seen = set()
    with torch.no_grad():
        for name in entries:
            spec = index.parameters[name]
            if spec.name in seen:
                continue
            seen.add(spec.name)
            owner = state_tensors.get(_resolve_target(spec.name))
            if (
                owner is not None
                and is_float(owner.dtype)
                and codec_for(index, name).capabilities.decodable
            ):
                group = {spec.name: real_weights(index, entries, spec.name)}
            else:
                group = native_group(index, entries, name)
            for member, value in group.items():
                target = _resolve_target(member)
                if target not in state_tensors:
                    raise KeyError(f"Parameter {member!r} not found in PyTorch model")
                p = state_tensors[target]
                if value.shape != p.shape:
                    raise ValueError(f"Shape mismatch replaying {member} onto {target}")
                p.copy_(value)
                if member in entries or len(group) == 1:
                    applied.append(member)
    return applied
