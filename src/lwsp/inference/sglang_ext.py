"""SGLang weight loader for sessions that serve LoRAs, passed with `--custom-weight-loader`.

With LoRA on, SGLang wraps each layer, and everything but its `weight` moves to another name. FP8 scales
and expert weights are then no longer found, which SGLang mostly just logs. Loading with the wrappers
lifted off puts every tensor where it goes without LoRA.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch


@contextlib.contextmanager
def _unwrapped(model: torch.nn.Module, wrapper: type) -> Iterator[None]:
    found = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent._modules.items()
        if isinstance(child, wrapper)
    ]
    for parent, name, child in found:
        parent._modules[name] = child.base_layer
    try:
        yield
    finally:
        for parent, name, child in found:
            parent._modules[name] = child
            if "weight" in child._parameters:  # the wrapper's own reference to the layer's weight
                child._parameters["weight"] = child.base_layer._parameters["weight"]


def load_weights(model: torch.nn.Module, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
    from sglang.srt.lora.layers import BaseLayerWithLoRA

    with _unwrapped(model, BaseLayerWithLoRA):
        model.load_weights(named_tensors)
