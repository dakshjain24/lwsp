"""Inference engines: what serves the model (`sglang`, `vllm` or `mock`)."""

from __future__ import annotations

from typing import Any

from lwsp.inference.base import InferenceEngine
from lwsp.inference.mock import MockEngine
from lwsp.inference.sglang import SGLangEngine
from lwsp.inference.vllm import VLLMEngine

ENGINES: dict[str, type[InferenceEngine]] = {e.name: e for e in (SGLangEngine, VLLMEngine, MockEngine)}


def create_engine(name: str, model_path: str, **kwargs: Any) -> InferenceEngine:
    if name not in ENGINES:
        raise ValueError(f"Unknown inference engine {name!r}. Choose one of: {', '.join(ENGINES)}")
    return ENGINES[name](model_path, **kwargs)


__all__ = ["ENGINES", "InferenceEngine", "MockEngine", "SGLangEngine", "VLLMEngine", "create_engine"]
