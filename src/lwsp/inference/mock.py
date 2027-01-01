"""An engine that keeps weights in memory and gives fake replies, for tests and trying the launcher without a GPU."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from lwsp.inference.base import InferenceEngine


class MockEngine(InferenceEngine):
    name = "mock"

    def __init__(self, model_path: str, **kwargs: Any):
        super().__init__(model_path, **kwargs)
        self.started = False
        self.weights: dict[str, torch.Tensor] = {}
        self.sleep_count = 0
        self.wake_count = 0
        self.push_history: list[list[str]] = []
        self.loras: dict[str, Path] = {}

    def start(self) -> float:
        self.started = True
        self.is_asleep = False
        return 0.01

    def stop(self) -> None:
        self.started = False

    def push_weights(
        self,
        named_cpu_tensors: list[tuple[str, torch.Tensor]],
        *,
        chunk_size: int = 4,
    ) -> dict[str, Any]:
        if self.is_asleep:
            raise RuntimeError("Cannot push_weights while mock engine is asleep")
        names = []
        for k, t in named_cpu_tensors:
            self.weights[k] = t.detach().cpu().clone()
            names.append(k)
        self.push_history.append(names)
        return {"total_s": 0.002, "n_tensors": len(names), "flushed": True}

    def load_lora(self, name: str, path: Path) -> None:
        if name in self.loras or len(self.loras) >= self.lora_slots:
            raise RuntimeError(f"Cannot load {name}: already loaded, or no free slot")
        if not (path / "adapter_model.safetensors").is_file():
            raise RuntimeError(f"No adapter in {path}")
        self.loras[name] = path

    def unload_lora(self, name: str) -> None:
        del self.loras[name]

    def flush_cache(self) -> dict[str, Any]:
        return {"success": True}

    def sleep(self) -> float:
        self.is_asleep = True
        self.sleep_count += 1
        return 0.005

    def wake(self) -> float:
        self.is_asleep = False
        self.wake_count += 1
        return 0.005

    def health(self) -> bool:
        return self.started
