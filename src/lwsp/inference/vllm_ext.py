"""vLLM worker extension for partial weight hot-swaps through vLLM's own layerwise reload.

Loaded via `--worker-extension-cls lwsp.inference.vllm_ext.LWSPWorkerExtension` with
`VLLM_RELOAD_MODE=layerwise`. After loading, vLLM may repack weights into another layout (FP8
linear layers) or derive tensors from them. A reload gives a module its checkpoint layout back,
loads it, and redoes that processing, so every dtype takes the same path.

vLLM reprocesses a module as a whole and fills in what was not sent, without an error. So
checkpoint tensors that share a module (q/k/v, a weight and its scale) must be sent together:
`lwsp_modules` reports which module each one loads into.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import Callable, Iterator
from typing import Any

import torch

_RELOAD_LOGGER = "vllm.model_executor.model_loader.reload.layerwise"


def _reload_infos(model: torch.nn.Module) -> dict[str, Any]:
    try:
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO
    except ImportError as exc:
        raise RuntimeError(
            "vLLM layerwise reload internals (LAYERWISE_INFO) are unavailable in this vLLM version; "
            "install vllm==0.36.0 or use --engine sglang"
        ) from exc

    return {name: LAYERWISE_INFO[m] for name, m in model.named_modules() if m in LAYERWISE_INFO}


# Lookup tables that expert loaders read while loading; nothing is ever loaded into them.
_EXPERT_MAPS = {
    "_expert_map",
    "expert_mask",
    "expert_global_to_physical",
    "expert_physical_to_global",
    "expert_local_to_global",
}


@contextlib.contextmanager
def _live_tensors_set_aside(model: torch.nn.Module) -> Iterator[None]:
    """Swap tensors a reload leaves live for empty stand-ins, so a dry run cannot write to them.

    vLLM keeps every `bias`, and all tensors of modules that opt out of reloading, in place.
    """
    swapped: list[tuple[dict[str, Any], str, torch.Tensor]] = []
    try:
        for module in model.modules():
            for tensors in (module._parameters, module._buffers):
                for name, tensor in list(tensors.items()):
                    if tensor is None or tensor.is_meta or name in _EXPERT_MAPS:
                        continue
                    stand_in = tensor.data.to("meta")
                    stand_in.__class__ = tensor.__class__
                    stand_in.__dict__ = tensor.__dict__.copy()  # keeps vLLM's loader attributes
                    swapped.append((tensors, name, tensor))
                    tensors[name] = stand_in
        yield
    finally:
        for tensors, name, tensor in swapped:
            tensors[name] = tensor


class LWSPWorkerExtension:
    """Mixin attached to vLLM GPUWorker via `--worker-extension-cls`."""

    @contextlib.contextmanager
    def _reload(self) -> Iterator[Callable[[str, torch.Tensor], list[str]]]:
        """Open a reload and yield `load(name, tensor) -> modules it loaded into`.

        On an error, modules that were not finished get their live tensors back.
        """
        try:
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.model_loader.reload import finish_reload, start_reload
        except ImportError as exc:
            raise RuntimeError(
                "vLLM layerwise reload API (start_reload/finish_reload) is unavailable in this vLLM version; "
                "install vllm==0.36.0 or use --engine sglang"
            ) from exc

        model = self.model_runner.model
        if hasattr(model, "_ckpt_param_names"):
            raise RuntimeError("lwsp needs VLLM_RELOAD_MODE=layerwise")
        logger = logging.getLogger(_RELOAD_LOGGER)
        level = logger.level

        def finish() -> None:
            logger.setLevel(logging.ERROR)  # it warns about every module that was not sent
            try:
                finish_reload(model, self.vllm_config.model_config, self.device)
            finally:
                logger.setLevel(level)

        with set_current_vllm_config(self.vllm_config), torch.no_grad():
            start_reload(model)
            infos = _reload_infos(model)
            if not infos:
                finish()
                raise RuntimeError(
                    "vLLM layerwise reload metadata (LAYERWISE_INFO) is empty; "
                    "ensure VLLM_RELOAD_MODE=layerwise and a compatible vLLM version"
                )

            def progress() -> dict[str, tuple[bool, int]]:
                return {n: (i.can_load(), len(i.loaded_weights)) for n, i in infos.items()}

            def load(name: str, tensor: torch.Tensor) -> list[str]:
                before = progress()
                model.load_weights([(name, tensor)])
                return [n for n, state in progress().items() if state != before[n]]

            load.infos = infos  # type: ignore[attr-defined]
            try:
                yield load
            except BaseException:
                self._discard(infos)
                finish()
                raise
            finish()

    @staticmethod
    def _discard(infos: dict[str, Any]) -> None:
        """Forget what was loaded, so finishing puts the live tensors back untouched."""
        for info in infos.values():
            if info.can_load():
                info.load_numel = 0
                info.loaded_weights.clear()

    def lwsp_modules(self, payload_json: str) -> dict[str, list[str]]:
        """Which modules each checkpoint tensor loads into. Changes no weights."""
        tensors = json.loads(payload_json)["tensors"]
        with self._reload() as load:
            infos = load.infos  # type: ignore[attr-defined]
            for info in infos.values():
                info.defer_processing = True  # record only; never process the placeholders
            found: dict[str, list[str]] = {}
            with _live_tensors_set_aside(self.model_runner.model):
                for name, (dtype, shape) in tensors.items():
                    dt = getattr(torch, dtype)
                    # One stored zero viewed at full shape: no memory, whatever the size
                    placeholder = torch.zeros((), dtype=dt).expand(shape)
                    try:
                        found[name] = load(name, placeholder)
                    except RuntimeError as exc:
                        msg = str(exc)
                        if not any(tok in msg for tok in ("stride", "contiguous", "single memory location")):
                            raise
                        # Some custom loaders call `.view(dtype)` or mutate `loaded_weight` in place.
                        found[name] = load(name, torch.zeros(shape, dtype=dt))
            self._discard(infos)
        return found

    def lwsp_load_shm_weights(self, payload_json: str) -> dict:
        """Load whole modules from a shared-memory safetensors file.

        Avoids creating any CUDA context in the Control Plane process and scales
        cleanly to TP>1 / PP>1 / EP>1 workers because each rank's loaders slice only its own shard.
        """
        from safetensors import safe_open

        t0 = time.perf_counter()
        payload = json.loads(payload_json)
        optional = set(payload.get("optional") or ())
        loaded: list[str] = []
        with safe_open(payload["shm_path"], framework="pt", device="cpu") as f:
            keys = list(payload.get("names") or f.keys())
            with self._reload() as load:
                infos = load.infos  # type: ignore[attr-defined]
                # Defer processing until finish_reload so any error mid-batch rolls back the whole batch.
                for info in infos.values():
                    info.defer_processing = True
                for name in keys:
                    if load(name, f.get_tensor(name)):
                        loaded.append(name)
                    elif name not in optional:
                        raise RuntimeError(f"vLLM did not load {name!r}; the live model would not contain this edit")
        replaced = getattr(self.model_runner, "on_target_weights_replaced", None)
        if replaced is not None:
            replaced()
        if torch.cuda.is_available() and getattr(self.device, "type", None) == "cuda":
            torch.cuda.synchronize(self.device)
        return {"ok": True, "n": len(keys), "loaded": loaded, "worker_s": round(time.perf_counter() - t0, 5)}
