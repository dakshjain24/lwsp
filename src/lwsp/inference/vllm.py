"""vLLM inference engine with fast Level-1 sleep/wake and surgical `/dev/shm` swaps.

Note: Stock vLLM `/update_weights` enforces full-checkpoint reloads (all parameters),
so this engine loads `lwsp.inference.vllm_ext.LWSPWorkerExtension` via `--worker-extension-cls`
and runs vLLM's layerwise reload on just the edited modules, via `/dev/shm` safetensors +
`/collective_rpc` + `/reset_prefix_cache` (zero Control Plane CUDA context, TP-safe).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import torch
from safetensors.torch import save_file

from lwsp.inference.base import (
    SubprocessEngine,
    extract_tp_size_arg,
    preparing_weights,
)

if TYPE_CHECKING:
    from lwsp.store.base_model import BaseModelIndex

_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)  # the only limits vLLM accepts
_SHM_HEADROOM_BYTES = 64 * 1024 * 1024


def _pick_staging_dir(required_bytes: int) -> Path:
    """Prefer `/dev/shm` when writable with headroom; fall back to system tempdir."""
    shm = Path("/dev/shm")
    if shm.exists() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free >= required_bytes + _SHM_HEADROOM_BYTES:
                return shm
        except OSError:
            pass
    return Path(tempfile.gettempdir())


def _scope(name: str) -> str:
    """Prefix of the layer a tensor belongs to, or empty string for non-layer tensors."""
    layer = re.match(r".*?\.\d+\.", name)
    return layer.group(0) if layer else ""


class VLLMEngine(SubprocessEngine):
    name = "vllm"

    def __init__(
        self,
        model_path: str,
        *,
        port: int = 30001,
        **kwargs: Any,
    ):
        super().__init__(model_path, port=port, **kwargs)
        # Checkpoint tensor -> every tensor vLLM keeps in the same module(s), itself included
        self._groups: dict[str, frozenset[str]] = {}
        # Tensors loaded by only a subset of ranks (e.g. PP/EP); other ranks may skip them.
        self._optional: set[str] = set()

    def start(self) -> float:
        env = os.environ.copy()
        env["VLLM_SERVER_DEV_MODE"] = "1"
        env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        env["VLLM_RELOAD_MODE"] = "layerwise"
        cmd = [
            self.python_bin,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            self.model_path,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--max-model-len",
            "auto" if self.context_length is None else str(self.context_length),
            "--gpu-memory-utilization",
            str(self.mem_fraction),
            "--enable-sleep-mode",
            "--enable-prefix-caching",
            "--worker-extension-cls",
            "lwsp.inference.vllm_ext.LWSPWorkerExtension",
        ]
        if self.dtype and self.dtype != "auto":
            cmd.extend(["--dtype", self.dtype])
        if self.tp_size > 1 and extract_tp_size_arg(self.extra_args) is None:
            cmd.extend(["--tensor-parallel-size", str(self.tp_size)])
        if self.lora_slots:
            env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
            cmd.extend(["--enable-lora", "--max-loras", str(self.lora_slots)])
            cmd.extend(["--max-lora-rank", str(next(r for r in _LORA_RANKS if r >= self.lora_rank))])
        cmd.extend(self.extra_args)

        t_ready = self._launch(cmd, env)
        self.context_limit = self._read_context_limit("/v1/models", lambda body: body["data"][0]["max_model_len"])
        return t_ready

    def _rpc(self, client: httpx.Client, method: str, payload: dict[str, Any]) -> list[Any]:
        r = client.post(
            f"{self.base_url}/collective_rpc", json={"method": method, "args": [json.dumps(payload)]}
        )
        if r.status_code >= 400:
            raise RuntimeError(f"vLLM {method} HTTP {r.status_code}: {r.text}")
        return r.json().get("results") or []

    def companions(self, names: list[str], index: BaseModelIndex) -> list[str]:
        unknown = [n for n in names if n not in self._groups]
        if unknown:
            # Modules never span layers, so only edited layers (and all non-layer tensors together,
            # in case e.g. embed_tokens and lm_head share a module) need to be traced.
            layer_scopes = tuple({s for n in unknown if (s := _scope(n))})
            need_non_layer = any(not _scope(n) for n in unknown)
            tensors = {
                n: [str(index.dtypes[n]).removeprefix("torch."), index.shapes[n]]
                for n in index.weight_map
                if (layer_scopes and n.startswith(layer_scopes)) or (need_non_layer and not _scope(n))
            }
            with httpx.Client(timeout=120.0) as client:
                ranks = self._rpc(client, "lwsp_modules", {"tensors": tensors})
            members: dict[str, set[str]] = {}
            for rank in ranks:
                for name, modules in rank.items():
                    for module in modules:
                        members.setdefault(module, set()).add(name)
            unused = [n for n in unknown if not any(rank.get(n) for rank in ranks)]
            if unused:
                raise ValueError(f"vLLM does not load {unused}, so editing them would not change the live model")
            groups = {n: {n} for n in tensors}
            for shared in members.values():
                merged = set().union(*(groups[n] for n in shared))
                for n in merged:
                    groups[n] = merged
            self._groups.update({n: frozenset(g) for n, g in groups.items()})
            for n in tensors:
                if any(r.get(n) for r in ranks) and not all(r.get(n) for r in ranks):
                    self._optional.add(n)
                else:
                    self._optional.discard(n)
        needed = set().union(*(self._groups[n] for n in names)) if names else set()
        return sorted(needed - set(names))

    def swap_groups(self, names: list[str], index: BaseModelIndex) -> list[list[str]]:
        """Module-level groups, so a reload never sees a partially populated module."""
        if any(name not in self._groups for name in names):
            self.companions(list(names), index)
        remaining = set(names)
        groups: list[list[str]] = []
        while remaining:
            seed = next(iter(remaining))
            component = set(self._groups.get(seed, {seed}))
            changed = True
            while changed:
                changed = False
                for member in tuple(component):
                    extra = set(self._groups.get(member, ())) - component
                    if extra:
                        component.update(extra)
                        changed = True
            remaining -= component
            groups.append(sorted(component))
        return groups

    def _batches(
        self, tensors: list[tuple[str, torch.Tensor]], chunk_size: int
    ) -> list[list[tuple[str, torch.Tensor]]]:
        """Split into batches of about `chunk_size` tensors without splitting a module."""
        by_name = dict(tensors)
        batches: list[list[tuple[str, torch.Tensor]]] = [[]]
        done: set[str] = set()
        for name in by_name:
            if name in done:
                continue
            group = self._groups.get(name)
            if group is None:
                raise RuntimeError(
                    f"vLLM companions for {name!r} were not resolved; call companions() before push_weights()"
                )
            missing = group - by_name.keys()
            if missing:
                raise RuntimeError(f"vLLM needs {sorted(missing)} sent together with {name!r}")
            if len(batches[-1]) >= chunk_size:
                batches.append([])
            batches[-1].extend((n, by_name[n]) for n in sorted(group))
            done |= group
        return batches

    def push_weights(
        self,
        named_cpu_tensors: list[tuple[str, torch.Tensor]],
        *,
        chunk_size: int = 4,
    ) -> dict[str, Any]:
        if not named_cpu_tensors:
            return {"total_s": 0.0, "n_tensors": 0}
        t0 = time.perf_counter()
        t_stage = 0.0
        t_http = 0.0
        with httpx.Client(timeout=120.0) as client:
            for ci, batch in enumerate(self._batches(named_cpu_tensors, chunk_size)):
                tb = time.perf_counter()
                tensors: dict[str, torch.Tensor] = {}
                names: list[str] = []
                chunk_bytes = 0
                for name, cpu_t in batch:
                    t_cpu = cpu_t.detach().to("cpu").contiguous()
                    tensors[name] = t_cpu
                    names.append(name)
                    chunk_bytes += t_cpu.numel() * t_cpu.element_size()

                tmp_path = _pick_staging_dir(chunk_bytes) / f"lwsp_vllm_push_{uuid.uuid4().hex}.safetensors"
                try:
                    with preparing_weights(first=ci == 0):
                        save_file(tensors, str(tmp_path))
                    try:
                        os.chmod(tmp_path, 0o600)
                    except OSError:
                        pass
                    del tensors
                    t_stage += time.perf_counter() - tb

                    th = time.perf_counter()
                    optional = [n for n in names if n in self._optional]
                    rpc_payload: dict[str, Any] = {"shm_path": str(tmp_path), "names": names}
                    if optional:
                        rpc_payload["optional"] = optional
                    ranks = self._rpc(client, "lwsp_load_shm_weights", rpc_payload)
                    if ranks and all(isinstance(r, dict) and "loaded" in r for r in ranks):
                        loaded_anywhere = set().union(*(r["loaded"] for r in ranks))
                        missed = [n for n in names if n not in loaded_anywhere]
                        if missed:
                            raise RuntimeError(
                                f"vLLM did not load {missed}; the live model would not contain this edit"
                            )
                    t_http += time.perf_counter() - th
                finally:
                    tmp_path.unlink(missing_ok=True)

            flush_resp = self.flush_cache()

        return {
            "total_s": round(time.perf_counter() - t0, 4),
            "stage_s": round(t_stage, 4),
            "http_update_s": round(t_http, 4),
            "flush": flush_resp,
            "n_tensors": len(named_cpu_tensors),
        }

    def load_lora(self, name: str, path: Path) -> None:
        r = httpx.post(
            f"{self.base_url}/v1/load_lora_adapter", json={"lora_name": name, "lora_path": str(path)}, timeout=120.0
        )
        if r.status_code >= 400:
            raise RuntimeError(f"vLLM could not load the LoRA (HTTP {r.status_code}): {r.text[:500]}")

    def unload_lora(self, name: str) -> None:
        r = httpx.post(f"{self.base_url}/v1/unload_lora_adapter", json={"lora_name": name}, timeout=120.0)
        if r.status_code >= 400:
            raise RuntimeError(f"vLLM could not unload the LoRA (HTTP {r.status_code}): {r.text[:500]}")

    def flush_cache(self) -> dict[str, Any]:
        with httpx.Client(timeout=60.0) as client:
            r = client.post(f"{self.base_url}/reset_prefix_cache?reset_running_requests=true")
            r.raise_for_status()
            return r.json() if r.text.startswith("{") else {"raw": r.text}

    def sleep(self) -> float:
        t0 = time.perf_counter()
        with httpx.Client(timeout=180.0) as client:
            r = client.post(f"{self.base_url}/sleep?level=1&mode=abort")
            r.raise_for_status()
        self.is_asleep = True
        return round(time.perf_counter() - t0, 4)

    def wake(self) -> float:
        t0 = time.perf_counter()
        with httpx.Client(timeout=180.0) as client:
            r = client.post(f"{self.base_url}/wake_up")
            r.raise_for_status()
        self.is_asleep = False
        return round(time.perf_counter() - t0, 4)
