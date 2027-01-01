"""Stock SGLang 1.0+ inference engine.

Uses strictly stock `sglang.launch_server` (zero custom worker code):
- `--enable-memory-saver --enable-weights-cpu-backup` for GPU VRAM yield/restore
- Private `--admin-api-key` for management endpoints (never exposed to the agent)
- `/begin_weight_update` -> `/update_weights_from_tensor` (CUDA IPC + atomic Radix cache flush)
  -> `/end_weight_update` supporting both bf16 and blockwise FP8 linear layers.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import time
from pathlib import Path
from typing import Any

import httpx
import torch

from lwsp.inference.base import (
    SubprocessEngine,
    extract_tp_size_arg,
    preparing_weights,
)
from lwsp.store.lora import TARGET_MODULES


def _venv_cuda_lib_dirs(python_bin: str) -> list[str]:
    """Locate pip-installed NVIDIA CUDA library dirs (e.g. cu13/lib) in `python_bin`'s environment.

    Ensures `LD_PRELOAD` (such as `torch_memory_saver`) in spawned SGLang scheduler
    subprocesses resolves `libcudart.so.13` even on CUDA 12.x host/container images.
    """
    roots: list[Path] = []
    for candidate in (Path(python_bin).parent.parent, Path(python_bin).resolve().parent.parent):
        if candidate not in roots:
            roots.append(candidate)
    dirs: list[str] = []
    seen: set[str] = set()
    for root in roots:
        for pattern in (
            "lib/python*/site-packages/nvidia/*/lib",
            "lib64/python*/site-packages/nvidia/*/lib",
        ):
            for d in sorted(root.glob(pattern)):
                s = str(d)
                if d.is_dir() and s not in seen:
                    seen.add(s)
                    dirs.append(s)
    return dirs


_LORA_LOADER = "lwsp.inference.sglang_ext.load_weights"


class SGLangEngine(SubprocessEngine):
    name = "sglang"

    def __init__(self, model_path: str, **kwargs: Any):
        super().__init__(model_path, **kwargs)
        # Hex-only token avoids leading `-` characters that argparse parses as a CLI flag.
        self._admin_key = secrets.token_hex(24)

    @property
    def _admin_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._admin_key}"}

    def start(self) -> float:
        env = os.environ.copy()
        venv_bin = str(Path(self.python_bin).parent)
        env["PATH"] = f"{venv_bin}:/usr/local/cuda/bin:{env.get('PATH', '')}"
        if Path("/usr/local/cuda").exists():
            env.setdefault("CUDA_HOME", "/usr/local/cuda")
        cuda_lib_dirs = _venv_cuda_lib_dirs(self.python_bin)
        if cuda_lib_dirs:
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(cuda_lib_dirs + ([existing_ld] if existing_ld else []))
        env["SGLANG_ADMIN_API_KEY"] = self._admin_key

        cmd = [
            self.python_bin,
            "-m",
            "sglang.launch_server",
            "--model-path",
            self.model_path,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--mem-fraction-static",
            str(self.mem_fraction),
            "--enable-memory-saver",
            "--enable-weights-cpu-backup",
            "--admin-api-key",
            self._admin_key,
        ]
        if self.dtype and self.dtype != "auto":
            cmd.extend(["--dtype", self.dtype])
        if self.tp_size > 1 and extract_tp_size_arg(self.extra_args) is None:
            cmd.extend(["--tp-size", str(self.tp_size)])
        if self.context_length is not None:
            cmd.extend(["--context-length", str(self.context_length)])
        if self.lora_slots:
            # The live version takes one of SGLang's slots
            cmd.extend(["--enable-lora", "--max-device-loras", str(self.lora_slots + 1)])
            cmd.extend(["--max-lora-rank", str(self.lora_rank), "--lora-target-modules", *TARGET_MODULES])
            cmd.extend(["--custom-weight-loader", _LORA_LOADER])
        cmd.extend(self.extra_args)

        t_ready = self._launch(cmd, env)
        # Startup leaves cached prompts behind, which make the first replies differ slightly from later ones.
        with contextlib.suppress(httpx.HTTPError):
            httpx.post(f"{self.base_url}/flush_cache", params={"timeout": 10}, headers=self._admin_headers, timeout=30.0)
        self.context_limit = self._read_context_limit("/server_info", lambda body: body["max_req_input_len"])
        return t_ready

    def push_weights(
        self,
        named_cpu_tensors: list[tuple[str, torch.Tensor]],
        *,
        chunk_size: int | None = None,
    ) -> dict[str, Any]:
        if not named_cpu_tensors:
            return {"total_s": 0.0, "n_tensors": 0}
        from sglang.srt.utils import MultiprocessingSerializer

        tp_size = extract_tp_size_arg(self.extra_args) if self.tp_size == 1 else self.tp_size
        tp_size = tp_size or self.tp_size
        eff_chunk = chunk_size if chunk_size is not None else (2 if tp_size > 1 else 4)

        t0 = time.perf_counter()
        t_ipc = 0.0
        t_http = 0.0
        with httpx.Client(timeout=120.0) as client:
            # After heavy use SGLang holds nearly all GPU memory, which leaves no room to stage weights.
            # Flushing hands the unused part back. A failed flush is not fatal: the push may still fit.
            try:
                client.post(f"{self.base_url}/flush_cache", params={"timeout": 10}, headers=self._admin_headers)
            except httpx.HTTPError:
                pass
            rb = client.post(
                f"{self.base_url}/begin_weight_update",
                headers=self._admin_headers,
                json={},
            )
            if rb.status_code >= 400:
                raise RuntimeError(f"SGLang begin_weight_update HTTP {rb.status_code}: {rb.text}")

            try:
                # Never split an FP8 weight and its `_scale_inv` partner across chunks.
                by_name = dict(named_cpu_tensors)
                batches: list[list[tuple[str, torch.Tensor]]] = []
                done: set[str] = set()
                for name, _ in named_cpu_tensors:
                    if name in done:
                        continue
                    partner = name.removesuffix("_scale_inv") if name.endswith("_scale_inv") else f"{name}_scale_inv"
                    if partner != name and partner in by_name and partner not in done:
                        owner, scale = (partner, name) if name.endswith("_scale_inv") else (name, partner)
                        group = [(owner, by_name[owner]), (scale, by_name[scale])]
                        done.update((owner, scale))
                    else:
                        group = [(name, by_name[name])]
                        done.add(name)
                    if not batches or len(batches[-1]) + len(group) > eff_chunk:
                        batches.append([])
                    batches[-1].extend(group)

                n_chunks = len(batches)
                for ci, batch in enumerate(batches):
                    is_last = ci == n_chunks - 1
                    per_rank_gpu_pairs: list[list[tuple[str, torch.Tensor]]] = []
                    try:
                        tb = time.perf_counter()
                        with preparing_weights(first=ci == 0):
                            for rank in range(tp_size):
                                device = f"cuda:{rank}"
                                per_rank_gpu_pairs.append(
                                    [
                                        (name, cpu_t.to(device, non_blocking=False).contiguous())
                                        for name, cpu_t in batch
                                    ]
                                )
                            for rank in range(tp_size):
                                torch.cuda.synchronize(rank)
                            serialized_ranks = [
                                MultiprocessingSerializer.serialize(pairs, output_str=True)
                                for pairs in per_rank_gpu_pairs
                            ]
                        t_ipc += time.perf_counter() - tb

                        th = time.perf_counter()
                        r = client.post(
                            f"{self.base_url}/update_weights_from_tensor",
                            headers=self._admin_headers,
                            json={
                                "serialized_named_tensors": serialized_ranks,
                                "flush_cache": is_last,
                                "abort_all_requests": ci == 0,
                                **({"load_format": _LORA_LOADER} if self.lora_slots else {}),
                            },
                        )
                        if r.status_code >= 400:
                            raise RuntimeError(
                                f"SGLang update_weights_from_tensor HTTP {r.status_code}: {r.text}"
                            )
                        body = r.json()
                        if not body.get("success", False):
                            raise RuntimeError(f"SGLang update_weights_from_tensor failed: {body}")
                        t_http += time.perf_counter() - th
                    finally:
                        per_rank_gpu_pairs.clear()
                        torch.cuda.ipc_collect()
                        for rank in range(tp_size):
                            with torch.cuda.device(rank):
                                torch.cuda.empty_cache()
            finally:
                re_ = client.post(
                    f"{self.base_url}/end_weight_update",
                    headers=self._admin_headers,
                    json={},
                )
                if re_.status_code >= 400:
                    raise RuntimeError(f"SGLang end_weight_update HTTP {re_.status_code}: {re_.text}")

        return {
            "total_s": round(time.perf_counter() - t0, 4),
            "ipc_h2d_s": round(t_ipc, 4),
            "http_update_s": round(t_http, 4),
            "n_tensors": len(named_cpu_tensors),
            "tp_size": tp_size,
        }

    def _lora_call(self, action: str, payload: dict[str, str]) -> None:
        r = httpx.post(
            f"{self.base_url}/{action}_lora_adapter", headers=self._admin_headers, json=payload, timeout=120.0
        )
        if r.status_code >= 400 or not r.json().get("success", False):
            raise RuntimeError(f"SGLang could not {action} the LoRA (HTTP {r.status_code}): {r.text[:500]}")

    def load_lora(self, name: str, path: Path) -> None:
        self._lora_call("load", {"lora_name": name, "lora_path": str(path)})

    def unload_lora(self, name: str) -> None:
        self._lora_call("unload", {"lora_name": name})

    def lora_model(self, name: str) -> str:
        return f"lwsp:{name}"

    def flush_cache(self) -> dict[str, Any]:
        with httpx.Client(timeout=60.0) as client:
            r = client.post(f"{self.base_url}/flush_cache", headers=self._admin_headers)
            r.raise_for_status()
            return {"success": True, "detail": r.text.strip()}

    def sleep(self) -> float:
        t0 = time.perf_counter()
        with httpx.Client(timeout=180.0) as client:
            r = client.post(
                f"{self.base_url}/release_memory_occupation",
                headers=self._admin_headers,
                json={},
            )
            r.raise_for_status()
        self.is_asleep = True
        return round(time.perf_counter() - t0, 4)

    def wake(self) -> float:
        t0 = time.perf_counter()
        with httpx.Client(timeout=180.0) as client:
            r = client.post(
                f"{self.base_url}/resume_memory_occupation",
                headers=self._admin_headers,
                json={},
            )
            r.raise_for_status()
        self.is_asleep = False
        return round(time.perf_counter() - t0, 4)
