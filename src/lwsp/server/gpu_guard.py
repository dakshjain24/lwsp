"""NVML GPU memory inspection & wake pre-flight guard (single-GPU and multi-GPU TP).

Prevents OOM crashes when waking a sleeping inference engine while a stray GPU
process is still holding VRAM on any visible GPU. Degrades gracefully on
CPU-only/macOS environments.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from lwsp.errors import EngineError
from lwsp.types import GPUDeviceStatus, GPUProcessInfo, GPUStatus


class VRAMGuardError(EngineError):
    """Raised when waking would OOM due to another process holding GPU memory."""

    status_code = 409

    def __init__(self, message: str, gpu: GPUStatus):
        super().__init__(message)
        self.gpu = gpu


def _format_offenders(processes: list[GPUProcessInfo], allowed: set[int]) -> str:
    offenders = [p for p in processes if p.pid not in allowed and p.used_mb > 100.0]
    if not offenders:
        return "unknown process(es)"
    return ", ".join(
        f"PID {p.pid} ({p.cmd or 'unknown'}, {p.used_mb / 1024:.1f} GB)" for p in offenders
    )


class GPUGuard:
    def __init__(
        self,
        device_index: int | None = None,
        *,
        device_indices: Sequence[int] | None = None,
    ):
        self.device_index = device_index if device_index is not None else 0
        if device_indices is not None:
            self._explicit_indices: list[int] | None = [int(i) for i in device_indices]
        elif device_index is not None:
            self._explicit_indices = [int(device_index)]
        else:
            self._explicit_indices = None
        self._nvml: Any = None
        self._inited = False

    def _ensure_nvml(self) -> bool:
        if self._inited:
            return self._nvml is not None
        self._inited = True
        try:
            import pynvml  # provided by nvidia-ml-py

            pynvml.nvmlInit()
            self._nvml = pynvml
            return True
        except Exception:
            self._nvml = None
            return False

    def _resolve_handles(self, nvml: Any) -> list[tuple[int, Any]]:
        if self._explicit_indices is not None:
            return [(idx, nvml.nvmlDeviceGetHandleByIndex(idx)) for idx in self._explicit_indices]
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        if vis is not None:
            tokens = [tok.strip() for tok in vis.split(",") if tok.strip()]
            if not tokens or tokens == ["-1"] or tokens == ["NoDevFiles"]:
                return []
            out: list[tuple[int, Any]] = []
            for tok in tokens:
                if tok.isdigit():
                    idx = int(tok)
                    out.append((idx, nvml.nvmlDeviceGetHandleByIndex(idx)))
                else:
                    handle = nvml.nvmlDeviceGetHandleByUUID(tok)
                    idx = int(nvml.nvmlDeviceGetIndex(handle))
                    out.append((idx, handle))
            return out
        count = int(nvml.nvmlDeviceGetCount())
        return [(idx, nvml.nvmlDeviceGetHandleByIndex(idx)) for idx in range(count)]

    def _snapshot_handle(self, nvml: Any, idx: int, handle: Any, psutil_mod: Any) -> GPUDeviceStatus:
        name = nvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="ignore")
        mem = nvml.nvmlDeviceGetMemoryInfo(handle)
        procs: list[GPUProcessInfo] = []
        try:
            for p in nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                cmd = ""
                if psutil_mod is not None:
                    try:
                        cmd = " ".join(psutil_mod.Process(p.pid).cmdline())[:120]
                    except Exception:
                        pass
                procs.append(
                    GPUProcessInfo(
                        pid=int(p.pid),
                        used_mb=round((p.usedGpuMemory or 0) / (1024**2), 1),
                        cmd=cmd,
                    )
                )
        except Exception:
            pass
        return GPUDeviceStatus(
            index=idx,
            device_name=str(name),
            total_mb=round(mem.total / (1024**2), 1),
            used_mb=round(mem.used / (1024**2), 1),
            free_mb=round(mem.free / (1024**2), 1),
            processes=procs,
        )

    def snapshot(self) -> GPUStatus:
        if not self._ensure_nvml():
            return GPUStatus(available=False)
        nvml = self._nvml
        try:
            try:
                import psutil as psutil_mod
            except Exception:
                psutil_mod = None
            handles = self._resolve_handles(nvml)
            if not handles:
                return GPUStatus(available=False)
            devices = [self._snapshot_handle(nvml, idx, h, psutil_mod) for idx, h in handles]
            if len(devices) == 1:
                d = devices[0]
                return GPUStatus(
                    available=True,
                    device_name=d.device_name,
                    total_mb=d.total_mb,
                    used_mb=d.used_mb,
                    free_mb=d.free_mb,
                    processes=list(d.processes),
                    devices=devices,
                )
            names = {d.device_name for d in devices}
            agg_name = f"{len(devices)}x {next(iter(names))}" if len(names) == 1 else f"{len(devices)} GPUs"
            merged_by_pid: dict[int, GPUProcessInfo] = {}
            for d in devices:
                for p in d.processes:
                    prev = merged_by_pid.get(p.pid)
                    if prev is None:
                        merged_by_pid[p.pid] = p.model_copy()
                    else:
                        prev.used_mb = round(prev.used_mb + p.used_mb, 1)
                        if not prev.cmd and p.cmd:
                            prev.cmd = p.cmd
            return GPUStatus(
                available=True,
                device_name=agg_name,
                total_mb=round(sum(d.total_mb for d in devices), 1),
                used_mb=round(sum(d.used_mb for d in devices), 1),
                free_mb=round(sum(d.free_mb for d in devices), 1),
                processes=list(merged_by_pid.values()),
                devices=devices,
            )
        except Exception:
            return GPUStatus(available=False)

    def check_clear_for_wake(
        self,
        *,
        required_free_mb: float,
        allowed_pids: set[int] | None = None,
        required_free_by_gpu: dict[int, float] | None = None,
    ) -> GPUStatus:
        """Raise VRAMGuardError if any monitored GPU lacks sufficient free VRAM to wake."""
        status = self.snapshot()
        if not status.available:
            return status

        allowed = allowed_pids or set()
        if status.devices:
            n_dev = len(status.devices)
            fallback_per_gpu = required_free_mb / n_dev if required_free_mb > 0 else 0.0
            for dev in status.devices:
                req = (
                    required_free_by_gpu.get(dev.index, fallback_per_gpu)
                    if required_free_by_gpu
                    else fallback_per_gpu
                )
                if req <= 0 or dev.free_mb >= req:
                    continue
                offender_str = _format_offenders(dev.processes, allowed)
                raise VRAMGuardError(
                    f"Cannot wake inference engine: GPU {dev.index} has only "
                    f"{dev.free_mb / 1024:.1f} GB free (need ~{req / 1024:.1f} GB). "
                    f"Occupied by: {offender_str}. Stop the process or call wake(force=True).",
                    gpu=status,
                )
            return status

        if required_free_mb <= 0 or status.free_mb >= required_free_mb:
            return status
        offender_str = _format_offenders(status.processes, allowed)
        raise VRAMGuardError(
            f"Cannot wake inference engine: GPU {self.device_index} has only "
            f"{status.free_mb / 1024:.1f} GB free (need ~{required_free_mb / 1024:.1f} GB). "
            f"Occupied by: {offender_str}. Stop the process or call wake(force=True).",
            gpu=status,
        )
