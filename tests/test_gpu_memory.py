"""Not waking or sleeping when the model would not fit."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lwsp.server.app import create_app
from lwsp.server.gpu_guard import GPUGuard
from lwsp.types import GPUProcessInfo, GPUStatus
from tests.helpers import make_state


class _BusyGPUGuard(GPUGuard):
    """Simulates a stray background GPU process blocking wake."""

    def __init__(self, *, free_mb: float, total_mb: float = 23000.0, stray_pid: int = 99999):
        super().__init__()
        self._free = free_mb
        self._total = total_mb
        self._stray_pid = stray_pid

    def snapshot(self) -> GPUStatus:
        used = self._total - self._free
        procs = []
        if self._free < 5000:
            procs.append(GPUProcessInfo(pid=self._stray_pid, used_mb=17500.0, cmd="python stray_probe.py"))
        return GPUStatus(
            available=True,
            device_name="Mock L4",
            total_mb=self._total,
            used_mb=used,
            free_mb=self._free,
            processes=procs,
        )


def test_nvml_vram_guard_blocks_oom_wake(tmp_path: Path) -> None:
    guard = _BusyGPUGuard(free_mb=1800.0, total_mb=23000.0, stray_pid=42424)
    state, _ = make_state(tmp_path, gpu_guard=guard)
    state.awake_vram_mb = 19000.0
    state.engine.is_asleep = True
    app = create_app(state)
    client = TestClient(app)

    r = client.post("/lwsp/wake", json={"force": False})
    assert r.status_code == 409
    assert "42424" in r.text
    assert state.engine.is_asleep is True

    # Force wake overrides guard
    r_force = client.post("/lwsp/wake", json={"force": True})
    assert r_force.status_code == 200
    assert state.engine.is_asleep is False


async def test_sleep_clears_base_tensor_cache_when_host_ram_is_tight(tmp_path: Path, monkeypatch) -> None:
    import types

    import psutil

    state, _ = make_state(tmp_path)
    # Populate the base-tensor cache
    state.store.base_index.get_tensor("lm_head.weight")
    assert state.store.base_index.cache_bytes > 0

    state.awake_vram_mb = 16000.0  # 16 GB offload -> threshold 24 GB
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=8 * 1024**3))
    await state.sleep_engine()
    assert state.store.base_index.cache_bytes == 0


async def test_multi_gpu_guard_checks_every_visible_gpu_and_allows_worker_children(tmp_path: Path, monkeypatch) -> None:
    import types

    import psutil

    from lwsp.server.gpu_guard import VRAMGuardError

    # Simulate a 4-GPU host with CUDA_VISIBLE_DEVICES=1,2 where GPU 2 gets hogged by a stray process
    gpu_state = {
        1: {"used_gb": 65.0, "procs": [(10001, 65.0)]},
        2: {"used_gb": 65.0, "procs": [(10002, 65.0)]},
    }

    class _FakeNVML:
        @staticmethod
        def nvmlInit():
            return None

        @staticmethod
        def nvmlDeviceGetCount():
            return 4

        @staticmethod
        def nvmlDeviceGetHandleByIndex(idx: int):
            return idx

        @staticmethod
        def nvmlDeviceGetName(handle: int):
            return b"NVIDIA H100"

        @staticmethod
        def nvmlDeviceGetMemoryInfo(handle: int):
            total = 80 * 1024**3
            used = int(gpu_state[handle]["used_gb"] * 1024**3)
            return types.SimpleNamespace(total=total, used=used, free=total - used)

        @staticmethod
        def nvmlDeviceGetComputeRunningProcesses(handle: int):
            return [
                types.SimpleNamespace(pid=pid, usedGpuMemory=int(gb * 1024**3))
                for pid, gb in gpu_state[handle]["procs"]
            ]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    guard = GPUGuard()
    guard._nvml = _FakeNVML
    guard._inited = True

    state, _ = make_state(tmp_path, gpu_guard=guard)
    monkeypatch.setattr(type(state.engine), "pid", property(lambda self: 10000))

    class _FakeProc:
        def __init__(self, pid: int):
            self.pid = pid

        def children(self, recursive: bool = False):
            if self.pid == 10000:
                return [types.SimpleNamespace(pid=10001), types.SimpleNamespace(pid=10002)]
            return []

        def cmdline(self):
            return ["python", f"proc_{self.pid}.py"]

    monkeypatch.setattr(psutil, "Process", _FakeProc)

    # Child TP worker PIDs (10001, 10002) are recognized as allowed engine processes
    allowed = state._allowed_vram_pids()
    assert {10000, 10001, 10002}.issubset(allowed)

    # Record awake VRAM across both visible GPUs
    state.record_awake_vram()
    snap = guard.snapshot()
    assert snap.device_name == "2x NVIDIA H100"
    assert [d.index for d in snap.devices] == [1, 2]
    assert state.awake_vram_by_gpu == {1: 66560.0, 2: 66560.0}

    # Sleep frees both GPUs down to 5 GB each (during adapter.sleep()), then a stray process grabs 70 GB on GPU 2 ONLY
    orig_sleep = state.engine.sleep

    def _sleep_and_drop_vram() -> float:
        dt = orig_sleep()
        gpu_state[1] = {"used_gb": 5.0, "procs": [(10001, 5.0)]}
        gpu_state[2] = {"used_gb": 5.0, "procs": [(10002, 5.0)]}
        return dt

    monkeypatch.setattr(state.engine, "sleep", _sleep_and_drop_vram)
    await state.sleep_engine()
    assert state.asleep_vram_by_gpu == {1: 5120.0, 2: 5120.0}

    gpu_state[2] = {"used_gb": 75.0, "procs": [(10002, 5.0), (99999, 70.0)]}
    with pytest.raises(VRAMGuardError, match="GPU 2") as exc_info:
        await state.wake_engine()
    assert "PID 99999" in str(exc_info.value)
    assert "PID 10002" not in str(exc_info.value)

    # Clearing GPU 2 allows clean wake
    gpu_state[2] = {"used_gb": 5.0, "procs": [(10002, 5.0)]}
    await state.wake_engine()
    assert state.engine.is_asleep is False


def test_sleep_is_refused_when_the_model_does_not_fit_in_ram(tmp_path: Path, monkeypatch) -> None:
    import psutil

    state, base = make_state(tmp_path)
    assert state.store.base_index.served_bytes() == sum(t.numel() * min(t.element_size(), 2) for t in base.values())
    client = TestClient(create_app(state))
    ram = psutil.virtual_memory()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: ram._replace(available=100 * 1024**2))
    r = client.post("/lwsp/sleep")
    assert r.status_code == 503 and "still running" in r.json()["detail"]
    assert not state.engine.is_asleep and client.get("/lwsp/status").json()["engine_state"] == "awake"

    monkeypatch.setattr(psutil, "virtual_memory", lambda: ram._replace(available=8 * 1024**3))
    assert client.post("/lwsp/sleep").status_code == 200
