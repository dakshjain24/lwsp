"""Unit tests for inference engine adapters."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from lwsp.inference import base as base_mod
from lwsp.inference import sglang as sglang_mod
from lwsp.inference.base import WeightsNotSentError
from lwsp.inference.sglang import SGLangEngine


def test_sglang_admin_key_is_hex_and_never_starts_with_dash() -> None:
    keys = set()
    for _ in range(128):
        engine = SGLangEngine("Qwen/Qwen3-8B")
        key = engine._admin_key
        assert re.fullmatch(r"[0-9a-f]{48}", key) is not None
        assert not key.startswith("-")
        assert engine._admin_headers == {"Authorization": f"Bearer {key}"}
        keys.add(key)
    assert len(keys) == 128


def test_sglang_start_passes_argparse_safe_admin_key(tmp_path: Path, monkeypatch) -> None:
    proc = Mock(pid=4321)
    popen = Mock(return_value=proc)
    wait = Mock(return_value=1.25)
    monkeypatch.setattr(base_mod.subprocess, "Popen", popen)
    monkeypatch.setattr(base_mod, "wait_for_http_health", wait)

    engine = SGLangEngine("Qwen/Qwen3-8B", log_path=tmp_path / "sglang.log")
    elapsed = engine.start()
    try:
        assert elapsed == 1.25
        cmd = popen.call_args.args[0]
        env = popen.call_args.kwargs["env"]
        idx = cmd.index("--admin-api-key")
        cli_key = cmd[idx + 1]
        assert cli_key == engine._admin_key
        assert env["SGLANG_ADMIN_API_KEY"] == engine._admin_key
        assert not cli_key.startswith("-")

        # Verify argparse accepts `--admin-api-key <key>` without treating the key as a flag.
        parser = argparse.ArgumentParser()
        parser.add_argument("--admin-api-key", required=True)
        parsed, _ = parser.parse_known_args(cmd[3:])
        assert parsed.admin_api_key == engine._admin_key
    finally:
        if engine._log_fp is not None:
            engine._log_fp.close()
            engine._log_fp = None


def test_vllm_and_sglang_start_pass_tp_size_without_duplicating_extra_args(tmp_path: Path, monkeypatch) -> None:
    from lwsp.inference.vllm import VLLMEngine

    for cls, flag in (
        (VLLMEngine, "--tensor-parallel-size"),
        (SGLangEngine, "--tp-size"),
    ):
        popen = Mock(return_value=Mock(pid=1234))
        monkeypatch.setattr(base_mod.subprocess, "Popen", popen)
        monkeypatch.setattr(base_mod, "wait_for_http_health", Mock(return_value=0.5))

        # tp_size=2 appends the name-specific TP flag
        engine = cls("Qwen/Qwen3-72B", tp_size=2, log_path=tmp_path / f"{cls.name}_2.log")
        try:
            engine.start()
            cmd = popen.call_args.args[0]
            assert flag in cmd and cmd[cmd.index(flag) + 1] == "2"
        finally:
            if engine._log_fp is not None:
                engine._log_fp.close()

        # Explicit TP flag in extra_args is respected and not duplicated
        popen.reset_mock()
        ad2 = cls("Qwen/Qwen3-72B", tp_size=4, extra_args=[f"{flag}=4"], log_path=tmp_path / f"{cls.name}_4.log")
        try:
            ad2.start()
            cmd2 = popen.call_args.args[0]
            assert sum(1 for a in cmd2 if a == flag or a.startswith(f"{flag}=")) == 1
        finally:
            if ad2._log_fp is not None:
                ad2._log_fp.close()


def test_sglang_push_weights_multi_gpu_serializes_per_rank(tmp_path: Path, monkeypatch) -> None:
    import contextlib
    import json
    import sys
    import types

    import httpx
    import torch

    staged_devices: list[str] = []
    synced_ranks: list[int] = []
    emptied_ranks: list[int] = []
    http_payloads: list[dict] = []

    class _FakeSerializer:
        @staticmethod
        def serialize(pairs, output_str=True):
            assert output_str is True
            return json.dumps([{"name": n, "dev": d} for n, d in pairs])

    fake_srt_utils = types.ModuleType("sglang.srt.utils")
    fake_srt_utils.MultiprocessingSerializer = _FakeSerializer
    fake_srt = types.ModuleType("sglang.srt")
    fake_srt.utils = fake_srt_utils
    fake_sglang = types.ModuleType("sglang")
    fake_sglang.srt = fake_srt
    monkeypatch.setitem(sys.modules, "sglang", fake_sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", fake_srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", fake_srt_utils)

    class _FakeTensor:
        def __init__(self, tag: str):
            self.tag = tag

        def to(self, device, non_blocking=False):
            staged_devices.append(str(device))
            return _FakeTensor(str(device))

        def contiguous(self):
            return self.tag

    active_rank = {"rank": 0}

    @contextlib.contextmanager
    def _fake_device(rank: int):
        prev = active_rank["rank"]
        active_rank["rank"] = rank
        try:
            yield
        finally:
            active_rank["rank"] = prev

    monkeypatch.setattr(torch.cuda, "synchronize", lambda rank=0: synced_ranks.append(int(rank)))
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied_ranks.append(active_rank["rank"]))

    paths: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/begin_weight_update":
            return httpx.Response(200, json={"success": True})
        if request.url.path == "/update_weights_from_tensor":
            body = json.loads(request.content)
            http_payloads.append(body)
            return httpx.Response(200, json={"success": True})
        if request.url.path == "/end_weight_update":
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_client = httpx.Client
    monkeypatch.setattr(sglang_mod.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))

    engine = SGLangEngine("Qwen/Qwen3-72B", tp_size=2)
    info = engine.push_weights([("w1", _FakeTensor("cpu")), ("w2", _FakeTensor("cpu")), ("w3", _FakeTensor("cpu"))])

    assert info["n_tensors"] == 3
    assert info["tp_size"] == 2
    # GPU memory is freed before any weight is staged, and a failed flush (404 here) doesn't stop the push
    assert paths[:2] == ["/flush_cache", "/begin_weight_update"]
    # Default chunk_size drops to 2 on tp_size > 1 -> 2 chunks (2 + 1)
    assert len(http_payloads) == 2
    assert http_payloads[0]["abort_all_requests"] is True and http_payloads[0]["flush_cache"] is False
    assert http_payloads[1]["abort_all_requests"] is False and http_payloads[1]["flush_cache"] is True
    # Every chunk sends one serialized payload per TP rank (cuda:0 and cuda:1)
    for payload in http_payloads:
        assert len(payload["serialized_named_tensors"]) == 2
        rank0 = json.loads(payload["serialized_named_tensors"][0])
        rank1 = json.loads(payload["serialized_named_tensors"][1])
        assert all(item["dev"] == "cuda:0" for item in rank0)
        assert all(item["dev"] == "cuda:1" for item in rank1)
    assert synced_ranks == [0, 1, 0, 1]
    assert emptied_ranks == [0, 1, 0, 1]
    assert set(staged_devices) == {"cuda:0", "cuda:1"}

    # Out of memory before the first batch is sent: the model is unchanged. After it, it may be half edited.
    class _TooBig(_FakeTensor):
        def to(self, device, non_blocking=False):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    fits, too_big = _FakeTensor("cpu"), _TooBig("cpu")
    http_payloads.clear()
    with pytest.raises(WeightsNotSentError, match="lower --mem-fraction. CUDA out of memory"):
        engine.push_weights([("w1", too_big)])
    assert not http_payloads and paths[-1] == "/end_weight_update"
    with pytest.raises(torch.cuda.OutOfMemoryError):
        engine.push_weights([("w1", fits), ("w2", fits), ("w3", too_big)])
    assert len(http_payloads) == 1


def test_sglang_start_prepends_venv_nvidia_cuda_lib_dirs_to_ld_library_path(tmp_path: Path, monkeypatch) -> None:
    venv = tmp_path / "venv"
    py_bin = venv / "bin" / "python"
    py_bin.parent.mkdir(parents=True)
    py_bin.write_text("")
    cu13_lib = venv / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "lib"
    cu13_lib.mkdir(parents=True)

    popen = Mock(return_value=Mock(pid=4321))
    monkeypatch.setattr(base_mod.subprocess, "Popen", popen)
    monkeypatch.setattr(base_mod, "wait_for_http_health", Mock(return_value=0.5))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/cuda/lib64")

    engine = SGLangEngine("Qwen/Qwen3-8B", python_bin=str(py_bin), log_path=tmp_path / "sglang.log")
    try:
        engine.start()
        ld_path = popen.call_args.kwargs["env"]["LD_LIBRARY_PATH"]
        assert ld_path.split(":")[0] == str(cu13_lib)
        assert ld_path.endswith(":/usr/local/cuda/lib64")
    finally:
        if engine._log_fp is not None:
            engine._log_fp.close()


@pytest.mark.parametrize("asked", [None, 2048])
@pytest.mark.parametrize("name", ["vllm", "sglang"])
def test_context_length_is_automatic_unless_set(tmp_path, monkeypatch, name, asked) -> None:
    from types import SimpleNamespace

    import httpx

    from lwsp.inference import create_engine

    commands = []
    monkeypatch.setattr(base_mod.subprocess, "Popen", lambda cmd, **_: commands.append(cmd) or SimpleNamespace(pid=1))
    monkeypatch.setattr(base_mod, "wait_for_http_health", lambda *_a, **_k: 1.0)
    replies = {
        "/v1/models": {"data": [{"max_model_len": 60000}]},
        "/server_info": {"context_length": None, "max_req_input_len": 60000},
    }

    def get(url, **_kwargs):
        return httpx.Response(200, json=replies[httpx.URL(url).path], request=httpx.Request("GET", url))

    monkeypatch.setattr("lwsp.inference.base.httpx.get", get)
    engine = create_engine(name, str(tmp_path), context_length=asked)
    engine.log_path = tmp_path / "engine.log"
    engine.start()
    engine._log_fp.close()
    flag = {"vllm": "--max-model-len", "sglang": "--context-length"}[name]
    if name == "sglang" and asked is None:
        assert flag not in commands[0]
    else:
        assert commands[0][commands[0].index(flag) + 1] == ("auto" if asked is None else "2048")
    assert engine.context_limit == 60000  # the engine's own number, not the one we asked for

    replies.clear()  # an engine that doesn't report a limit must still start
    monkeypatch.setattr("lwsp.inference.base.httpx.get", lambda url, **_: httpx.Response(404, request=httpx.Request("GET", url)))
    engine.start()
    engine._log_fp.close()
    assert engine.context_limit == asked
