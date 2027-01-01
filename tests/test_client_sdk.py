"""End-to-end tests for the `import lwsp` Python client SDK."""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from lwsp.client import Client
from lwsp.server.app import create_app
from lwsp.types import low_rank, raw, rows
from tests.helpers import make_state, sdk_edit


def test_python_sdk_full_workflow(tmp_path: Path) -> None:
    state, base = make_state(tmp_path)
    app = create_app(state)
    tc = TestClient(app)
    sdk = Client(base_url="http://testserver", http_client=tc)

    st0 = sdk.status()
    assert st0.active_ckpt_id == 0
    assert st0.active_ref == "#0"

    # Dose-response sweep using from_ref="base"
    for alpha in (0.5, 1.0, 2.0):
        rec = sdk_edit(sdk,
            {"lm_head.weight": rows([7], torch.ones((1, 16)) * alpha)},
            from_ref="base",
            note=f"alpha={alpha}",
        )
        assert rec.parent == "#0"
    assert sdk.status().active_ckpt_id == 3

    # Tag the #2 winner and add a low-rank edit on top of #2
    sdk.tag("alpha_1", "#2")
    rec4 = sdk_edit(sdk,
        {"model.layers.0.mlp.down_proj.weight": low_rank(torch.ones((16, 2)) * 0.1, torch.ones((32, 2)) * 0.1)},
        from_ref="alpha_1",
        note="alpha1 + mlp",
    )
    assert rec4.id == 4
    d = sdk.diff("#4", "base")
    assert set(d.keys()) == {"lm_head.weight", "model.layers.0.mlp.down_proj.weight"}

    # Raw FP8 override
    new_fp8 = torch.zeros_like(base["model.layers.1.mlp.down_proj.weight"])
    rec5 = sdk_edit(sdk, {"model.layers.1.mlp.down_proj.weight": raw(new_fp8)})
    assert rec5.touched_tensors["model.layers.1.mlp.down_proj.weight"].kind == "raw"

    # Sleep -> checkout auto-wakes cleanly
    assert sdk.sleep() >= 0.0
    assert state.engine.is_asleep is True
    assert sdk.serve("alpha_1").live == "#2"
    assert state.engine.is_asleep is False

    # Export checkpoint
    out = sdk.export(tmp_path / "exported_alpha1", ref="alpha_1", standalone=False)
    assert (out / "model.safetensors.index.json").exists()
    assert (out / "lwsp_edits.safetensors").exists()


def test_load_hf_pins_resolved_checkpoint(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    state, _ = make_state(tmp_path)
    sdk = Client(base_url="http://testserver", http_client=TestClient(create_app(state)))
    sdk_edit(sdk, {"lm_head.weight": rows([1], torch.ones((1, 16)))})
    expected = state.engine.weights["lm_head.weight"].clone()

    def load(*args, **kwargs):
        sdk.serve("base")
        model = torch.nn.Module()
        model.lm_head = torch.nn.Linear(16, expected.shape[0], bias=False, dtype=expected.dtype)
        return model

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: None),
    ))
    model, _ = sdk.load_hf(auto_sleep=False)
    assert state.store.active_id == 0
    assert torch.equal(model.lm_head.weight, expected)


def test_load_hf_disables_hub_kernels_by_default_and_respects_override(tmp_path, monkeypatch):
    import os
    import sys
    from types import SimpleNamespace

    state, _ = make_state(tmp_path)
    sdk = Client(base_url="http://testserver", http_client=TestClient(create_app(state)))
    seen: list[str | None] = []

    def load(*args, **kwargs):
        seen.append(os.environ.get("USE_HUB_KERNELS"))
        return torch.nn.Module()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: None),
    ))

    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    sdk.load_hf(auto_sleep=False)
    assert seen[-1] == "0"

    monkeypatch.setenv("USE_HUB_KERNELS", "1")
    sdk.load_hf(auto_sleep=False)
    assert seen[-1] == "1"


def test_weight_zero_sleep_replays_all_delta_kinds(tmp_path: Path) -> None:
    import pytest

    import lwsp

    state, base = make_state(tmp_path)
    sdk = Client(base_url="http://testserver", http_client=TestClient(create_app(state)))
    assert hasattr(lwsp, "weight")
    assert not hasattr(lwsp, "check")

    # 1. Base checkpoint (#0)
    w_base = sdk.weight("lm_head.weight")
    assert torch.equal(w_base, base["lm_head.weight"])
    assert state.engine.sleep_count == 0
    assert state.engine.is_asleep is False

    # 2. Row-sparse, low-rank, dense, and FP8 raw edits on separate checkpoints/tensors
    sdk_edit(sdk, {"lm_head.weight": rows([3], torch.ones((1, 16)) * 2.0)}, tag="v1", note="row3")
    u = torch.ones((16, 2)) * 0.25
    v = torch.ones((32, 2)) * 0.5
    sdk_edit(sdk, {"model.layers.0.mlp.down_proj.weight": low_rank(u, v)}, note="lr")
    dense_delta = torch.full_like(base["model.norm.weight"], 0.125, dtype=torch.float32)
    sdk_edit(sdk, {"model.norm.weight": dense_delta}, note="dense")
    raw_override = torch.zeros_like(base["model.layers.1.mlp.down_proj.weight"])
    sdk_edit(sdk, {"model.layers.1.mlp.down_proj.weight": raw(raw_override)}, note="raw_fp8")

    # Current checkpoint matches live adapter weights bit-for-bit across all 4 kinds
    for name in (
        "lm_head.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.norm.weight",
        "model.layers.1.mlp.down_proj.weight",
    ):
        got = sdk.weight(name)
        expected = state.engine.weights[name]
        assert got.dtype == expected.dtype
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8)), f"mismatch on {name}"

    # Historical refs ("base", tag, "#N") work independently without changing active checkpoint
    assert torch.equal(sdk.weight("lm_head.weight", ref="base"), base["lm_head.weight"])
    assert torch.equal(sdk.weight("model.layers.0.mlp.down_proj.weight", ref="v1"), base["model.layers.0.mlp.down_proj.weight"])
    assert not torch.equal(sdk.weight("lm_head.weight", ref="v1"), base["lm_head.weight"])

    # A raw weight-only edit sends the base scale alongside the weight.
    scale = "model.layers.1.mlp.down_proj.weight_scale_inv"
    assert torch.equal(sdk.weight(scale), base[scale])
    assert torch.equal(state.engine.weights[scale], base[scale])

    # Optional dtype conversion (both torch.dtype and str)
    w_f32 = sdk.weight("lm_head.weight", dtype=torch.float32)
    assert w_f32.dtype == torch.float32
    assert torch.equal(sdk.weight("lm_head.weight", dtype="float32"), w_f32)

    # Unknown parameter raises KeyError
    with pytest.raises(KeyError, match="Unknown model parameter"):
        sdk.weight("does.not.exist.weight")

    # Engine stayed awake the entire time (zero sleep!)
    assert state.engine.sleep_count == 0
    assert state.engine.is_asleep is False


def test_read_single_tensor_single_file_model(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from lwsp.store.format import encode_patch_to_file
    from lwsp.store.read import read_single_tensor

    model_dir = tmp_path / "single_model"
    model_dir.mkdir()
    w = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    save_file({"w.weight": w}, str(model_dir / "model.safetensors"))

    assert torch.equal(read_single_tensor(model_dir, "w.weight"), w)
    patch = tmp_path / "patch.safetensors"
    encode_patch_to_file({"w.weight": rows([1], torch.ones((1, 4)) * 3.0)}, patch)
    expected = w.float()
    expected[1] += 3.0
    assert torch.equal(read_single_tensor(model_dir, "w.weight", ckpt_file=patch), expected.to(torch.bfloat16))


def test_sleep_wake_telemetry_and_churn_hint(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("LWSP_NO_CHURN_WARN", raising=False)
    state, _ = make_state(tmp_path)
    sdk = Client(base_url="http://testserver", http_client=TestClient(create_app(state)))

    st0 = sdk.status()
    assert st0.sleep_count == 0
    assert st0.wake_count == 0
    assert st0.total_sleep_wake_s == 0.0

    # Cycles 1 & 2 (fast mock timings) stay silent; redundant sleep while asleep is a no-op
    sdk.sleep()
    sdk.sleep()  # already asleep — must not increment sleep_count
    assert sdk.status().sleep_count == 1
    sdk.wake()
    sdk.sleep()
    # Implicit auto-wake via serve counts toward wake telemetry too
    sdk_edit(sdk, {"lm_head.weight": rows([0], torch.ones((1, 16)) * 0.5)}, note="autowake")
    out, err = capsys.readouterr()
    assert out == ""
    assert "Hint" not in err

    st2 = sdk.status()
    assert st2.sleep_count == 2
    assert st2.wake_count == 2
    assert st2.total_sleep_s == 0.01
    assert st2.total_wake_s == 0.01
    assert st2.total_sleep_wake_s == 0.02

    # Cycle 3 triggers the self-correcting stderr hint (never stdout)
    sdk.sleep()
    out, err = capsys.readouterr()
    assert out == ""
    assert "[lwsp] Hint: sleep cycle #3" in err
    assert "lwsp.weight(name)" in err
    assert "/dev/shm/*.pt" in err

    # Redundant sleep while already asleep does NOT re-emit the hint
    sdk.sleep()
    _, err_repeat = capsys.readouterr()
    assert err_repeat == ""

    # warn=False suppresses the hint
    sdk.wake()
    sdk.sleep(warn=False)
    _, err_muted = capsys.readouterr()
    assert err_muted == ""

    # LWSP_NO_CHURN_WARN=1 suppresses the hint
    sdk.wake()
    monkeypatch.setenv("LWSP_NO_CHURN_WARN", "1")
    sdk.sleep()
    _, err_env = capsys.readouterr()
    assert err_env == ""


def test_sleep_churn_hint_triggers_on_cycle_2_when_slow(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("LWSP_NO_CHURN_WARN", raising=False)
    state, _ = make_state(tmp_path)

    def _slow_sleep() -> float:
        state.engine.is_asleep = True
        state.engine.sleep_count += 1
        return 6.0

    def _slow_wake() -> float:
        state.engine.is_asleep = False
        state.engine.wake_count += 1
        return 9.5

    monkeypatch.setattr(state.engine, "sleep", _slow_sleep)
    monkeypatch.setattr(state.engine, "wake", _slow_wake)
    sdk = Client(base_url="http://testserver", http_client=TestClient(create_app(state)))

    # Cycle 1: 6.0s sleep + 9.5s wake -> still silent on first sleep
    sdk.sleep()
    _, err1 = capsys.readouterr()
    assert err1 == ""
    sdk.wake()

    # Cycle 2: total_sleep_wake_s = 21.5s >= 15.0s -> warns immediately on 2nd sleep
    sdk.sleep()
    out2, err2 = capsys.readouterr()
    assert out2 == ""
    assert "[lwsp] Hint: sleep cycle #2 (21.5s spent sleeping/waking so far)." in err2
    assert sdk.status().total_sleep_wake_s == 21.5


def test_client_edit_tunnel_fallback_to_upload_and_api_key(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    app = create_app(state, api_key="top-secret")
    tc = TestClient(app)

    # Simulate an SSH tunnel on 127.0.0.1 where the server rejects the client's local path
    seen_paths: list[str] = []

    class _TunnelProxyClient:
        def request(self, method: str, path: str, **kwargs):
            seen_paths.append(path)
            if path == "/lwsp/edit":
                # Simulate remote server that cannot see client's local temp file
                kwargs = dict(kwargs)
                kwargs["json"] = {**kwargs["json"], "patch_path": "/nonexistent/remote/path.safetensors"}
            return tc.request(method, path, **kwargs)

    sdk = Client(base_url="http://127.0.0.1:18765", http_client=_TunnelProxyClient(), api_key="top-secret")
    rec1 = sdk_edit(sdk, {"lm_head.weight": rows([2], torch.ones((1, 16)))}, note="tunneled 1")
    assert rec1.id == 1
    assert seen_paths == ["/lwsp/edit", "/lwsp/edit_upload", "/lwsp/serve"]
    assert sdk._force_upload is True

    # Second call uploads directly without wasting a round-trip on /lwsp/edit
    seen_paths.clear()
    rec2 = sdk_edit(sdk, {"lm_head.weight": rows([3], torch.ones((1, 16)))}, note="tunneled 2")
    assert rec2.id == 2
    assert seen_paths == ["/lwsp/edit_upload", "/lwsp/serve"]

    # Prune through SDK works with API key too
    assert sdk.prune() == [1]


def test_client_weight_and_load_hf_clear_error_when_remote(tmp_path: Path, monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    import pytest

    state, _ = make_state(tmp_path)
    tc = TestClient(create_app(state))
    sdk = Client(base_url="https://remote.example", http_client=tc)

    real_request = sdk._request

    def _remote_ckpt_file(method: str, path: str, **kwargs):
        data = real_request(method, path, **kwargs)
        if path == "/lwsp/ckpt_file":
            data["model_path"] = "/nonexistent/remote/hf_cache/model"
        return data

    monkeypatch.setattr(sdk, "_request", _remote_ckpt_file)
    with pytest.raises(FileNotFoundError, match="not accessible on this machine"):
        sdk.weight("lm_head.weight")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(), AutoTokenizer=SimpleNamespace()),
    )
    with pytest.raises(FileNotFoundError, match="not accessible on this machine"):
        sdk.load_hf(auto_sleep=True)
    # Must fail BEFORE sleeping the remote engine!
    assert state.engine.sleep_count == 0


def test_client_pools_http_connections_and_closes_cleanly(monkeypatch) -> None:
    import httpx

    created: list[httpx.Client] = []
    real_client = httpx.Client
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"active_id": 0, "tags": {"base": 0}, "checkpoints": []})
    )

    def _make_client(**kw):
        c = real_client(transport=transport, **kw)
        created.append(c)
        return c

    monkeypatch.setattr(httpx, "Client", _make_client)
    with Client(base_url="http://127.0.0.1:8000") as client:
        client.checkpoints()
        client.checkpoints()
        assert len(created) == 1
        assert not created[0].is_closed
    assert created[0].is_closed


def test_client_download_delta_repo_model_and_safe_tar_guard(tmp_path: Path) -> None:
    import io
    import tarfile

    import pytest

    from lwsp.archive import extract_tar
    from lwsp.store.base_model import BaseModelIndex

    state, base = make_state(tmp_path)
    tc = TestClient(create_app(state, api_key="k-dl"))
    sdk = Client(base_url="http://testserver", http_client=tc, api_key="k-dl")

    sdk_edit(sdk, {"lm_head.weight": rows([1], torch.ones((1, 16)) * 4.0)}, tag="best", note="v1")

    # 1. download_delta
    delta_out = sdk.download_delta(tmp_path / "d1.safetensors", ref="best")
    assert delta_out.is_file()
    assert delta_out.read_bytes() == (state.store.ckpts_dir / "0001.safetensors").read_bytes()

    # 2. download_repo (extracted + archive mode + overwrite guard)
    repo_out = sdk.download_repo(tmp_path / "repo_dir")
    assert (repo_out / "ckpts" / "index.json").is_file()
    assert (repo_out / "ckpts" / "0001.safetensors").is_file()
    with pytest.raises(FileExistsError, match="not empty"):
        sdk.download_repo(repo_out, overwrite=False)
    sdk.download_repo(repo_out, overwrite=True)

    repo_tgz = sdk.download_repo(tmp_path / "repo.tar.gz")
    assert repo_tgz.is_file() and tarfile.is_tarfile(repo_tgz)

    # 3. download_model (extracted)
    model_out = sdk.download_model(tmp_path / "full_model", ref="best")
    expected_lm = base["lm_head.weight"].float().clone()
    expected_lm[1] += 4.0
    assert torch.equal(BaseModelIndex(model_out).get_tensor("lm_head.weight"), expected_lm.to(torch.bfloat16))

    # 4. Path-traversal archive is rejected
    evil_tar = tmp_path / "evil.tar"
    with tarfile.open(evil_tar, "w") as tar:
        info = tarfile.TarInfo(name="../escape.txt")
        data = b"pwn"
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="outside destination"):
        extract_tar(evil_tar, tmp_path)
