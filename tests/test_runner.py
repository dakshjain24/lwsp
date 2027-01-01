"""Starting the server: replays, warnings, keys and engine options."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from lwsp.inference import MockEngine
from lwsp.store.format import encode_patch_to_file
from lwsp.store.store import DeltaStore
from lwsp.types import rows
from tests.helpers import make_model, make_state, run_server, store_edit


def test_restart_replays_before_serving(tmp_path, monkeypatch):
    from lwsp.server import runner

    state, _ = make_state(tmp_path)
    model = str(state.store.base_index.model_dir)
    store = DeltaStore(model, tmp_path / ".lwsp" / "ckpts", model_id=model)
    patch = encode_patch_to_file({"lm_head.weight": rows([3], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    _, updates = store_edit(store, patch_path=patch)
    with pytest.raises(ValueError, match="different base model"):
        DeltaStore(model, store.ckpts_dir, model_id="other")

    adapter = MockEngine(model)
    monkeypatch.setattr(runner, "create_engine", lambda *args, **kwargs: adapter)
    monkeypatch.setattr(runner.signal, "signal", lambda *args: None)
    served = []

    def serve(app, **kwargs):
        for name, tensor in updates:
            assert torch.equal(adapter.weights[name], tensor)
        served.append(True)

    monkeypatch.setattr(runner.uvicorn, "run", serve)
    run_server(model=model, engine="mock", work_dir=str(tmp_path))
    assert served == [True]


@pytest.mark.parametrize(("asked", "limit", "warns"), [(None, 3520, True), (None, 40960, False), (3520, 3520, False)])
def test_short_automatic_context_is_warned_about(tmp_path, monkeypatch, capsys, asked, limit, warns):
    from lwsp.server import runner

    state, _ = make_state(tmp_path)
    model = str(state.store.base_index.model_dir)
    adapter = MockEngine(model)
    adapter.context_limit = limit
    monkeypatch.setattr(runner, "create_engine", lambda *args, **kwargs: adapter)
    monkeypatch.setattr(runner.signal, "signal", lambda *args: None)
    events = []
    monkeypatch.setattr(runner.uvicorn, "run", lambda app, **_: events.extend(app.state.lwsp.events.recent()))
    run_server(model=model, engine="mock", host="127.0.0.1", work_dir=str(tmp_path / "w"), context_length=asked)
    assert ("limited to 3,520 tokens" in capsys.readouterr().err) is warns
    assert any(e["kind"] == "warning" for e in events) is warns


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize("override", [[], ["--served-model-name=custom"]])
def test_runner_serves_public_model_id(tmp_path, monkeypatch, backend, override):
    from lwsp.server import runner

    state, _ = make_state(tmp_path)
    path = str(state.store.base_index.model_dir)
    monkeypatch.setattr(runner, "resolve_model_dir", lambda _: path)
    monkeypatch.setattr(runner.signal, "signal", lambda *args: None)
    monkeypatch.setattr(runner.uvicorn, "run", lambda *args, **kwargs: None)

    def create(name, model_path, **kwargs):
        assert name == backend and model_path == path
        assert kwargs["extra_args"] == (override or ["--served-model-name", "org/model"])
        return MockEngine(path)

    monkeypatch.setattr(runner, "create_engine", create)
    run_server(model="org/model", engine=backend, work_dir=str(tmp_path),
                      engine_args=override)


@pytest.mark.parametrize("failure", [TimeoutError, KeyboardInterrupt, SystemExit])
def test_runner_stops_engine_on_interrupted_startup(tmp_path, monkeypatch, failure):
    from lwsp.server import runner

    state, _ = make_state(tmp_path)
    model = str(state.store.base_index.model_dir)
    adapter = MockEngine(model)

    def fail():
        adapter.started = True
        raise failure()

    monkeypatch.setattr(adapter, "start", fail)
    monkeypatch.setattr(runner, "create_engine", lambda *args, **kwargs: adapter)
    previous = runner.signal.getsignal(runner.signal.SIGTERM)
    with pytest.raises(failure):
        run_server(model=model, engine="mock", work_dir=str(tmp_path))
    assert not adapter.started
    assert runner.signal.getsignal(runner.signal.SIGTERM) == previous


@pytest.mark.parametrize(("method", "warns"), [("gptq", True), ("fp8", False)])
def test_runner_warns_on_vllm_with_untested_quantization(tmp_path: Path, monkeypatch, capsys, method, warns) -> None:
    from lwsp.server import runner

    state, _ = make_state(tmp_path)
    model_dir = state.store.base_index.model_dir
    (model_dir / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": method}}))

    monkeypatch.setattr(runner, "resolve_model_dir", lambda _: str(model_dir))
    monkeypatch.setattr(runner.signal, "signal", lambda *args: None)
    monkeypatch.setattr(runner.uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "create_engine", lambda _b, p, **kw: MockEngine(p))

    run_server(model="org/Model-FP8", engine="vllm", work_dir=str(tmp_path))
    _, err = capsys.readouterr()
    assert (f"{method!r} quantization" in err) is warns


def test_runner_resolves_tp_size_explicit_extra_and_auto(monkeypatch) -> None:
    from lwsp.server import runner

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)

    assert runner._resolve_tp_size("vllm", 2, []) == 2
    assert runner._resolve_tp_size("vllm", None, ["--tensor-parallel-size", "3"]) == 3
    assert runner._resolve_tp_size("sglang", None, ["--tp-size=2"]) == 2
    assert runner._resolve_tp_size("vllm", None, []) == 4
    assert runner._resolve_tp_size("mock", None, []) == 1


def test_runner_require_api_key_and_server_key_cleanup(tmp_path: Path, monkeypatch) -> None:
    from lwsp.compute.session import server_key_path, write_server_key
    from lwsp.server import runner

    monkeypatch.setenv("LWSP_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("LWSP_API_KEY", raising=False)
    model_dir = tmp_path / "hf_model"
    make_model(model_dir)

    # Missing or whitespace-only key must fail fast when require_api_key=True
    with pytest.raises(ValueError, match="without an API key"):
        run_server(model=str(model_dir), engine="mock", work_dir=str(tmp_path / "w1"), require_api_key=True)
    with pytest.raises(ValueError, match="without an API key"):
        run_server(
            model=str(model_dir), engine="mock", work_dir=str(tmp_path / "w1"), api_key="   ", require_api_key=True
        )

    # Normal lifecycle: server-keys/{port} exists while serving and is cleaned up on exit
    observed_key: list[str] = []

    def fake_serve(_app, **_kwargs):
        observed_key.append(server_key_path(8124).read_text().strip())

    monkeypatch.setattr(runner.uvicorn, "run", fake_serve)
    run_server(
        model=str(model_dir),
        engine="mock",
        port=8124,
        work_dir=str(tmp_path / "w2"),
        api_key="ephemeral-key",
        require_api_key=True,
    )
    assert observed_key == ["ephemeral-key"]
    assert not server_key_path(8124).exists()

    # If a newer server overwrote the key file before shutdown, finally must not delete the newer key
    def fake_serve_replaced(_app, **_kwargs):
        write_server_key(8125, "replacement-key")

    monkeypatch.setattr(runner.uvicorn, "run", fake_serve_replaced)
    run_server(
        model=str(model_dir),
        engine="mock",
        port=8125,
        work_dir=str(tmp_path / "w3"),
        api_key="old-key",
        require_api_key=True,
    )
    assert server_key_path(8125).read_text().strip() == "replacement-key"
