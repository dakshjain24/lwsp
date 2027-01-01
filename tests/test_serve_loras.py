"""Serving one version live and others next to it as LoRAs."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import httpx
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

import lwsp
from lwsp.inference import MockEngine
from lwsp.inference.sglang import SGLangEngine
from lwsp.inference.vllm import VLLMEngine
from lwsp.server.app import create_app
from lwsp.server.state import ControlPlaneState
from lwsp.store.apply import to_dense
from lwsp.store.peft import read_lora
from lwsp.store.store import DeltaStore
from lwsp.types import low_rank, raw, rows

L = "model.layers.0."
Q, K, V, DOWN = (L + n + ".weight" for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.down_proj"))
HEAD = "lm_head.weight"


def _lr(rank: int, seed: int, shape=(16, 16), size: float = 1.0):
    gen = torch.Generator().manual_seed(seed)
    return low_rank(torch.randn(shape[0], rank, generator=gen) * size, torch.randn(shape[1], rank, generator=gen))


@pytest.fixture
def live(tmp_path: Path):
    model = tmp_path / "m"
    model.mkdir()
    base = {name: torch.randn(16, 16).to(torch.bfloat16) for name in (Q, K, V, DOWN)}
    base[HEAD] = torch.randn(64, 16).to(torch.bfloat16)
    save_file(base, str(model / "model.safetensors"))
    (model / "config.json").write_text(json.dumps({"model_type": "fake"}))
    engine = MockEngine(str(model), lora_slots=2, lora_rank=4)
    engine.start()
    state = ControlPlaneState(store=DeltaStore(model, tmp_path / "w" / ".lwsp" / "ckpts"), engine=engine, work_dir=tmp_path / "w")
    with TestClient(create_app(state), raise_server_exceptions=False) as http:
        yield state, lwsp.Client(http_client=http, api_key=""), http


def _expected(state, ref: str, vs: str, name: str) -> torch.Tensor:
    """What the LoRA for `ref` has to add when `vs` is live, from the saved full-precision edits."""
    shape = state.store.base_index.shapes[name]
    total = torch.zeros(shape)
    for r, sign in ((ref, 1), (vs, -1)):
        if (entry := state.store.load_entries(r).get(name)) is not None:
            total += sign * to_dense(entry, shape)
    return total


def _loaded(state, ref: str) -> dict[str, torch.Tensor]:
    folder = state.engine.loras[state.loras[state.store.resolve_ref(ref)]]
    return {name: f.U @ f.V.T for name, f in read_lora(folder).items()}


@pytest.mark.parametrize("live_ref", ["base", "#1"])
def test_a_lora_adds_exactly_the_difference_from_the_live_version(live, live_ref) -> None:
    state, client, _ = live
    client.edit({DOWN: _lr(2, 1), Q: _lr(1, 2)})
    client.edit({DOWN: _lr(1, 3), K: _lr(3, 4)}, from_ref="#1")
    now = client.serve(live_ref, loras=["#2"])
    assert now.live == ("#0" if live_ref == "base" else "#1") and now.loras == ["#2"]
    assert client.status().serving == now
    got = _loaded(state, "#2")
    assert set(got) == {Q, K, V, DOWN}  # q/k/v always travel together
    for name, value in got.items():
        assert torch.allclose(value, _expected(state, "#2", live_ref, name), atol=1e-5), name


def test_edits_too_small_for_the_weights_survive_as_a_lora(live) -> None:
    state, client, _ = live
    tiny = _lr(1, 5, size=1e-6)
    client.edit({DOWN: tiny}, max_loss=1)
    client.serve("base", loras=["#1"])
    assert torch.allclose(_loaded(state, "#1")[DOWN], tiny.U @ tiny.V.T, rtol=1e-4, atol=0)


def test_the_original_can_be_the_lora(live) -> None:
    state, client, _ = live
    client.edit({DOWN: _lr(2, 1)})
    client.serve("#1", loras=["base"])
    assert torch.allclose(_loaded(state, "base")[DOWN], _expected(state, "base", "#1", DOWN), atol=1e-5)


def test_shared_changes_that_cannot_be_loras_cancel_out(live) -> None:
    _, client, _ = live
    client.edit({HEAD: torch.ones(64, 16), DOWN: raw(torch.ones(16, 16, dtype=torch.bfloat16))})
    client.edit({Q: _lr(1, 1)}, from_ref="#1")
    assert client.serve("#1", loras=["#2"]).loras == ["#2"]
    with pytest.raises(lwsp.InvalidEditError):
        client.serve("base", loras=["#2"])
    assert client.status().serving.model_dump() == {"live": "#1", "loras": ["#2"]}


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({HEAD: rows([3], torch.ones(1, 16))}, "only attention and MLP layers"),
        ({DOWN: raw(torch.zeros(16, 16, dtype=torch.bfloat16))}, r"lwsp.raw\(\)"),
        ({DOWN: _lr(5, 1)}, "needs rank 5, and this session allows 4"),
        ({DOWN: torch.randn(16, 16)}, "not a rank-4 change"),
        ({DOWN: torch.zeros(16, 16)}, "same weights"),
    ],
)
def test_what_cannot_be_served_as_a_lora_is_an_error(live, edit, message) -> None:
    state, client, _ = live
    client.edit({Q: _lr(1, 1)})
    client.edit(edit, from_ref="base", max_loss=1)
    before = client.serve("base", loras=["#1"])
    pushes = len(state.engine.push_history)
    with pytest.raises(lwsp.InvalidEditError, match=message):
        client.serve("base", loras=["#2"])
    assert client.status().serving == before and len(state.engine.push_history) == pushes
    assert client.serve("#2").live == "#2"  # any version can be live


def test_slots_duplicates_and_sessions_without_loras(live) -> None:
    state, client, _ = live
    for seed in (1, 2, 3):
        client.edit({DOWN: _lr(1, seed)}, from_ref="base")
    with pytest.raises(lwsp.InvalidEditError, match="has 2 slot"):
        client.serve("base", loras=["#1", "#2", "#3"])
    for loras in (["#1", "#1"], ["base"]):
        with pytest.raises(lwsp.InvalidEditError, match="listed twice"):
            client.serve("base", loras=loras)
    with pytest.raises(TypeError, match="must be a list"):
        client.serve("base", loras="#1")
    state.engine.lora_slots = 0
    with pytest.raises(lwsp.InvalidEditError, match="--lora-slots"):
        client.serve("base", loras=["#1"])


def test_each_call_replaces_the_list_and_cleans_up(live) -> None:
    state, client, _ = live
    for seed in (1, 2, 3):
        client.edit({DOWN: _lr(1, seed)}, from_ref="base")
    client.serve("base", loras=["#1", "#2"])
    kept = state.loras[2]
    client.serve("base", loras=["#2", "#3"])
    assert state.loras[2] == kept and set(state.engine.loras) == set(state.loras.values())
    client.serve("#1", loras=["#2"])  # relative to other weights, so it needs a new name
    assert state.loras[2] != kept
    assert {p.name for p in (state.work_dir / ".lwsp" / "loras").iterdir()} == set(state.loras.values())
    client.tag("keep", "#3")
    assert client.prune() == []  # #1 and #2 are served, #3 is tagged
    client.serve("base")
    assert not state.engine.loras and client.prune() == [1, 2]


@pytest.mark.parametrize("fails", ["load_lora", "push_weights"])
def test_a_failed_switch_restores_everything(live, monkeypatch, fails) -> None:
    state, client, _ = live
    client.edit({DOWN: _lr(1, 1)})
    client.edit({DOWN: _lr(1, 2)}, from_ref="base")
    client.serve("base", loras=["#1"])
    before, loaded = client.status().serving, dict(state.engine.loras)
    original = getattr(state.engine, fails)

    def once(*args):
        monkeypatch.setattr(state.engine, fails, original)
        raise RuntimeError("out of memory")

    monkeypatch.setattr(state.engine, fails, once)
    with pytest.raises(lwsp.EngineError, match="restored: out of memory"):
        client.serve("#2", loras=["#1"])
    assert client.status().serving == before and state.engine.loras == loaded
    assert torch.equal(state.engine.weights[DOWN], state.store.base_index.get_tensor(DOWN))
    assert client.status().engine_state == "awake"


def test_waking_brings_the_loras_back(live, monkeypatch) -> None:
    state, client, _ = live
    client.edit({DOWN: _lr(1, 1)})
    before, loaded = client.serve("base", loras=["#1"]), dict(state.engine.loras)
    client.sleep()
    assert state.engine.loras == {}
    client.edit({DOWN: _lr(1, 2)})  # saving needs no GPU, so it doesn't wake the engine
    assert state.engine.is_asleep and client.status().serving == before
    client.wake()
    assert state.engine.loras == loaded

    client.sleep()
    monkeypatch.setattr(state.engine, "load_lora", lambda *_: 1 / 0)
    with pytest.raises(lwsp.EngineError, match="Restart the server"):
        client.wake()
    assert client.status().engine_state == "error"


def test_requests_reach_the_version_in_the_url(live, monkeypatch) -> None:
    state, client, http = live
    client.edit({DOWN: _lr(1, 1)}, tag="mine")
    client.edit({DOWN: _lr(1, 2)}, from_ref="base")
    state.engine.name = "test-upstream"
    seen = []
    real = httpx.AsyncClient
    upstream = httpx.MockTransport(lambda r: (seen.append(json.loads(r.content or b"{}")), httpx.Response(200, json={}))[1])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=upstream, **kw))

    def ask(url: str, body=None, **headers):
        return http.post(f"{url}/chat/completions", json=body or {"model": "m", "messages": []}, headers=headers)

    client.serve("base", loras=["mine"])
    name = state.loras[1]
    for url, ref, model in (("/v1", "#0", "m"), ("/ref/base/v1", "#0", "m"), ("/ref/mine/v1", "#1", name), ("/ref/1/v1", "#1", name)):
        r = ask(url)
        assert (r.status_code, r.headers["X-LWSP-Snapshot"], seen[-1]["model"]) == (200, ref, model), url
    refused = ask("/ref/2/v1")
    assert refused.status_code == 409 and "Serving #0 and, as LoRA, #1" in refused.json()["detail"]
    # A header can't send a request to another version than its URL does
    assert ask("/v1", **{"X-LWSP-Require-Snapshot": "#1"}).status_code == 409
    # Naming the adapter directly would get a reply labelled with the wrong version
    assert ask("/v1", {"model": name, "messages": []}).status_code == 400
    assert ask("/v1", {"model": "m", "lora_path": name, "messages": []}).status_code == 400
    client.serve("base")
    assert ask("/ref/mine/v1").status_code == 409


def test_engines_are_started_and_called_with_lora_support(tmp_path: Path, monkeypatch) -> None:
    calls, cmds = [], []

    def post(url, **kw):
        calls.append((url.split("/", 3)[3], kw["json"]))
        return httpx.Response(200, json={"success": True})

    for cls, module in ((VLLMEngine, "vllm"), (SGLangEngine, "sglang")):
        mod = __import__(f"lwsp.inference.{module}", fromlist=["x"])
        monkeypatch.setattr(mod.httpx, "post", post)
        monkeypatch.setattr("lwsp.inference.base.subprocess.Popen", lambda cmd, **kw: cmds.append((cmd, kw["env"])) or 1 / 0)
        for slots in (0, 3):
            engine = cls(str(tmp_path), lora_slots=slots, lora_rank=20, log_path=tmp_path / "log")
            with pytest.raises(ZeroDivisionError):
                engine.start()
        engine.load_lora("lwsp-1-on-0", tmp_path)
        engine.unload_lora("lwsp-1-on-0")
    (plain_v, _), (lora_v, env), (plain_s, _), (lora_s, _) = cmds
    assert "--enable-lora" not in plain_v + plain_s
    assert lora_v[lora_v.index("--max-loras") + 1] == "3" and lora_v[lora_v.index("--max-lora-rank") + 1] == "32"
    assert env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"]
    assert lora_s[lora_s.index("--max-device-loras") + 1] == "4" and lora_s[lora_s.index("--max-lora-rank") + 1] == "20"
    loader = lora_s[lora_s.index("--custom-weight-loader") + 1]
    assert callable(getattr(importlib.import_module(loader.rpartition(".")[0]), loader.rpartition(".")[2]))
    load = {"lora_name": "lwsp-1-on-0", "lora_path": str(tmp_path)}
    assert calls == [
        ("v1/load_lora_adapter", load),
        ("v1/unload_lora_adapter", {"lora_name": "lwsp-1-on-0"}),
        ("load_lora_adapter", load),
        ("unload_lora_adapter", {"lora_name": "lwsp-1-on-0"}),
    ]


@pytest.mark.parametrize("fails", [False, True])
def test_sglang_loads_weights_as_if_there_were_no_lora_wrappers(fails) -> None:
    from lwsp.inference.sglang_ext import _unwrapped

    class Wrapper(torch.nn.Module):  # what SGLang does to each layer
        def __init__(self, layer):
            super().__init__()
            self.base_layer, self.weight = layer, layer.weight

    def layer():
        m = torch.nn.Linear(2, 2, bias=False)
        m.weight_scale_inv = torch.nn.Parameter(torch.ones(1))
        return m

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Sequential(layer()), layer()])
    plain = set(dict(model.named_parameters()))
    model.layers[0][0], model.layers[1] = Wrapper(model.layers[0][0]), Wrapper(model.layers[1])
    wrappers = [model.layers[0][0], model.layers[1]]
    assert set(dict(model.named_parameters())) != plain
    try:
        with _unwrapped(model, Wrapper):
            assert set(dict(model.named_parameters())) == plain
            model.layers[1].weight = torch.nn.Parameter(torch.zeros(2, 2))  # some loaders replace it
            if fails:
                raise RuntimeError
    except RuntimeError:
        assert fails
    assert [model.layers[0][0], model.layers[1]] == wrappers
    assert model.layers[1].weight is model.layers[1].base_layer.weight


def test_chat_lists_what_is_served_and_the_chosen_version_answers(live) -> None:
    state, client, http = live
    client.edit({Q: _lr(1, 1)}, tag="best")
    client.edit({K: _lr(1, 2)}, from_ref="base", tag="other")
    client.serve("best", loras=["other", "base"])

    def ask(model: str) -> httpx.Response:
        return http.post("/human/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": "hi"}]})

    names = [m["id"] for m in http.get("/human/v1/models").json()["data"]]
    assert names == [state.store.model_id, "#2 other", "#0 base"]
    assert [ask(n).headers["X-LWSP-Snapshot"] for n in names] == ["#1", "#2", "#0"]
    logged = [json.loads(line) for line in state.human_probes_path.read_text().splitlines()]
    assert [(p["ref"], p["tags"]) for p in logged] == [("#1", ["best"]), ("#2", ["other"]), ("#0", ["base"])]

    client.serve("other")
    assert ask("#2 other").headers["X-LWSP-Snapshot"] == "#2"  # it was a LoRA, and is live now
    gone = ask("#0 base")
    assert gone.status_code == 409 and "Serving #2" in gone.json()["detail"]

    client.sleep(warn=False)
    assert http.get("/human/v1/models").status_code == 200
    assert state.engine.is_asleep  # an open chat page must not wake the GPU


def test_layers_that_cannot_be_loras_are_refused_before_any_heavy_work(live, monkeypatch) -> None:
    state, client, _ = live
    client.edit({HEAD: rows([3], torch.ones(1, 16)), DOWN: _lr(1, 1)}, from_ref="base")
    client.edit({DOWN: _lr(1, 2)}, from_ref="#1")  # shares the lm_head change with #1
    assert client.serve("#1", loras=["#2"]).loras == ["#2"]

    monkeypatch.setattr("lwsp.store.lora._factor_difference", lambda *_: pytest.fail("worked out factors first"))
    with pytest.raises(lwsp.InvalidEditError, match="only attention and MLP layers"):
        client.serve("base", loras=["#1"])
