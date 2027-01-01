"""vLLM partial swaps go through its layerwise reload, one whole module at a time."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import types
from pathlib import Path

import httpx
import pytest
import torch
from safetensors.torch import save_file

from lwsp.inference import vllm as vllm_mod
from lwsp.inference.vllm import VLLMEngine
from lwsp.inference.vllm_ext import LWSPWorkerExtension
from lwsp.server.state import ControlPlaneState
from lwsp.store.base_model import BaseModelIndex
from lwsp.store.format import encode_patch_to_file
from lwsp.store.store import DeltaStore
from tests.helpers import run_server, state_edit, store_edit

L = "model.layers.0."
Q, K, V = (f"{L}self_attn.{p}_proj.weight" for p in "qkv")
D, S = f"{L}mlp.down_proj.weight", f"{L}mlp.down_proj.weight_scale_inv"
OTHER = "model.layers.1.mlp.down_proj.weight"
MODULES = {Q: "qkv", K: "qkv", V: "qkv", D: "down", S: "down", OTHER: "other", "lm_head.weight": "head"}


class _Info:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.open, self.load_numel, self.loaded_weights, self.defer_processing = False, 0, [], False

    def can_load(self) -> bool:
        return self.open


class _Engine(torch.nn.Module):
    """Like vLLM: a module is processed as a whole, and whatever was not sent becomes zeros."""

    def __init__(self, base: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.live = {n: t.clone() for n, t in base.items()}
        for module in set(MODULES.values()):
            self.add_module(module, torch.nn.Module())
        self.infos = {self.get_submodule(m): _Info() for m in set(MODULES.values())}
        self.ignored: set[str] = set()

    def load_weights(self, weights) -> None:
        for name, tensor in weights:
            if name not in self.ignored:
                info = self.infos[self.get_submodule(MODULES[name])]
                assert info.open
                info.load_numel += tensor.numel()
                info.loaded_weights.append((name, tensor.clone()))

    def finish(self) -> None:
        for module, info in self.infos.items():
            if info.load_numel:
                sent = dict(info.loaded_weights)
                for name, owner in MODULES.items():
                    if self.get_submodule(owner) is module:
                        self.live[name] = sent.get(name, torch.zeros_like(self.live[name]))
            info.reset()


@pytest.fixture
def setup(tmp_path: Path, monkeypatch):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    base = {n: torch.randn(4, 4).to(torch.bfloat16) for n in MODULES}
    save_file(base, str(model_dir / "model.safetensors"))
    engine = _Engine(base)

    def start(model) -> None:
        for info in model.infos.values():
            info.open = True

    fakes = {
        "vllm": {},
        "vllm.config": {"set_current_vllm_config": lambda _c: contextlib.nullcontext()},
        "vllm.model_executor": {},
        "vllm.model_executor.model_loader": {},
        "vllm.model_executor.model_loader.reload": {
            "start_reload": start,
            "finish_reload": lambda model, _config, _device: model.finish(),
        },
        "vllm.model_executor.model_loader.reload.layerwise": {"LAYERWISE_INFO": engine.infos},
    }
    for name, attrs in fakes.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    worker = LWSPWorkerExtension()
    worker.device = torch.device("cpu")
    worker.vllm_config = types.SimpleNamespace(model_config=None)
    worker.model_runner = types.SimpleNamespace(model=engine)
    calls: list[tuple[str, dict]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/collective_rpc":
            return httpx.Response(200, json={"ok": True})
        body = json.loads(request.content)
        payload = json.loads(body["args"][0])
        calls.append((body["method"], payload))
        try:
            return httpx.Response(200, json={"results": [getattr(worker, body["method"])(body["args"][0])]})
        except RuntimeError as exc:
            return httpx.Response(500, text=str(exc))

    real_client = httpx.Client
    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(vllm_mod.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(vllm_mod, "_pick_staging_dir", lambda _n: tmp_path)
    return types.SimpleNamespace(
        dir=model_dir, base=base, vllm=engine, engine=VLLMEngine(str(model_dir)), calls=calls, tmp=tmp_path
    )


def _same(engine: _Engine, want: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(engine.live[n], want[n]) for n in want)


def test_companions_are_the_tensors_sharing_a_module_and_tracing_changes_nothing(setup) -> None:
    index = BaseModelIndex(setup.dir)
    assert setup.engine.companions([Q], index) == sorted([K, V])
    assert setup.engine.companions([Q, K, V], index) == []
    assert setup.engine.companions([D], index) == [S]
    assert setup.engine.companions(["lm_head.weight"], index) == []
    assert _same(setup.vllm, setup.base)
    # Each layer is traced once, and only the edited ones
    traced = [set(p["tensors"]) for m, p in setup.calls if m == "lwsp_modules"]
    assert traced == [{Q, K, V, D, S}, {"lm_head.weight"}]


def test_edit_and_checkout_send_companions_with_their_current_values(setup) -> None:
    store = DeltaStore(setup.dir, setup.tmp / "ckpts")
    state = ControlPlaneState(store=store, engine=setup.engine, work_dir=setup.tmp / "w")

    def apply(edit: dict[str, torch.Tensor]) -> None:
        patch = encode_patch_to_file(edit, setup.tmp / "p.safetensors")
        asyncio.run(state_edit(state, patch_path=str(patch)))

    apply({K: torch.ones(4, 4)})
    after_k = {**setup.base, K: (setup.base[K].float() + 1).to(torch.bfloat16)}
    assert _same(setup.vllm, after_k)
    apply({Q: torch.ones(4, 4)})  # K comes along with its edit, not its base value
    assert _same(setup.vllm, {**after_k, Q: (setup.base[Q].float() + 1).to(torch.bfloat16)})
    asyncio.run(state.serve(live="#1"))
    assert _same(setup.vllm, after_k)
    asyncio.run(state.serve(live="base"))
    assert _same(setup.vllm, setup.base)
    assert not list(setup.tmp.glob("lwsp_vllm_push_*"))


def test_batches_never_split_a_module(setup) -> None:
    setup.engine.companions([Q, D, OTHER], BaseModelIndex(setup.dir))
    setup.engine.push_weights([(n, setup.base[n]) for n in (Q, D, OTHER, K, S, V)], chunk_size=2)
    sent = [set(p["names"]) for m, p in setup.calls if m == "lwsp_load_shm_weights"]
    assert sent == [{Q, K, V}, {D, S}, {OTHER}] or sent == [{Q, K, V}, {D, S, OTHER}]
    assert _same(setup.vllm, setup.base)
    with pytest.raises(RuntimeError, match="sent together"):
        setup.engine.push_weights([(Q, setup.base[Q])])


def test_edit_vllm_ignores_is_an_error_and_leaves_the_model_alone(setup) -> None:
    store = DeltaStore(setup.dir, setup.tmp / "ckpts")
    state = ControlPlaneState(store=store, engine=setup.engine, work_dir=setup.tmp / "w")
    setup.vllm.ignored = {S}
    patch = encode_patch_to_file({D: torch.ones(4, 4), S: torch.ones(4, 4)}, setup.tmp / "p.safetensors")
    with pytest.raises(ValueError, match="does not load"):
        asyncio.run(state_edit(state, patch_path=str(patch)))
    assert store.active_id == 0 and not state._sync_failed
    assert _same(setup.vllm, setup.base)
    # The worker checks again while loading, and puts back what it had not finished
    setup.engine._groups = {D: frozenset({D, S}), S: frozenset({D, S})}
    with pytest.raises(RuntimeError, match="did not load"):
        setup.engine.push_weights([(D, setup.base[D] + 1), (S, setup.base[S])])
    assert _same(setup.vllm, setup.base)
    assert not list(setup.tmp.glob("lwsp_vllm_push_*"))


def test_runner_startup_replay_sends_companions_and_push_refuses_untraced(setup, monkeypatch) -> None:
    from lwsp.server import runner

    # Direct push_weights without companions() must fail rather than silently zeroing companions
    with pytest.raises(RuntimeError, match="companions"):
        setup.engine.push_weights([(Q, setup.base[Q] + 1)])

    # Persist an active checkpoint editing only Q (whose companions K and V must also be pushed on startup)
    work = setup.tmp / "work"
    store = DeltaStore(setup.dir, work / ".lwsp" / "ckpts", model_id=str(setup.dir))
    patch = encode_patch_to_file({Q: torch.ones(4, 4)}, setup.tmp / "p.safetensors")
    store_edit(store, patch_path=patch)

    monkeypatch.setattr(setup.engine, "start", lambda: 0.01)
    monkeypatch.setattr(setup.engine, "stop", lambda: None)
    monkeypatch.setattr(runner, "create_engine", lambda *_a, **_kw: setup.engine)
    monkeypatch.setattr(runner, "resolve_model_dir", lambda _: str(setup.dir))
    monkeypatch.setattr(runner.signal, "signal", lambda *_a: None)
    monkeypatch.setattr(runner.uvicorn, "run", lambda *_a, **_kw: None)

    run_server(model=str(setup.dir), engine="vllm", work_dir=str(work))
    want = {**setup.base, Q: (setup.base[Q].float() + 1).to(torch.bfloat16)}
    assert _same(setup.vllm, want)


def test_multi_module_batch_error_rolls_back_earlier_module_atomically(setup) -> None:
    # Simulate an engine that processes eagerly when defer_processing is False
    orig_load = setup.vllm.load_weights

    def eager_load(weights) -> None:
        orig_load(weights)
        for name, _ in weights:
            if name not in setup.vllm.ignored:
                mod = setup.vllm.get_submodule(MODULES[name])
                info = setup.vllm.infos[mod]
                if not info.defer_processing:
                    for n, t in info.loaded_weights:
                        setup.vllm.live[n] = t
                    info.open = False

    setup.vllm.load_weights = eager_load
    setup.vllm.ignored = {S}
    setup.engine._groups = {
        "lm_head.weight": frozenset({"lm_head.weight"}),
        D: frozenset({D, S}),
        S: frozenset({D, S}),
    }
    with pytest.raises(RuntimeError, match="did not load"):
        setup.engine.push_weights(
            [("lm_head.weight", setup.base["lm_head.weight"] + 2), (D, setup.base[D] + 1), (S, setup.base[S])],
            chunk_size=10,
        )
    # Earlier module in the same batch must ALSO remain untouched because defer_processing=True
    assert _same(setup.vllm, setup.base)


def test_multi_rank_worker_ignores_tensors_owned_by_another_rank(tmp_path: Path, monkeypatch) -> None:
    # Two ranks (e.g. PP=2 / EP=2): rank 0 owns D+S, rank 1 owns OTHER
    model_dir = tmp_path / "m2"
    model_dir.mkdir()
    base = {n: torch.randn(4, 4).to(torch.bfloat16) for n in MODULES}
    save_file(base, str(model_dir / "model.safetensors"))

    e0, e1 = _Engine(base), _Engine(base)
    e0.ignored = {OTHER}
    e1.ignored = {D, S}
    combined_infos = {**e0.infos, **e1.infos}

    def start(model) -> None:
        for info in model.infos.values():
            info.open = True

    fakes = {
        "vllm": {},
        "vllm.config": {"set_current_vllm_config": lambda _c: contextlib.nullcontext()},
        "vllm.model_executor": {},
        "vllm.model_executor.model_loader": {},
        "vllm.model_executor.model_loader.reload": {
            "start_reload": start,
            "finish_reload": lambda model, _config, _device: model.finish(),
        },
        "vllm.model_executor.model_loader.reload.layerwise": {"LAYERWISE_INFO": combined_infos},
    }
    for name, attrs in fakes.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    workers = []
    for eng in (e0, e1):
        w = LWSPWorkerExtension()
        w.device = torch.device("cpu")
        w.vllm_config = types.SimpleNamespace(model_config=None)
        w.model_runner = types.SimpleNamespace(model=eng)
        workers.append(w)

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/collective_rpc":
            return httpx.Response(200, json={"ok": True})
        body = json.loads(request.content)
        try:
            results = [getattr(w, body["method"])(body["args"][0]) for w in workers]
            return httpx.Response(200, json={"results": results})
        except RuntimeError as exc:
            return httpx.Response(500, text=str(exc))

    real_client = httpx.Client
    monkeypatch.setattr(vllm_mod.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handle), **kw))
    monkeypatch.setattr(vllm_mod, "_pick_staging_dir", lambda _n: tmp_path)

    engine = VLLMEngine(str(model_dir))
    index = BaseModelIndex(model_dir)
    assert engine.companions([D], index) == [S]
    edited_d = (base[D].float() + 1).to(torch.bfloat16)
    engine.push_weights([(D, edited_d), (S, base[S])])
    assert torch.equal(e0.live[D], edited_d)
    assert _same(e1, base)  # rank 1 did not crash or alter its weights


def test_scope_handles_dotless_and_tied_non_layer_tensors_and_view_fallback(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "m_nonlayer"
    model_dir.mkdir()
    base = {
        "weight": torch.randn(4, 4).to(torch.bfloat16),
        "model.embed_tokens.weight": torch.randn(4, 4).to(torch.bfloat16),
        "lm_head.weight": torch.randn(4, 4).to(torch.bfloat16),
    }
    save_file(base, str(model_dir / "model.safetensors"))

    class _NonLayerEngine(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.add_module("shared_emb", torch.nn.Module())
            self.add_module("top", torch.nn.Module())
            self.infos = {self.get_submodule("shared_emb"): _Info(), self.get_submodule("top"): _Info()}
            self.owners = {
                "weight": "top",
                "model.embed_tokens.weight": "shared_emb",
                "lm_head.weight": "shared_emb",
            }
            self.view_attempts = 0

        def load_weights(self, weights) -> None:
            for name, tensor in weights:
                if name == "weight":
                    self.view_attempts += 1
                    # Simulate a custom loader calling `.view(uint8)` which fails on 0-stride expanded placeholders
                    _ = tensor.view(torch.uint8)
                info = self.infos[self.get_submodule(self.owners[name])]
                info.load_numel += tensor.numel()
                info.loaded_weights.append((name, tensor.clone()))

        def finish(self) -> None:
            for info in self.infos.values():
                info.reset()

    eng = _NonLayerEngine()
    fakes = {
        "vllm": {},
        "vllm.config": {"set_current_vllm_config": lambda _c: contextlib.nullcontext()},
        "vllm.model_executor": {},
        "vllm.model_executor.model_loader": {},
        "vllm.model_executor.model_loader.reload": {
            "start_reload": lambda m: [setattr(i, "open", True) for i in m.infos.values()],
            "finish_reload": lambda m, _c, _d: m.finish(),
        },
        "vllm.model_executor.model_loader.reload.layerwise": {"LAYERWISE_INFO": eng.infos},
    }
    for name, attrs in fakes.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    w = LWSPWorkerExtension()
    w.device = torch.device("cpu")
    w.vllm_config = types.SimpleNamespace(model_config=None)
    w.model_runner = types.SimpleNamespace(model=eng)

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/collective_rpc":
            return httpx.Response(200, json={"ok": True})
        body = json.loads(request.content)
        return httpx.Response(200, json={"results": [getattr(w, body["method"])(body["args"][0])]})

    real_client = httpx.Client
    monkeypatch.setattr(vllm_mod.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handle), **kw))

    engine = VLLMEngine(str(model_dir))
    index = BaseModelIndex(model_dir)
    # Tied non-layer companions are discovered together, and dotless "weight" succeeds via contiguous view fallback
    assert engine.companions(["model.embed_tokens.weight"], index) == ["lm_head.weight"]
    assert engine.companions(["weight"], index) == []
    assert eng.view_attempts == 2  # first failed on expanded 0-stride view, retry succeeded on contiguous zeros

    # Empty LAYERWISE_INFO fails with a clear diagnostic message
    eng.infos.clear()
    with pytest.raises(RuntimeError, match="LAYERWISE_INFO"):
        w.lwsp_modules(json.dumps({"tensors": {"weight": ["bfloat16", [4, 4]]}}))


def test_additive_fp8_edit_travels_with_scales_and_partners(setup, tmp_path: Path) -> None:
    from lwsp.store import fp8

    # An FP8 layer whose q/k/v share a vLLM module, each with its own scale tensor
    model_dir = tmp_path / "fp8"
    model_dir.mkdir()
    base: dict[str, torch.Tensor] = {}
    for name in (Q, K, V):
        real = torch.randn(4, 4)
        scale = fp8._block_max(real.abs(), (2, 2)) / 448
        base[name] = (real / fp8._expand(scale, real.shape, (2, 2))).to(torch.float8_e4m3fn)
        base[f"{name}_scale_inv"] = scale
        setup.vllm.live[name], setup.vllm.live[f"{name}_scale_inv"] = base[name], scale
    save_file(base, str(model_dir / "model.safetensors"))
    (model_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "fp8", "weight_block_size": [2, 2]}})
    )

    MODULES.update({f"{n}_scale_inv": "qkv" for n in (Q, K, V)})
    try:
        store = DeltaStore(model_dir, tmp_path / "fp8_ckpts")
        state = ControlPlaneState(store=store, engine=setup.engine, work_dir=tmp_path / "fp8_w")

        def apply(name: str):
            patch = encode_patch_to_file({name: torch.full((4, 4), 50.0)}, tmp_path / "p.safetensors")
            return asyncio.run(state_edit(state, patch_path=str(patch)))

        def live(name: str) -> torch.Tensor:
            return fp8.decode(setup.vllm.live[name], setup.vllm.live[f"{name}_scale_inv"], (2, 2))

        before = {n: live(n) for n in (Q, K, V)}
        assert apply(K).survival[K].kept == pytest.approx(1, abs=0.05)
        apply(Q)  # K's edit and its grown scale must come along
        for name in (Q, K):
            assert torch.allclose(live(name), before[name] + 50, rtol=0.05)
        assert torch.equal(live(V), before[V])
        sent = [p["names"] for m, p in setup.calls if m == "lwsp_load_shm_weights"][-1]
        assert sorted(sent) == sorted(base)
        asyncio.run(state.serve(live="base"))
        for name, tensor in base.items():
            assert torch.equal(setup.vllm.live[name].view(torch.uint8), tensor.view(torch.uint8))
    finally:
        for name in (Q, K, V):
            del MODULES[f"{name}_scale_inv"]


def test_tracing_never_writes_to_tensors_the_reload_leaves_live(setup) -> None:
    """vLLM keeps `bias` in place during a reload, so a loader writes straight into the live one."""
    live = {}
    for module, name in (("qkv", "bias"), ("down", "opted_out"), ("down", "_expert_map")):
        param = torch.nn.Parameter(torch.randn(4), requires_grad=False)
        param.loader_tag = name
        setup.vllm.get_submodule(module).register_parameter(name, param)
        live[f"{module}.{name}"] = (param, param.clone())
    original = setup.vllm.load_weights
    seen = []

    def writes_in_place(weights) -> None:
        original(weights)
        for name, param in setup.vllm.named_parameters():
            seen.append(param.loader_tag)
            if name.endswith("_expert_map"):
                assert not param.is_meta  # loaders read real values from it
            else:
                param.data.copy_(torch.zeros(4))

    setup.vllm.load_weights = writes_in_place
    setup.engine.companions([D], BaseModelIndex(setup.dir))
    assert "bias" in seen
    after = dict(setup.vllm.named_parameters())
    for name, (param, value) in live.items():
        assert after[name] is param and torch.equal(param, value)
