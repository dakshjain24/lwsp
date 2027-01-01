"""FP8 edits in real units, and the report of what survived rounding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lwsp.store import fp8
from lwsp.store.base_model import BaseModelIndex
from lwsp.store.export import materialize_delta_file
from lwsp.store.format import encode_patch_to_file
from lwsp.store.read import read_single_tensor
from lwsp.store.store import DeltaStore
from lwsp.types import low_rank, raw, rows
from tests.helpers import store_edit

W, S, B = "l.weight", "l.weight_scale_inv", "b.weight"
BLOCK = (4, 4)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _model(path: Path, *, block: bool = True) -> Path:
    """10 x 14 FP8 weight in 4 x 4 blocks (edge blocks are partial), scales in a separate shard."""
    path.mkdir()
    torch.manual_seed(0)
    real = torch.randn(10, 14)
    peak = fp8._block_max(real.abs(), BLOCK)
    scale = peak / 448
    stored = (real / fp8._expand(scale, real.shape, BLOCK)).to(torch.float8_e4m3fn)
    save_file({W: stored}, str(path / "a.safetensors"))
    save_file({S: scale, B: real.to(torch.bfloat16)}, str(path / "b.safetensors"))
    weight_map = {W: "a.safetensors", S: "b.safetensors", B: "b.safetensors"}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    q = {"quant_method": "fp8", "weight_block_size": list(BLOCK)} if block else {"quant_method": "fp8"}
    (path / "config.json").write_text(json.dumps({"quantization_config": q}))
    return path


def _patch(tmp_path: Path, edit: dict) -> Path:
    return encode_patch_to_file(edit, tmp_path / "patch.safetensors")


def _real(path: Path, name: str = W, ckpt: Path | None = None) -> torch.Tensor:
    return read_single_tensor(path, name, ckpt_file=ckpt, real=True)


def test_zero_edit_and_untouched_values_keep_exact_bytes(tmp_path: Path) -> None:
    index = BaseModelIndex(_model(tmp_path / "m"))
    weight, scale = index.get_tensor(W), index.get_tensor(S)
    same, same_scale = fp8.encode_edit(weight, scale, BLOCK, torch.zeros(10, 14))
    assert torch.equal(_bytes(same), _bytes(weight)) and torch.equal(same_scale, scale)

    delta = torch.zeros(10, 14)
    delta[0, 0] = 100.0  # far outside its block's range, so only that block's scale grows
    edited, new_scale = fp8.encode_edit(weight, scale, BLOCK, delta)
    assert (new_scale != scale).nonzero().tolist() == [[0, 0]]
    assert torch.equal(_bytes(edited[4:]), _bytes(weight[4:]))
    assert torch.equal(_bytes(edited[:, 4:]), _bytes(weight[:, 4:]))
    want = fp8.decode(weight, scale, BLOCK)[0, 0] + 100
    assert fp8.decode(edited, new_scale, BLOCK)[0, 0] == pytest.approx(float(want), rel=0.04)


@pytest.mark.parametrize("edit", ["dense", "rows", "low_rank"])
def test_fp8_edit_lands_pushes_pair_rolls_back_and_exports(tmp_path: Path, edit: str) -> None:
    model = _model(tmp_path / "m")
    store = DeltaStore(model, tmp_path / "ckpts")
    base = _real(model)
    u, v = torch.full((10, 1), 2.0), torch.full((14, 1), 1.5)
    dense = u @ v.T

    def value():
        return {
            "dense": dense.clone(),
            "rows": rows([2, 9], torch.full((2, 14), 3.0)),
            "low_rank": low_rank(u.clone(), v.clone()),
        }[edit]

    want = base.clone()
    if edit == "rows":
        want[[2, 9]] += 3.0
    else:
        want += dense

    rec, push = store_edit(store, patch_path=_patch(tmp_path, {B: value(), W: value()}))
    assert [n for n, _ in push] == [W, S, B]  # the FP8 pair goes first and together
    saved = store.ckpts_dir / rec.file
    got = _real(model, ckpt=saved)
    assert torch.allclose(got, want, rtol=0.07, atol=0.05)
    assert rec.survival[W].kept == pytest.approx(1, abs=0.05)
    assert rec.touched_tensors[W].frob_norm == pytest.approx(float((got - base).norm()), rel=1e-3)

    # Standalone, offline and streamed exports hold exactly what was pushed, across both shards
    for out in (store.export_checkpoint(tmp_path / "ex"), materialize_delta_file(model, saved, tmp_path / "mat")):
        exported = BaseModelIndex(out)
        for name, tensor in push:
            assert torch.equal(_bytes(exported.get_tensor(name)), _bytes(tensor))
    # Failure recovery can restore the live scale by name
    assert torch.equal(dict(store.active_weights([S]))[S], dict(push)[S])

    _, back = store.set_live("base")
    index = BaseModelIndex(model)
    assert {n for n, _ in back} == {W, S, B}
    assert all(torch.equal(_bytes(t), _bytes(index.get_tensor(n))) for n, t in back)


def test_chained_fp8_edits_do_not_accumulate_rounding(tmp_path: Path) -> None:
    model = _model(tmp_path / "m")
    store = DeltaStore(model, tmp_path / "ckpts")
    once = _patch(tmp_path, {W: torch.full((10, 14), 1.0)})
    _, direct = store_edit(store, patch_path=once)
    store.set_live("base")
    for _ in range(8):
        store_edit(store, patch_path=_patch(tmp_path, {W: torch.full((10, 14), 0.125)}))
    chained = dict(store.active_weights())
    assert all(torch.equal(_bytes(chained[n]), _bytes(t)) for n, t in direct)


def test_survival_reports_a_lost_step_even_after_a_large_one(tmp_path: Path) -> None:
    store = DeltaStore(_model(tmp_path / "m"), tmp_path / "ckpts")
    store_edit(store, patch_path=_patch(tmp_path, {B: torch.full((10, 14), 50.0)}))
    rec, _ = store_edit(store, patch_path=_patch(tmp_path, {B: torch.full((10, 14), 1e-4)}))
    assert rec.survival[B].kept == 0 and B in rec.mostly_lost
    reopened = DeltaStore(tmp_path / "m", tmp_path / "ckpts")
    assert reopened.checkpoints[rec.id].survival == rec.survival
    assert rec.touched_tensors[B].frob_norm == pytest.approx(50 * 140**0.5, rel=0.01)
    # Repeated row indices add up, and the report agrees
    rec, _ = store_edit(store, patch_path=_patch(tmp_path, {B: rows([1, 1], torch.ones((2, 14)) * 8)}), from_ref="base")
    assert rec.survival[B].kept == pytest.approx(1, abs=0.01)
    assert rec.touched_tensors[B].n_changed_params == 14
    assert rec.touched_tensors[B].frob_norm == pytest.approx(16 * 14**0.5, rel=0.01)


def test_scale_conflicts_are_refused(tmp_path: Path) -> None:
    model = _model(tmp_path / "m")
    store = DeltaStore(model, tmp_path / "ckpts")
    index = BaseModelIndex(model)
    weight, scale = raw(index.get_tensor(W)), raw(index.get_tensor(S) * 2)
    with pytest.raises(ValueError, match="do not edit both"):
        store_edit(store, patch_path=_patch(tmp_path, {W: torch.ones(10, 14), S: scale}))
    store_edit(store, patch_path=_patch(tmp_path, {W: torch.ones(10, 14)}))
    with pytest.raises(ValueError, match="do not edit both"):
        store_edit(store, patch_path=_patch(tmp_path, {S: scale}))
    with pytest.raises(ValueError, match="in the same call"):
        store_edit(store, patch_path=_patch(tmp_path, {W: weight}))
    _, push = store_edit(store, patch_path=_patch(tmp_path, {W: weight, S: scale}))
    assert torch.equal(dict(push)[S], scale.tensor)
    # Raw weight alone from base also restores the base scale
    _, push = store_edit(store, patch_path=_patch(tmp_path, {W: weight}), from_ref="base")
    assert torch.equal(dict(push)[S], index.get_tensor(S))


def test_unknown_block_size_is_refused_not_guessed(tmp_path: Path) -> None:
    store = DeltaStore(_model(tmp_path / "m", block=False), tmp_path / "ckpts")
    with pytest.raises(ValueError, match="cannot add an edit"):
        store_edit(store, patch_path=_patch(tmp_path, {W: torch.ones(10, 14)}))


def test_stored_numbers_by_default_and_hf_replay_in_both_layouts(tmp_path: Path) -> None:
    model = _model(tmp_path / "m")
    index = BaseModelIndex(model)
    assert torch.equal(_bytes(read_single_tensor(model, W)), _bytes(index.get_tensor(W)))
    store = DeltaStore(model, tmp_path / "ckpts")
    rec, push = store_edit(store, patch_path=_patch(tmp_path, {W: torch.full((10, 14), 2.0)}))

    def module(**params: torch.Tensor) -> torch.nn.Module:
        root = torch.nn.Module()
        root.l = torch.nn.Module()
        for name, value in params.items():
            root.l.register_parameter(name, torch.nn.Parameter(value.clone(), requires_grad=False))
        return root

    packed = module(weight=index.get_tensor(W), weight_scale_inv=index.get_tensor(S))
    store.apply_to_hf_model(packed)
    assert torch.equal(_bytes(packed.l.weight.data), _bytes(dict(push)[W]))
    assert torch.equal(packed.l.weight_scale_inv.data, dict(push)[S])
    unpacked = module(weight=torch.zeros(10, 14))
    store.apply_to_hf_model(unpacked)
    assert torch.equal(unpacked.l.weight.data, _real(model, ckpt=store.ckpts_dir / rec.file))


@pytest.mark.parametrize("kind", ["additive", "raw_weight", "raw_scale"])
def test_read_single_tensor_enforces_base_sha256_on_fp8_and_scale(tmp_path: Path, kind: str) -> None:
    import shutil

    from safetensors.torch import load_file

    from lwsp.store.base_model import BaseModelMismatchError

    model = _model(tmp_path / "m")
    store = DeltaStore(model, tmp_path / "ckpts")
    patch = {
        "additive": {W: torch.full((10, 14), 2.0)},
        "raw_weight": {W: raw(torch.zeros_like(store.base_index.get_tensor(W)))},
        "raw_scale": {S: raw(store.base_index.get_tensor(S) * 2)},
    }[kind]
    rec, _ = store_edit(store, patch_path=_patch(tmp_path, patch))
    saved = store.ckpts_dir / rec.file

    # Mutate only the FP8 weight shard
    wrong_w = tmp_path / "wrong_w"
    shutil.copytree(model, wrong_w)
    wt = load_file(str(wrong_w / "a.safetensors"))
    wt[W] = (wt[W].to(torch.float32) + 1.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    save_file(wt, str(wrong_w / "a.safetensors"))
    with pytest.raises(BaseModelMismatchError):
        read_single_tensor(wrong_w, W, ckpt_file=saved, real=True)
    with pytest.raises(BaseModelMismatchError):
        read_single_tensor(wrong_w, S, ckpt_file=saved)

    # Mutate only the scale shard
    wrong_s = tmp_path / "wrong_s"
    shutil.copytree(model, wrong_s)
    st = load_file(str(wrong_s / "b.safetensors"))
    st[S] = st[S] * 2.0
    save_file(st, str(wrong_s / "b.safetensors"))
    with pytest.raises(BaseModelMismatchError):
        read_single_tensor(wrong_s, W, ckpt_file=saved, real=True)
    with pytest.raises(BaseModelMismatchError):
        read_single_tensor(wrong_s, S, ckpt_file=saved)


def test_fp8_is_encoded_once_per_step_and_keeps_pairs_together_for_sglang(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types

    import httpx

    from lwsp.inference import sglang as sglang_mod
    from lwsp.inference.sglang import SGLangEngine
    from lwsp.store.apply import touched_names

    model = _model(tmp_path / "m")
    store = DeltaStore(model, tmp_path / "ckpts")

    calls = 0
    orig_encode = fp8.encode_edit

    def counting_encode(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(fp8, "encode_edit", counting_encode)
    rec, _ = store_edit(store, patch_path=_patch(tmp_path, {B: torch.ones(10, 14), W: torch.full((10, 14), 2.0)}))
    assert calls == 2  # once to save and once to serve, not again for the stats or survival

    # touched_names and active_weights keep (W, S) adjacent and first
    entries = store.load_entries(rec.id)
    assert touched_names(store.base_index, entries) == [W, S, B]
    assert [n for n, _ in store.active_weights()] == [W, S, B]

    # SGLangEngine never splits (W, S) across chunks even with chunk_size=1 or separated input order
    seen_batches: list[list[str]] = []

    class _FakeSerializer:
        @staticmethod
        def serialize(pairs, output_str=True):
            seen_batches.append([n for n, _ in pairs])
            return "ok"

    fake_utils = types.ModuleType("sglang.srt.utils")
    fake_utils.MultiprocessingSerializer = _FakeSerializer
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", fake_utils)
    import contextlib

    monkeypatch.setattr(sglang_mod.torch.cuda, "synchronize", lambda _rank: None)
    monkeypatch.setattr(sglang_mod.torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(sglang_mod.torch.cuda, "device", lambda _rank: contextlib.nullcontext())
    monkeypatch.setattr(sglang_mod.torch.cuda, "empty_cache", lambda: None)

    class _FakeTensor:
        def to(self, *_a, **_kw):
            return self

        def contiguous(self):
            return self

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": True})

    real_client = httpx.Client
    monkeypatch.setattr(sglang_mod.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    adapter = SGLangEngine(str(model))
    adapter.push_weights([(B, _FakeTensor()), (W, _FakeTensor()), (S, _FakeTensor())], chunk_size=2)
    assert seen_batches == [[B], [W, S]]
    seen_batches.clear()
    adapter.push_weights([(W, _FakeTensor()), (B, _FakeTensor()), (S, _FakeTensor())], chunk_size=1)
    assert seen_batches == [[W, S], [B]]


def test_hf_replay_supports_buffer_scales_and_raw_fp8_on_unpacked_model(tmp_path: Path) -> None:
    model = _model(tmp_path / "m")
    index = BaseModelIndex(model)
    store = DeltaStore(model, tmp_path / "ckpts")
    rec, push = store_edit(store, patch_path=_patch(tmp_path, {W: torch.full((10, 14), 2.0)}))

    # 1. Scale stored as a PyTorch buffer instead of nn.Parameter
    root = torch.nn.Module()
    root.l = torch.nn.Module()
    root.l.register_parameter("weight", torch.nn.Parameter(index.get_tensor(W).clone(), requires_grad=False))
    root.l.register_buffer("weight_scale_inv", index.get_tensor(S).clone())
    store.apply_to_hf_model(root)
    assert torch.equal(_bytes(root.l.weight.data), _bytes(dict(push)[W]))
    assert torch.equal(root.l.weight_scale_inv, dict(push)[S])

    # 2. Raw FP8 (weight + scale) edit replayed onto an unpacked floating-point Linear (no scale param)
    new_s = index.get_tensor(S) * 2.0
    raw_rec, _ = store_edit(store, patch_path=
        _patch(tmp_path, {W: raw(index.get_tensor(W)), S: raw(new_s)}), from_ref="base"
    )
    unpacked = torch.nn.Module()
    unpacked.l = torch.nn.Module()
    unpacked.l.register_parameter("weight", torch.nn.Parameter(torch.zeros(10, 14), requires_grad=False))
    store.apply_to_hf_model(unpacked, ref=raw_rec.id)
    assert torch.equal(unpacked.l.weight.data, fp8.decode(index.get_tensor(W), new_s, BLOCK))


def test_malformed_weight_block_size_in_config_does_not_crash(tmp_path: Path) -> None:
    model = _model(tmp_path / "m", block=False)
    (model / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "fp8", "weight_block_size": [True, "4"]}})
    )
    assert BaseModelIndex(model).fp8_block(W) is None
