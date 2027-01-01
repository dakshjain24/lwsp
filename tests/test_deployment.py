from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import lwsp
from lwsp.inference.deployment import Deployment, DeploymentError, SwapCapabilities, SwapMode
from lwsp.inference.mock import MockEngine
from lwsp.inference.vllm import VLLMEngine
from lwsp.server.state import ControlPlaneState
from lwsp.store.apply import validate_entries
from lwsp.store.codecs import (
    BlockFP8Codec,
    Encoding,
    FloatCodec,
    OpaqueCodec,
    codec_for,
    codec_for_encoding,
    encoding_for,
)
from lwsp.store.format import DeltaEntry, encode_patch_to_file
from lwsp.store.store import DeltaStore
from tests.helpers import make_model

W = "model.layers.1.mlp.down_proj.weight"
S = "model.layers.1.mlp.down_proj.weight_scale_inv"


def _store(tmp_path: Path) -> tuple[DeltaStore, Path]:
    model = tmp_path / "m"
    make_model(model)
    store = DeltaStore(model, tmp_path / "ckpts")
    return store, model


def test_codecs_own_encoding_and_materialization(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    index = store.base_index
    assert encoding_for(index, "lm_head.weight").kind == "float"
    fp8 = encoding_for(index, W)
    assert (
        fp8.kind == "fp8_block"
        and fp8.block_size == index.fp8_block(W)
        and fp8.scale_suffix == "_scale_inv"
    )
    assert encoding_for(index, S) == fp8
    assert isinstance(codec_for(index, "lm_head.weight"), FloatCodec)
    assert isinstance(codec_for(index, W), BlockFP8Codec)
    opaque = codec_for_encoding(Encoding(name="int8", kind="opaque", dtype="int8"))
    assert isinstance(opaque, OpaqueCodec) and not opaque.capabilities.additive

    # Raw FP8 weight + raw scale is materialized as the exact pair.
    weight = index.get_tensor(W)
    scale = index.get_tensor(S) * 0.25
    entries = {
        W: DeltaEntry(kind="raw", tensor=torch.zeros_like(weight)),
        S: DeltaEntry(kind="raw", tensor=scale),
    }
    group = codec_for(index, W).materialize(entries, index=index, name=W)
    assert torch.equal(group[W].view(torch.uint8), entries[W].tensor.view(torch.uint8))
    assert torch.equal(group[S], scale)


def test_additive_on_opaque_dtype_is_raw_only(tmp_path: Path) -> None:
    model = tmp_path / "int_model"
    model.mkdir()
    save_file(
        {"packed.weight": torch.arange(16, dtype=torch.int8).reshape(4, 4)},
        str(model / "model.safetensors"),
    )
    store = DeltaStore(model, tmp_path / "ckpts")
    with pytest.raises(ValueError, match="non-float dtype"):
        validate_entries(
            store.base_index, {"packed.weight": DeltaEntry(kind="dense", tensor=torch.ones(4, 4))}
        )


def _fp8_additive(store: DeltaStore, tmp_path: Path) -> None:
    patch = encode_patch_to_file({W: torch.ones(16, 32)}, tmp_path / "fp8_add.safetensors")
    store.edit(patch_path=patch)


class _RawOnly(MockEngine):
    def swap_capabilities(self) -> SwapCapabilities:
        return SwapCapabilities(
            live_additive=frozenset({"float"}),
            live_raw=frozenset({"float", "fp8_block", "opaque"}),
        )


class _ExportOnly(MockEngine):
    def swap_capabilities(self) -> SwapCapabilities:
        return SwapCapabilities(live_additive=frozenset(), live_raw=frozenset())


def test_plan_reports_live_raw_only_and_export_only(tmp_path: Path) -> None:
    store, model = _store(tmp_path)
    _fp8_additive(store, tmp_path)

    live = Deployment(store, MockEngine(str(model))).plan("#1")
    assert live.mode is SwapMode.LIVE_SWAP
    assert live.tensor_names == (W, S)
    assert live.units[0].encoding.kind == "fp8_block"

    raw_only = Deployment(store, _RawOnly(str(model))).plan("#1")
    assert raw_only.mode is SwapMode.RAW_ONLY
    with pytest.raises(DeploymentError, match="raw_only"):
        raw_only.require_live_swap()

    # A complete raw replacement is still live-swappable on the raw-only engine.
    raw_patch = encode_patch_to_file(
        {W: lwsp.raw(store.base_index.get_tensor(W))}, tmp_path / "raw.safetensors"
    )
    store.edit(patch_path=raw_patch, from_ref="base")
    raw_plan = Deployment(store, _RawOnly(str(model))).plan("#2")
    assert raw_plan.mode is SwapMode.LIVE_SWAP

    export = Deployment(store, _ExportOnly(str(model))).plan("#1")
    assert export.mode is SwapMode.EXPORT_ONLY
    with pytest.raises(DeploymentError, match="export_only"):
        export.require_live_swap()


def test_plan_only_requests_physical_companions_that_exist_in_the_model(tmp_path: Path) -> None:
    store = _store(tmp_path)[0]
    store.edit(
        patch_path=encode_patch_to_file(
            {"lm_head.weight": lwsp.rows([1], torch.ones(1, 16) * 0.5)}, tmp_path / "lm.safetensors"
        )
    )
    plan = Deployment(store, MockEngine(str(tmp_path / "m"))).plan("#1")
    assert plan.tensor_names == ("lm_head.weight",)


def test_vllm_module_groups_are_all_or_nothing(tmp_path: Path) -> None:
    store, model = _store(tmp_path)
    engine = VLLMEngine(str(model))
    q, k, v = ("lm_head.weight", "model.norm.weight", "model.layers.0.mlp.down_proj.weight")
    engine._groups = {
        q: frozenset({q, k, v}),
        k: frozenset({q, k, v}),
        v: frozenset({q, k, v}),
    }
    plan = Deployment(store, engine).plan_entries({}, {}, changed_names=[q], companions=[k, v])
    assert plan.mode is SwapMode.LIVE_SWAP
    assert plan.tensor_names == tuple(sorted([q, k, v]))


def test_blocked_plan_refuses_before_touching_the_engine(tmp_path: Path) -> None:
    store, model = _store(tmp_path)
    _fp8_additive(store, tmp_path)
    engine = _RawOnly(str(model))
    engine.start()
    baseline = dict(engine.weights)
    state = ControlPlaneState(store=store, engine=engine, work_dir=tmp_path / "work")

    with pytest.raises(DeploymentError, match="raw_only"):
        asyncio.run(state.serve(live="#1"))
    assert engine.weights == baseline
    assert store.active_id == 0
    assert not state._sync_failed
    assert engine.push_history == []


def test_runtime_unpacks_group_for_float_engine(tmp_path: Path) -> None:
    from lwsp.store.apply import real_weights

    class Unpacked(MockEngine):
        def runtime_dtype(self, spec):
            return torch.bfloat16

        def swap_capabilities(self):
            return SwapCapabilities(live_additive=frozenset({"float"}))

    store, model = _store(tmp_path)
    _fp8_additive(store, tmp_path)
    deployment = Deployment(store, Unpacked(str(model)))
    plan = deployment.plan("#1")
    plan.require_live_swap()
    assert plan.units[0].encoding.dtype == "bfloat16"
    entries = store.load_entries("#1")
    expected = real_weights(store.base_index, entries, W).bfloat16()
    weights = deployment.runtime_weights(store.weights_at(store.checkpoints[1]))
    assert len(weights) == 1 and weights[0][0] == W
    assert torch.equal(weights[0][1], expected)

    engine = deployment.engine
    engine.start()
    state = ControlPlaneState(store=store, engine=engine, work_dir=tmp_path / "work")
    asyncio.run(state.serve(live="#1"))
    assert engine.push_history == [[W]]
    assert torch.equal(engine.weights[W], expected)
    asyncio.run(state.serve(live="base"))
    assert torch.equal(engine.weights[W], real_weights(store.base_index, {}, W).bfloat16())
