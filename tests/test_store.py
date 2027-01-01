"""Unit tests for lwsp-delta/v1 safetensors DeltaStore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lwsp.store.export import materialize_delta_file
from lwsp.store.format import encode_patch_to_file
from lwsp.store.store import DeltaStore
from lwsp.types import low_rank, raw, rows
from tests.helpers import make_model, store_edit


def test_dense_row_sparse_low_rank_and_checkout(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    base = make_model(model_dir)
    store = DeltaStore(model_dir, tmp_path / "ckpts", model_id="fake-model")

    # #1: Row-sparse lm_head edit
    d_row = torch.full((2, 16), 1.5, dtype=torch.float32)
    p1 = encode_patch_to_file({"lm_head.weight": rows([3, 10], d_row)}, tmp_path / "p1.safetensors")
    rec1, push1 = store_edit(store, patch_path=p1, note="boost rows 3,10")
    assert rec1.id == 1
    assert len(push1) == 1 and push1[0][0] == "lm_head.weight"
    expected_lm1 = (base["lm_head.weight"].float().clone())
    expected_lm1[3] += 1.5
    expected_lm1[10] += 1.5
    assert torch.equal(push1[0][1], expected_lm1.to(torch.bfloat16))
    assert rec1.touched_tensors["lm_head.weight"].kind == "row_sparse"
    assert rec1.touched_tensors["lm_head.weight"].n_changed_params == 32

    # #2: Low-rank edit on MLP stacked on top of #1
    u = torch.randn((16, 2), dtype=torch.float32) * 0.1
    v = torch.randn((32, 2), dtype=torch.float32) * 0.1
    p2 = encode_patch_to_file({"model.layers.0.mlp.down_proj.weight": low_rank(u, v)}, tmp_path / "p2.safetensors")
    rec2, push2 = store_edit(store, patch_path=p2, note="rank-2 mlp")
    assert rec2.id == 2
    assert set(rec2.touched_tensors.keys()) == {"lm_head.weight", "model.layers.0.mlp.down_proj.weight"}
    # Transition pushed both lm_head (already modified) and mlp
    push2_map = dict(push2)
    expected_mlp = (base["model.layers.0.mlp.down_proj.weight"].float() + u @ v.T).to(torch.bfloat16)
    assert torch.equal(push2_map["model.layers.0.mlp.down_proj.weight"], expected_mlp)

    # Tag #2 and checkout back to #1 -> must revert MLP to exact base without re-pushing unchanged lm_head!
    store.tag("best_v1", "#2")
    rec_back, push_back = store.set_live("#1")
    assert rec_back.id == 1
    push_back_map = dict(push_back)
    assert set(push_back_map.keys()) == {"model.layers.0.mlp.down_proj.weight"}
    assert torch.equal(push_back_map["model.layers.0.mlp.down_proj.weight"], base["model.layers.0.mlp.down_proj.weight"])
    active_map = dict(store.active_weights())
    assert torch.equal(active_map["lm_head.weight"], expected_lm1.to(torch.bfloat16))

    # Checkout base reverts lm_head too
    rec_base, push_base = store.set_live("base")
    assert rec_base.id == 0
    assert torch.equal(dict(push_base)["lm_head.weight"], base["lm_head.weight"])

    # Checkout by tag restores #2 cleanly
    rec_tag, push_tag = store.set_live("best_v1")
    assert rec_tag.id == 2
    assert torch.equal(dict(push_tag)["model.layers.0.mlp.down_proj.weight"], expected_mlp)


def test_fp32_accumulation_prevents_bf16_underflow(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    base = make_model(model_dir)
    store = DeltaStore(model_dir, tmp_path / "ckpts")

    # Apply 10 tiny +0.001 steps to model.norm.weight (base=1.0; single +0.001 rounds to 0 in bf16!)
    tiny = torch.full((16,), 0.001, dtype=torch.float32)
    p = encode_patch_to_file({"model.norm.weight": tiny}, tmp_path / "tiny.safetensors")
    last_push = None
    for _ in range(10):
        _, last_push = store_edit(store, patch_path=p)
    assert last_push is not None
    # Accumulated FP32 delta is +0.010, which visibly changes bf16(1.0 + 0.01) != 1.0!
    actual = dict(last_push)["model.norm.weight"]
    expected = (base["model.norm.weight"].float() + 0.010).to(torch.bfloat16)
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, base["model.norm.weight"])


def test_raw_fp8_override_and_export(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    base = make_model(model_dir)
    store = DeltaStore(model_dir, tmp_path / "ckpts")

    new_fp8 = torch.zeros_like(base["model.layers.1.mlp.down_proj.weight"])
    new_scale = torch.ones_like(base["model.layers.1.mlp.down_proj.weight_scale_inv"]) * 0.25
    p_fp8 = encode_patch_to_file(
        {
            "model.layers.1.mlp.down_proj.weight": raw(new_fp8),
            "model.layers.1.mlp.down_proj.weight_scale_inv": raw(new_scale),
        },
        tmp_path / "fp8.safetensors",
    )
    rec, push = store_edit(store, patch_path=p_fp8, note="fp8 raw replace")
    assert rec.touched_tensors["model.layers.1.mlp.down_proj.weight"].kind == "raw"
    assert dict(push)["model.layers.1.mlp.down_proj.weight"].dtype == torch.float8_e4m3fn

    # Zero-copy symlink export
    out_sym = store.export_checkpoint(tmp_path / "export_sym", standalone=False)
    assert (out_sym / "model-00001-of-00002.safetensors").is_symlink()
    assert (out_sym / "lwsp_edits.safetensors").exists()
    idx = json.loads((out_sym / "model.safetensors.index.json").read_text())
    assert idx["weight_map"]["model.layers.1.mlp.down_proj.weight"] == "lwsp_edits.safetensors"
    assert idx["weight_map"]["lm_head.weight"] == "model-00001-of-00002.safetensors"

    # Standalone export (no symlinks)
    out_full = store.export_checkpoint(tmp_path / "export_full", standalone=True)
    assert not (out_full / "model-00001-of-00002.safetensors").is_symlink()
    assert not (out_full / "model-00002-of-00002.safetensors").is_symlink()
    with safe_open(str(out_full / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as f:
        assert torch.equal(f.get_tensor("model.layers.1.mlp.down_proj.weight").view(torch.uint8), new_fp8.view(torch.uint8))


def test_diff_between_two_checkpoints_and_apply_to_hf_model(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    base = make_model(model_dir)
    store = DeltaStore(model_dir, tmp_path / "ckpts")

    p1 = encode_patch_to_file({"model.norm.weight": torch.full((16,), 0.5)}, tmp_path / "p1.safetensors")
    store_edit(store, patch_path=p1)
    p2 = encode_patch_to_file({"model.norm.weight": torch.full((16,), 0.25)}, tmp_path / "p2.safetensors")
    store_edit(store, patch_path=p2)

    d = store.diff("#2", "#1")
    assert "model.norm.weight" in d
    assert pytest.approx(d["model.norm.weight"].max_abs, abs=1e-2) == 0.25

    # Verify apply_to_hf_model replays #2 onto a dummy torch module
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.norm = torch.nn.Module()
            self.model.norm.weight = torch.nn.Parameter(base["model.norm.weight"].clone())

    m = DummyModel()
    applied = store.apply_to_hf_model(m, ref="#2")
    assert applied == ["model.norm.weight"]
    expected = (base["model.norm.weight"].float() + 0.75).to(torch.bfloat16)
    assert torch.equal(m.model.norm.weight.data, expected)


def test_reopen_store_adopts_manifest_model_id_and_rejects_mismatch(tmp_path: Path) -> None:
    model_dir = tmp_path / "snapshots" / "abc123def"
    other_model_dir = tmp_path / "snapshots" / "other999"
    make_model(model_dir)
    make_model(other_model_dir)
    ckpts_dir = tmp_path / "ckpts"

    store = DeltaStore(model_dir, ckpts_dir, model_id="Qwen/Fake-8B")
    p1 = encode_patch_to_file({"model.norm.weight": torch.full((16,), 0.5)}, tmp_path / "p1.safetensors")
    store_edit(store, patch_path=p1)

    # Omitting model_id on reopen (e.g., client.load_hf) adopts the manifest's model_id
    reopened = DeltaStore(model_dir, ckpts_dir)
    assert reopened.model_id == "Qwen/Fake-8B"
    assert reopened.active_id == 1

    # Explicit matching model_id succeeds
    reopened_exact = DeltaStore(model_dir, ckpts_dir, model_id="Qwen/Fake-8B")
    assert reopened_exact.active_id == 1

    # Explicit mismatching model_id is rejected
    with pytest.raises(ValueError, match="different base model"):
        DeltaStore(model_dir, ckpts_dir, model_id="Qwen/Other-8B")

    # Different model_dir is still rejected even when model_id is omitted
    with pytest.raises(ValueError, match="different base model"):
        DeltaStore(other_model_dir, ckpts_dir)


def test_export_replacement_preserves_previous_on_failure(tmp_path, monkeypatch):
    model = tmp_path / "model"
    make_model(model)
    store = DeltaStore(model, tmp_path / "ckpts")
    store_edit(store, patch_path=encode_patch_to_file({"model.norm.weight": torch.ones(16)}, tmp_path / "p"))
    out = store.export_checkpoint(tmp_path / "export")
    assert (out / "lwsp_edits.safetensors").is_file()
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise OSError("disk full")

        patch.setattr("lwsp.store.export._Export.write_to", fail)
        with pytest.raises(OSError, match="disk full"):
            store.export_checkpoint(out, standalone=True)
    assert (out / "lwsp_edits.safetensors").is_file()
    store.export_checkpoint(out, standalone=True)
    assert not (out / "lwsp_edits.safetensors").exists()
    assert not any(p.is_symlink() for p in out.iterdir())
    store.export_checkpoint(out)
    assert (out / "lwsp_edits.safetensors").is_file()
    (out / "notes").write_text("keep")
    with pytest.raises(ValueError, match="unmanaged"):
        store.export_checkpoint(out)
    assert (out / "notes").read_text() == "keep"


def test_export_fallback_when_atomic_swap_unsupported_and_rejects_file_or_corrupt_marker(
    tmp_path: Path, monkeypatch
) -> None:
    import lwsp.store.export as store_module

    model = tmp_path / "model"
    make_model(model)
    store = DeltaStore(model, tmp_path / "ckpts")
    store_edit(store, patch_path=encode_patch_to_file({"model.norm.weight": torch.ones(16)}, tmp_path / "p"))
    out = store.export_checkpoint(tmp_path / "export")
    assert (out / "lwsp_edits.safetensors").is_file()

    # Simulate FUSE / gVisor where renameat2(RENAME_EXCHANGE) returns EINVAL
    monkeypatch.setattr(store_module, "_atomic_swap_dirs", lambda stage, dst: False)
    store.export_checkpoint(out, standalone=True)
    assert not (out / "lwsp_edits.safetensors").exists()
    assert not any(p.is_symlink() for p in out.iterdir())

    # Corrupted marker is treated as unmanaged
    (out / ".lwsp-export.json").write_text("{not-json")
    with pytest.raises(ValueError, match="unmanaged"):
        store.export_checkpoint(out)

    # Regular file destination raises ValueError instead of NotADirectoryError
    existing_file = tmp_path / "regular_file.txt"
    existing_file.write_text("do not overwrite")
    with pytest.raises(ValueError, match="non-directory"):
        store.export_checkpoint(existing_file)
    assert existing_file.read_text() == "do not overwrite"


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_export_fallback_keeps_previous_on_publish_error(tmp_path, monkeypatch, rollback_fails):
    import lwsp.store.export as store_module

    model = tmp_path / "base"
    make_model(model)
    store = DeltaStore(model, tmp_path / "ckpts")
    out = store.export_checkpoint(tmp_path / "export", standalone=True)
    original = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    monkeypatch.setattr(store_module, "_atomic_swap_dirs", lambda stage, dst: False)
    replace = Path.replace

    def fail_publish(src, dst):
        if dst == out:
            if src.name == "model":
                raise OSError("publication failed")
            if rollback_fails:
                raise OSError("restore failed")
        return replace(src, dst)

    monkeypatch.setattr(Path, "replace", fail_publish)
    with pytest.raises(OSError, match="publication failed") as failure:
        store.export_checkpoint(out)
    backups = list(tmp_path.glob(".lwsp-previous-*"))
    if rollback_fails:
        previous, = backups
        assert str(previous) in failure.value.__notes__[0]
    else:
        assert not backups
        previous = out
    assert {p.name: p.read_bytes() for p in previous.iterdir() if p.is_file()} == original


def test_replay_unwrapped_text_model(tmp_path):
    model_dir = tmp_path / "qwen"
    model_dir.mkdir()
    name = "model.language_model.embed_tokens.weight"
    base = torch.ones((8, 4), dtype=torch.bfloat16)
    save_file({name: base}, model_dir / "model.safetensors")
    store = DeltaStore(model_dir, tmp_path / "ckpts")
    patch = encode_patch_to_file({name: rows([2], -base[2:3].float())}, tmp_path / "patch")
    store_edit(store, patch_path=patch)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.embed_tokens = torch.nn.Embedding(8, 4, dtype=base.dtype)
    assert store.apply_to_hf_model(model) == [name]
    base[2].zero_()
    assert torch.equal(model.model.embed_tokens.weight, base)
    model.model.embed_tokens = torch.nn.Embedding(8, 5)
    with pytest.raises(ValueError, match="Shape mismatch"):
        store.apply_to_hf_model(model)
    model.model.language_model = torch.nn.Module()
    model.model.language_model.embed_tokens = torch.nn.Embedding(8, 4, dtype=base.dtype)
    store.apply_to_hf_model(model)
    assert torch.equal(model.model.language_model.embed_tokens.weight, base)


def test_single_file_export_has_no_stale_base_weights(tmp_path):
    model_dir = tmp_path / "hf"
    model_dir.mkdir()
    base = torch.ones(4)
    save_file({"a": base, "b": base.clone()}, model_dir / "model.safetensors")
    store = DeltaStore(model_dir, tmp_path / "ckpts")
    store_edit(store, patch_path=encode_patch_to_file({"a": base}, tmp_path / "patch"))
    out = store.export_checkpoint(tmp_path / "out")
    assert list(out.glob("*.safetensors")) == [out / "model.safetensors"]
    with safe_open(out / "model.safetensors", framework="pt") as f:
        assert torch.equal(f.get_tensor("a"), base * 2)
        assert torch.equal(f.get_tensor("b"), base)
    assert torch.equal(store.base_index.get_tensor("a"), base)


def test_base_model_index_bounded_lru_cache(tmp_path: Path, monkeypatch) -> None:
    from lwsp.store.base_model import BaseModelIndex

    model_dir = tmp_path / "hf_lru"
    model_dir.mkdir()
    # 3 tensors of 64 bytes each (16 float32s) + 1 oversized tensor of 256 bytes (64 float32s)
    t_a = torch.arange(16, dtype=torch.float32)
    t_b = torch.arange(16, 32, dtype=torch.float32)
    t_c = torch.arange(32, 48, dtype=torch.float32)
    t_big = torch.ones(64, dtype=torch.float32)
    save_file({"a": t_a, "b": t_b, "c": t_c, "big": t_big}, model_dir / "model.safetensors")

    # Budget fits exactly 2 of the 64-byte tensors (128 bytes)
    idx = BaseModelIndex(model_dir, cache_max_bytes=128)
    assert torch.equal(idx.get_tensor("a"), t_a)
    assert torch.equal(idx.get_tensor("b"), t_b)
    assert idx.cache_misses == 2 and idx.cache_hits == 0 and idx.cache_bytes == 128

    # Touch "a" -> cache hit, promotes "a" so "b" is now least-recently-used
    assert torch.equal(idx.get_tensor("a"), t_a)
    assert idx.cache_hits == 1

    # Load "c" -> evicts "b", keeps "a" and "c"
    assert torch.equal(idx.get_tensor("c"), t_c)
    assert idx.cache_bytes == 128
    assert torch.equal(idx.get_tensor("a"), t_a)
    assert idx.cache_hits == 2

    # Oversized tensor (256 B > 128 B budget) loads cleanly without evicting existing entries
    assert torch.equal(idx.get_tensor("big"), t_big)
    assert idx.cache_bytes == 128
    assert torch.equal(idx.get_tensor("c"), t_c)
    assert idx.cache_hits == 3

    # clear_cache() reports freed bytes and empties cache
    assert idx.clear_cache() == 128
    assert idx.cache_bytes == 0

    # LWSP_BASE_CACHE_MB=0 disables caching cleanly
    monkeypatch.setenv("LWSP_BASE_CACHE_MB", "0")
    idx_off = BaseModelIndex(model_dir)
    assert idx_off.cache_max_bytes == 0
    assert torch.equal(idx_off.get_tensor("a"), t_a)
    assert idx_off.cache_bytes == 0
    assert idx_off.cache_hits == 0


def test_apply_to_hf_model_handles_tied_lm_head_alias(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_tied"
    model_dir.mkdir()
    base = torch.ones((8, 4), dtype=torch.bfloat16)
    save_file({"model.embed_tokens.weight": base, "lm_head.weight": base.clone()}, model_dir / "model.safetensors")
    store = DeltaStore(model_dir, tmp_path / "ckpts")
    patch = encode_patch_to_file({"lm_head.weight": rows([1], torch.ones((1, 4)) * 2.0)}, tmp_path / "patch.safetensors")
    store_edit(store, patch_path=patch)

    class _TiedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(8, 4, dtype=torch.bfloat16)
            self.model.embed_tokens.weight.data.copy_(base)
            self.lm_head = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
            self.lm_head.weight = self.model.embed_tokens.weight  # tied alias!

    m = _TiedModel()
    assert "lm_head.weight" not in dict(m.named_parameters())
    assert store.apply_to_hf_model(m) == ["lm_head.weight"]
    assert float(m.lm_head.weight[1, 0].item()) == 3.0
    assert float(m.model.embed_tokens.weight[1, 0].item()) == 3.0


def test_minimal_transition_skips_unchanged_tensors(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    make_model(model_dir)
    store = DeltaStore(model_dir, tmp_path / "ckpts")

    # #1 touches lm_head
    p1 = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)))}, tmp_path / "p1.safetensors")
    _, push1 = store_edit(store, patch_path=p1)
    assert [k for k, _ in push1] == ["lm_head.weight"]

    # #2 stacks an MLP edit on top of #1 -> must NOT re-push unchanged lm_head!
    p2 = encode_patch_to_file(
        {"model.layers.0.mlp.down_proj.weight": low_rank(torch.ones((16, 1)) * 0.1, torch.ones((32, 1)) * 0.1)},
        tmp_path / "p2.safetensors",
    )
    _, push2 = store_edit(store, patch_path=p2)
    assert [k for k, _ in push2] == ["model.layers.0.mlp.down_proj.weight"]

    # Checkout #1 -> only reverts MLP, does NOT re-push unchanged lm_head
    _, push_back = store.set_live("#1")
    assert [k for k, _ in push_back] == ["model.layers.0.mlp.down_proj.weight"]

    # Checkout same ref -> zero tensors pushed
    _, push_noop = store.set_live("#1")
    assert push_noop == []


def test_prune_reclaims_untagged_and_keeps_monotonic_ids(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    make_model(model_dir)
    store = DeltaStore(model_dir, tmp_path / "ckpts")

    for i in range(1, 5):
        p = encode_patch_to_file({"lm_head.weight": rows([i], torch.ones((1, 16)))}, tmp_path / f"p{i}.safetensors")
        store_edit(store, patch_path=p, from_ref="base", note=f"try {i}")

    store.tag("winner", "#2")
    store.set_live("#1")  # active=#1, tagged=#2, untagged non-active=#3, #4

    pruned = store.prune(keep_refs=["#3"])
    assert pruned == [4]
    assert not (store.ckpts_dir / "0004.safetensors").exists()
    assert (store.ckpts_dir / "0003.safetensors").exists()

    # Next checkpoint ID must be #5 (never reuses #4 even after reopen)
    reopened = DeltaStore(model_dir, tmp_path / "ckpts")
    p5 = encode_patch_to_file({"lm_head.weight": rows([5], torch.ones((1, 16)))}, tmp_path / "p5.safetensors")
    rec5, _ = store_edit(reopened, patch_path=p5, from_ref="base")
    assert rec5.id == 5

    # Pruning without keep_refs drops #1 and #3 (active=#5, tagged=#2, base=#0 remain)
    assert reopened.prune() == [1, 3]
    assert set(reopened.checkpoints.keys()) == {0, 2, 5}
    assert reopened.prune() == []


def test_delta_store_edge_cases_rank_promotion_zero_cancel_raw_tags_and_nan(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    base = make_model(model_dir)
    store = DeltaStore(model_dir, tmp_path / "ckpts")

    # 1. NaN / Inf rejection in encode_patch_to_file
    with pytest.raises(ValueError, match="Non-finite"):
        encode_patch_to_file({"model.norm.weight": torch.tensor([float("nan")] * 16)}, tmp_path / "nan.safetensors")
    with pytest.raises(ValueError, match="Non-finite"):
        encode_patch_to_file({"lm_head.weight": rows([0], torch.full((1, 16), float("inf")))}, tmp_path / "inf.safetensors")
    with pytest.raises(ValueError, match="Non-finite"):
        encode_patch_to_file(
            {"model.layers.0.mlp.down_proj.weight": low_rank(torch.full((16, 1), float("nan")), torch.ones((32, 1)))},
            tmp_path / "lr_nan.safetensors",
        )

    # 2. Invalid tag names rejected
    for bad in ("", "   ", "base", "current", "#1"):
        with pytest.raises(ValueError, match="Invalid tag name"):
            store.tag(bad)

    # 3. Row-sparse exact cancellation removes the entry cleanly
    p_add = encode_patch_to_file({"lm_head.weight": rows([4], torch.ones((1, 16)) * 2.0)}, tmp_path / "add.safetensors")
    p_sub = encode_patch_to_file({"lm_head.weight": rows([4], torch.ones((1, 16)) * -2.0)}, tmp_path / "sub.safetensors")
    store_edit(store, patch_path=p_add)
    rec_zero, push_zero = store_edit(store, patch_path=p_sub)
    assert rec_zero.touched_tensors == {}
    assert torch.equal(dict(push_zero)["lm_head.weight"], base["lm_head.weight"])

    # 4. Low-rank composition exceeding min(shape)//4 promotes losslessly to dense
    # shape=(16, 32) -> min(shape)//4 == 4; stacking rank-3 + rank-3 -> rank 6 > 4 -> dense
    u1, v1 = torch.ones((16, 3)) * 0.1, torch.ones((32, 3)) * 0.2
    u2, v2 = torch.ones((16, 3)) * 0.3, torch.ones((32, 3)) * 0.4
    p_lr1 = encode_patch_to_file({"model.layers.0.mlp.down_proj.weight": low_rank(u1, v1)}, tmp_path / "lr1.safetensors")
    p_lr2 = encode_patch_to_file({"model.layers.0.mlp.down_proj.weight": low_rank(u2, v2)}, tmp_path / "lr2.safetensors")
    rec_lr1, _ = store_edit(store, patch_path=p_lr1, from_ref="base")
    assert rec_lr1.touched_tensors["model.layers.0.mlp.down_proj.weight"].kind == "low_rank"
    rec_lr2, push_lr2 = store_edit(store, patch_path=p_lr2)
    assert rec_lr2.touched_tensors["model.layers.0.mlp.down_proj.weight"].kind == "dense"
    expected_mlp = (base["model.layers.0.mlp.down_proj.weight"].float() + u1 @ v1.T + u2 @ v2.T).to(torch.bfloat16)
    assert torch.equal(dict(push_lr2)["model.layers.0.mlp.down_proj.weight"], expected_mlp)

    # 5. Additive delta on top of a raw override is rejected
    p_raw = encode_patch_to_file(
        {"model.norm.weight": raw(torch.zeros((16,), dtype=torch.bfloat16))},
        tmp_path / "raw.safetensors",
    )
    store_edit(store, patch_path=p_raw, from_ref="base")
    p_dense = encode_patch_to_file({"model.norm.weight": torch.ones((16,))}, tmp_path / "dense.safetensors")
    with pytest.raises(ValueError, match="Cannot apply an additive FP32 delta on top of a raw native override"):
        store_edit(store, patch_path=p_dense)


def test_materialize_delta_file_and_repo_and_tar_streaming(tmp_path: Path) -> None:
    import io
    import tarfile

    from lwsp.store.base_model import BaseModelIndex
    from lwsp.store.export import materialize_delta_file, materialize_repo
    from lwsp.store.format import read_patch_metadata

    model_dir = tmp_path / "hf_model"
    base = make_model(model_dir)
    store = DeltaStore(model_dir, tmp_path / "ckpts", model_id="Qwen/Fake-8B")

    p1 = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)) * 3.0)}, tmp_path / "p1.safetensors")
    store_edit(store, patch_path=p1, note="edit 1")
    store.tag("winner", "#1")
    p2 = encode_patch_to_file({"model.norm.weight": torch.full((16,), 0.5)}, tmp_path / "p2.safetensors")
    store_edit(store, patch_path=p2, note="edit 2")

    # 1. read_patch_metadata exposes base_model & ckpt_id without loading tensors
    ckpt1_file = store.ckpts_dir / "0001.safetensors"
    meta = read_patch_metadata(ckpt1_file)
    assert meta["base_model"] == "Qwen/Fake-8B"
    assert meta["ckpt_id"] == "1"

    # 2. materialize_delta_file produces exact HF checkpoint from local cache + tiny delta
    out_single = materialize_delta_file(model_dir, ckpt1_file, tmp_path / "mat_single", standalone=False)
    idx_single = BaseModelIndex(out_single)
    expected_lm1 = base["lm_head.weight"].float().clone()
    expected_lm1[2] += 3.0
    assert torch.equal(idx_single.get_tensor("lm_head.weight"), expected_lm1.to(torch.bfloat16))
    assert torch.equal(idx_single.get_tensor("model.norm.weight"), base["model.norm.weight"])
    # Untouched shard is symlinked when standalone=False
    assert (out_single / "model-00002-of-00002.safetensors").is_symlink()

    # 3. Stream full repo (.tar.gz) and materialize any ref from extracted repo
    probe_file = tmp_path / "human_probes.jsonl"
    probe_file.write_text('{"ckpt_id": 1}\n', encoding="utf-8")
    repo_bytes = b"".join(store.iter_repo_tar_gz_chunks(extra_files={"human_probes.jsonl": probe_file}))
    repo_dir = tmp_path / "extracted_repo"
    with tarfile.open(fileobj=io.BytesIO(repo_bytes), mode="r:gz") as tar:
        names = set(tar.getnames())
        assert {"ckpts/index.json", "ckpts/0001.safetensors", "ckpts/0002.safetensors", "human_probes.jsonl"} == names
        tar.extractall(repo_dir, filter="data")

    out_repo, cid, mid = materialize_repo(repo_dir, tmp_path / "mat_repo", ref="winner", model_dir=model_dir, standalone=True)
    assert cid == 1 and mid == "Qwen/Fake-8B"
    assert not (out_repo / "model-00002-of-00002.safetensors").is_symlink()
    assert torch.equal(BaseModelIndex(out_repo).get_tensor("lm_head.weight"), expected_lm1.to(torch.bfloat16))

    # 4. Stream full standalone model (.tar) directly without doubling disk space
    tar_bytes = b"".join(store.iter_export_tar_chunks(ref="#2", chunk_bytes=4096))
    streamed_dir = tmp_path / "streamed_model"
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tar:
        tar.extractall(streamed_dir, filter="data")
    idx_streamed = BaseModelIndex(streamed_dir)
    assert torch.equal(idx_streamed.get_tensor("lm_head.weight"), expected_lm1.to(torch.bfloat16))
    expected_norm2 = (base["model.norm.weight"].float() + 0.5).to(torch.bfloat16)
    assert torch.equal(idx_streamed.get_tensor("model.norm.weight"), expected_norm2)
    assert (streamed_dir / "config.json").is_file()
    assert (streamed_dir / "model.safetensors.index.json").is_file()


def _other_weights_same_shapes(src: Path, dst: Path, changed: str) -> Path:
    """Copy a model and nudge one tensor, like a different revision of the same model."""
    import shutil

    from safetensors.torch import load_file

    shutil.copytree(src, dst)
    for shard in dst.glob("*.safetensors"):
        tensors = load_file(str(shard))
        if changed in tensors:
            tensors[changed].view(-1)[0] += 1
            save_file(tensors, str(shard))
    return dst


def test_saved_deltas_refuse_a_different_base_model(tmp_path: Path) -> None:
    from lwsp.store.base_model import BaseModelMismatchError
    from lwsp.store.export import materialize_repo
    from lwsp.store.format import read_patch_metadata

    model = tmp_path / "snapshots" / "abc123"
    make_model(model)
    store = DeltaStore(model, tmp_path / "ckpts", model_id="org/m")
    patch = encode_patch_to_file({"lm_head.weight": rows([3], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    rec, _ = store_edit(store, patch_path=patch)
    saved = store.ckpts_dir / rec.file
    meta = read_patch_metadata(saved)
    assert meta["base_revision"] == "abc123"
    assert set(json.loads(meta["base_sha256"])) == {"lm_head.weight"}

    wrong = _other_weights_same_shapes(model, tmp_path / "wrong", "lm_head.weight")
    same = _other_weights_same_shapes(model, tmp_path / "same", "nothing")
    wrong_store = DeltaStore(wrong, tmp_path / "wrong_ckpts", model_id="org/m")

    # Uploading, materializing a file, and materializing a repo all refuse it
    with pytest.raises(BaseModelMismatchError, match="org/m @ abc123"):
        store_edit(wrong_store, patch_path=saved)
    assert wrong_store.active_id == 0
    with pytest.raises(BaseModelMismatchError):
        materialize_delta_file(wrong, saved, tmp_path / "out1")
    with pytest.raises(BaseModelMismatchError):
        materialize_repo(tmp_path / "ckpts", tmp_path / "out2", model_dir=wrong)
    assert not (tmp_path / "out1").exists() and not (tmp_path / "out2").exists()

    # The same weights in another folder are fine
    materialize_delta_file(same, saved, tmp_path / "out3")
    store_edit(DeltaStore(same, tmp_path / "same_ckpts", model_id="org/m"), patch_path=saved)

    # Resuming a session onto different weights is refused, and the repo stays portable
    manifest = json.loads(store.manifest_path.read_text())
    store.manifest_path.write_text(json.dumps({**manifest, "model_dir": "__relocate__"}))
    with pytest.raises(BaseModelMismatchError):
        DeltaStore(wrong, tmp_path / "ckpts", model_id="org/m")
    # Relocating across HF ID <-> local path succeeds when base_sha256 matches
    relocated = DeltaStore(same, tmp_path / "ckpts", model_id=str(same))
    assert relocated.active_id == 1 and relocated.model_id == str(same)

    # read_single_tensor also enforces base_sha256
    from lwsp.store.read import read_single_tensor

    with pytest.raises(BaseModelMismatchError):
        read_single_tensor(wrong, "lm_head.weight", ckpt_file=saved)
    assert read_single_tensor(same, "lm_head.weight", ckpt_file=saved).shape == (64, 16)


def test_malformed_or_empty_base_sha256_is_rejected(tmp_path: Path) -> None:
    from lwsp.store.base_model import BaseModelIndex, BaseModelMismatchError, verify_base_model

    model = tmp_path / "m"
    make_model(model)
    idx = BaseModelIndex(model)
    for bad in ("not-json", "[]", "{}", '{"lm_head.weight": 123}'):
        p = tmp_path / f"bad_{abs(hash(bad))}.safetensors"
        encode_patch_to_file(
            {"lm_head.weight": rows([3], torch.ones((1, 16)))},
            p,
            metadata={"ckpt_id": "1", "base_sha256": bad},
        )
        with pytest.raises(BaseModelMismatchError):
            verify_base_model(idx, p)


def test_legacy_unfingerprinted_relocation_still_enforces_model_id(tmp_path: Path) -> None:
    model = tmp_path / "m"
    make_model(model)
    ckpts = tmp_path / "legacy_ckpts"
    ckpts.mkdir()
    encode_patch_to_file(
        {"lm_head.weight": rows([3], torch.ones((1, 16)))},
        ckpts / "0001.safetensors",
        metadata={"ckpt_id": "1", "base_model": "org/old"},
    )
    (ckpts / "index.json").write_text(
        json.dumps(
            {
                "format": "lwsp-delta/v1",
                "model_id": "org/old",
                "model_dir": "__relocate__",
                "active_id": 1,
                "next_id": 2,
                "tags": {"base": 0},
                "checkpoints": {
                    "0": {"id": 0, "ref": "#0", "parent": None, "timestamp": 1.0, "note": "base", "tags": ["base"]},
                    "1": {"id": 1, "ref": "#1", "parent": "#0", "timestamp": 2.0, "note": "old", "file": "0001.safetensors"},
                },
            }
        )
    )
    with pytest.warns(UserWarning, match="without base model fingerprints"), pytest.raises(
        ValueError, match="different base model"
    ):
        DeltaStore(model, ckpts, model_id="/local/other-id")


def test_base_model_edited_in_place_is_caught(tmp_path: Path) -> None:
    from lwsp.store.base_model import BaseModelMismatchError

    model = tmp_path / "m"
    make_model(model)
    store = DeltaStore(model, tmp_path / "ckpts")
    store_edit(store, patch_path=
        encode_patch_to_file({"lm_head.weight": rows([3], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    )
    changed = _other_weights_same_shapes(model, tmp_path / "changed", "lm_head.weight")
    for shard in changed.glob("*.safetensors"):
        shard.replace(model / shard.name)
    with pytest.raises(BaseModelMismatchError):
        DeltaStore(model, tmp_path / "ckpts").active_weights()


def test_older_checkpoints_without_fingerprints_load_with_a_warning(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    model = tmp_path / "m"
    make_model(model)
    old = tmp_path / "old.safetensors"
    encode_patch_to_file(
        {"lm_head.weight": rows([3], torch.ones((1, 16)))}, old, metadata={"ckpt_id": "1", "base_model": "org/m"}
    )
    assert load_file(str(old))
    with pytest.warns(UserWarning, match="without base model fingerprints"):
        materialize_delta_file(model, old, tmp_path / "out")
