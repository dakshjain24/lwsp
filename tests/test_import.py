"""Tests for dual-baseline ingestion, surgical edit/replace/reset, weight/delta/patch reads, and --with CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from typer.testing import CliRunner

import lwsp
from lwsp.cli import app as cli_app
from lwsp.client import Client
from lwsp.compute.bootstrap import build_bootstrap_script
from lwsp.compute.remote import pack_saved_session
from lwsp.compute.session import Session
from lwsp.server.app import create_app
from lwsp.settings import Imports
from lwsp.store.format import encode_patch_to_file
from lwsp.store.peft import read_lora
from lwsp.store.source import classify_checkpoint_source, parse_with_spec
from lwsp.types import LowRank, RawOverride, RowSparse, low_rank, rows
from tests.helpers import launch_config, make_model, make_state, plain, sdk_edit


def _make_peft_lora(
    lora_dir: Path,
    *,
    r: int = 2,
    alpha: float = 4.0,
    use_rslora: bool = False,
    fan_in_fan_out: bool = False,
    use_dora: bool = False,
    base_model_name_or_path: str | None = None,
    alpha_pattern: dict | None = None,
    include_modules_to_save: bool = False,
    extra_tensors: dict[str, torch.Tensor] | None = None,
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Create a PEFT LoRA matching `make_model` shapes:
    - `model.layers.0.mlp.down_proj.weight`: [16, 32]
    - `lm_head.weight`: [64, 16]
    - `model.norm.weight`: [16]
    """
    lora_dir.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, object] = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
        "fan_in_fan_out": fan_in_fan_out,
        "use_dora": use_dora,
    }
    if base_model_name_or_path is not None:
        cfg["base_model_name_or_path"] = base_model_name_or_path
    if alpha_pattern:
        cfg["alpha_pattern"] = alpha_pattern
    (lora_dir / "adapter_config.json").write_text(json.dumps(cfg))

    torch.manual_seed(42)
    if fan_in_fan_out:
        a0 = torch.randn(r, 16) * 0.5
        b0 = torch.randn(32, r) * 0.5
    else:
        a0 = torch.randn(r, 32) * 0.5
        b0 = torch.randn(16, r) * 0.5
    a_lm = torch.randn(r, 16) * 0.5
    b_lm = torch.randn(64, r) * 0.5

    tensors: dict[str, torch.Tensor] = {
        "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": a0,
        "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": b0,
        "base_model.model.lm_head.lora_A.default.weight": a_lm,
        "base_model.model.lm_head.lora_B.default.weight": b_lm,
    }
    if include_modules_to_save:
        tensors["base_model.model.model.norm.modules_to_save.default.weight"] = torch.full(
            (16,), 2.5, dtype=torch.bfloat16
        )
        tensors["base_model.model.model.norm.original_module.weight"] = torch.ones((16,), dtype=torch.bfloat16)
    if extra_tensors:
        tensors.update(extra_tensors)

    save_file(tensors, str(lora_dir / "adapter_model.safetensors"))
    return lora_dir, tensors


def test_read_lora_standard_rslora_fan_in_fan_out_and_errors(tmp_path: Path) -> None:
    # 1. Standard LoRA: scaling = alpha / r = 4 / 2 = 2.0
    d1, raw1 = _make_peft_lora(tmp_path / "lora_std", r=2, alpha=4.0)
    parsed = read_lora(d1, scale=0.5)
    assert set(parsed.keys()) == {"model.layers.0.mlp.down_proj.weight", "lm_head.weight"}
    lr0 = parsed["model.layers.0.mlp.down_proj.weight"]
    assert isinstance(lr0, LowRank)
    expected = (raw1["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"].float() @ raw1["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"].float()) * (4.0 / 2.0) * 0.5
    assert torch.allclose(lr0.U @ lr0.V.T, expected, atol=1e-5)

    # 2. rsLoRA + alpha_pattern
    d2, raw2 = _make_peft_lora(
        tmp_path / "lora_rs",
        r=4,
        alpha=8.0,
        use_rslora=True,
        alpha_pattern={"down_proj": 16.0},
    )
    parsed2 = read_lora(d2)
    lr2 = parsed2["model.layers.0.mlp.down_proj.weight"]
    assert isinstance(lr2, LowRank)
    expected2 = (raw2["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"].float() @ raw2["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"].float()) * (16.0 / 2.0)
    assert torch.allclose(lr2.U @ lr2.V.T, expected2, atol=1e-5)

    # 3. fan_in_fan_out=True transposes B @ A
    d3, raw3 = _make_peft_lora(tmp_path / "lora_fifo", r=2, alpha=2.0, fan_in_fan_out=True)
    lr3 = read_lora(d3)["model.layers.0.mlp.down_proj.weight"]
    assert isinstance(lr3, LowRank)
    expected3 = (raw3["base_model.model.model.layers.0.mlp.down_proj.lora_B.weight"].float() @ raw3["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"].float()).T
    assert lr3.U.shape == (16, 2) and lr3.V.shape == (32, 2)
    assert torch.allclose(lr3.U @ lr3.V.T, expected3, atol=1e-5)

    # 4. modules_to_save becomes RawOverride standalone (and rejects scale != 1 without base)
    d4, _ = _make_peft_lora(tmp_path / "lora_mts", include_modules_to_save=True)
    parsed4 = read_lora(d4)
    assert isinstance(parsed4["model.norm.weight"], RawOverride)
    with pytest.raises(lwsp.InvalidEditError, match="without base weights"):
        read_lora(d4, scale=0.5)

    # 5. DoRA and unknown keys are rejected loudly
    d_dora, _ = _make_peft_lora(tmp_path / "lora_dora", use_dora=True)
    with pytest.raises(lwsp.InvalidEditError, match="DoRA"):
        read_lora(d_dora)
    d_bad, _ = _make_peft_lora(
        tmp_path / "lora_bad", extra_tensors={"base_model.model.lm_head.lora_magnitude_vector": torch.ones(64)}
    )
    with pytest.raises(lwsp.InvalidEditError, match="Unsupported PEFT LoRA tensor key"):
        read_lora(d_bad)


def test_import_lora_full_workflow_patch_delta_replace_reset(tmp_path: Path) -> None:
    state, base = make_state(tmp_path)
    tc = TestClient(create_app(state))
    sdk = Client(base_url="http://testserver", http_client=tc)

    # Confirm check endpoint/SDK and read_lora public export are absent
    assert tc.post("/lwsp/check", json={}).status_code == 404
    assert not hasattr(lwsp, "check")
    assert not hasattr(sdk, "check")
    assert not hasattr(lwsp, "read_lora")

    # 1. Import PEFT LoRA with modules_to_save onto base (#0) as #1 tagged "trained"
    lora_dir, _ = _make_peft_lora(tmp_path / "my_lora", include_modules_to_save=True)
    rec = sdk.import_checkpoint(lora_dir, tag="trained")
    assert sdk.status().active_ref == "#0"  # importing only saves
    sdk.serve("trained")
    assert rec.id == 1
    assert rec.parent == "#0"
    assert "trained" in rec.tags
    assert sdk.status().active_ref == "#1"
    assert sdk.status().tags == {"base": 0, "trained": 1}

    # modules_to_save was imported as an exact FP32 dense delta (not raw), so it stays additive-composable!
    norm_patch = sdk.patch("model.norm.weight", ref="trained")
    assert isinstance(norm_patch, torch.Tensor)
    expected_norm_delta = torch.full((16,), 2.5) - base["model.norm.weight"].float()
    assert torch.allclose(norm_patch, expected_norm_delta, atol=1e-4)

    # 2. lwsp.patch returns exact stored LowRank(U, V) without reading base shards
    lr_patch = sdk.patch("model.layers.0.mlp.down_proj.weight", ref="trained")
    assert isinstance(lr_patch, LowRank)
    assert lr_patch.U.shape == (16, 2) and lr_patch.V.shape == (32, 2)
    assert sdk.patch("model.layers.1.mlp.down_proj.weight", ref="trained") is None
    assert sdk.patch("model.layers.0.mlp.down_proj.weight", ref="base") is None

    # 3. lwsp.delta returns realized FP32 difference between any pair of refs
    dw = sdk.delta("model.layers.0.mlp.down_proj.weight", ref="trained", vs="base")
    w_trained = sdk.weight("model.layers.0.mlp.down_proj.weight", ref="trained", dtype=torch.float32)
    w_base = sdk.weight("model.layers.0.mlp.down_proj.weight", ref="base", dtype=torch.float32)
    assert torch.equal(dw, w_trained - w_base)
    assert torch.equal(sdk.delta("lm_head.weight", ref="trained", vs="trained"), torch.zeros((64, 16)))

    # 4. Pure reset: ablate 1 layer of `trained` without uploading a patch file
    rec_ablate = sdk_edit(sdk,
        reset=["model.layers.0.mlp.down_proj.weight"],
        from_ref="trained",
        tag="no_mlp",
        note="ablate layer 0",
    )
    assert "no_mlp" in rec_ablate.tags
    assert "model.layers.0.mlp.down_proj.weight" not in rec_ablate.touched_tensors
    assert "lm_head.weight" in rec_ablate.touched_tensors
    assert torch.equal(sdk.weight("model.layers.0.mlp.down_proj.weight"), base["model.layers.0.mlp.down_proj.weight"])
    assert torch.equal(sdk.weight("lm_head.weight"), sdk.weight("lm_head.weight", ref="trained"))

    # 5. Atomic mix: add + replace + reset in ONE checkpoint from `trained`
    u_clean = lr_patch.U[:, :1] * 1.5
    v_clean = lr_patch.V[:, :1]
    rec_mix = sdk_edit(sdk,
        add={"model.norm.weight": torch.full((16,), 1.0)},
        replace={"model.layers.0.mlp.down_proj.weight": low_rank(u_clean, v_clean)},
        reset=["lm_head.weight"],
        from_ref="trained",
        tag="repaired_v1",
        note="clean L0, reset lm_head, boost norm",
    )
    assert "repaired_v1" in rec_mix.tags
    assert "lm_head.weight" not in rec_mix.touched_tensors
    assert torch.equal(sdk.weight("lm_head.weight"), base["lm_head.weight"])
    rep_lr = sdk.patch("model.layers.0.mlp.down_proj.weight", ref="repaired_v1")
    assert isinstance(rep_lr, LowRank) and rep_lr.U.shape == (16, 1)
    assert torch.allclose(rep_lr.U, u_clean)
    # Subsequent additive edit on top of replaced layer still works cleanly!
    rec_followup = sdk_edit(sdk,
        {"model.layers.0.mlp.down_proj.weight": low_rank(u_clean, v_clean)},
        from_ref="repaired_v1",
    )
    assert isinstance(sdk.patch("model.layers.0.mlp.down_proj.weight", ref=rec_followup.ref), LowRank)
    assert sdk.patch("model.layers.0.mlp.down_proj.weight", ref=rec_followup.ref).U.shape == (16, 2)

    # 6. Resetting ALL modified tensors yields an empty checkpoint (file=None, identical to base)
    rec_empty = sdk_edit(sdk, reset=["model.norm.weight", "model.layers.0.mlp.down_proj.weight"], from_ref="repaired_v1")
    assert rec_empty.file is None
    assert rec_empty.touched_tensors == {}
    assert torch.equal(sdk.weight("model.norm.weight"), base["model.norm.weight"])

    # 7. Validation: empty edit & overlapping tensors raise InvalidEditError
    with pytest.raises(lwsp.InvalidEditError):
        sdk_edit(sdk)
    with pytest.raises(lwsp.InvalidEditError, match="both add and replace"):
        sdk_edit(sdk, {"model.norm.weight": torch.ones(16)}, replace={"model.norm.weight": torch.ones(16)})
    with pytest.raises(lwsp.InvalidEditError, match="edit and reset"):
        sdk_edit(sdk, {"model.norm.weight": torch.ones(16)}, reset=["model.norm.weight"])


def test_import_full_hf_model_exact_atol_and_svd_rank(tmp_path: Path) -> None:
    state, base = make_state(tmp_path)
    tc = TestClient(create_app(state))
    sdk = Client(base_url="http://testserver", http_client=tc)

    # Build a modified HF model copy on disk (simulating an SFT/RL checkpoint)
    rl_dir = tmp_path / "rl_model"
    rl_dir.mkdir()
    torch.manual_seed(7)
    u_true = torch.randn(16, 2) * 2.0
    v_true = torch.randn(32, 2) * 2.0
    mlp_new = (base["model.layers.0.mlp.down_proj.weight"].float() + u_true @ v_true.T).to(torch.bfloat16)
    norm_tiny = (base["model.norm.weight"].float() + 1e-4).to(torch.bfloat16)
    save_file(
        {
            "lm_head.weight": base["lm_head.weight"],
            "model.layers.0.mlp.down_proj.weight": mlp_new,
            "model.layers.1.mlp.down_proj.weight": base["model.layers.1.mlp.down_proj.weight"],
            "model.layers.1.mlp.down_proj.weight_scale_inv": base["model.layers.1.mlp.down_proj.weight_scale_inv"],
            "model.norm.weight": norm_tiny,
        },
        str(rl_dir / "model.safetensors"),
    )
    (rl_dir / "config.json").write_text(
        (Path(state.store.base_index.model_dir) / "config.json").read_text()
    )

    # 1. Exact dense import with atol filters out untouched + sub-atol tensors, and leaves #0 live
    rec_exact = sdk.import_checkpoint(rl_dir, tag="rl_exact", atol=0.05)
    assert rec_exact.id == 1
    assert "rl_exact" in rec_exact.tags
    assert set(rec_exact.touched_tensors.keys()) == {"model.layers.0.mlp.down_proj.weight"}
    assert sdk.status().active_ckpt_id == 0
    assert torch.equal(sdk.weight("model.layers.0.mlp.down_proj.weight", ref="rl_exact"), mlp_new)

    # 2. Truncated SVD rank=2 import stores LowRank(U, V) and reconstructs rank-2 diff accurately (within BF16 ULP)
    rec_svd = sdk.import_checkpoint(rl_dir, tag="rl_r2", rank=2, atol=0.05)
    assert rec_svd.id == 2
    sdk.serve("rl_r2")
    assert sdk.status().active_ckpt_id == 2
    entry = sdk.patch("model.layers.0.mlp.down_proj.weight", ref="rl_r2")
    assert isinstance(entry, LowRank) and entry.U.shape == (16, 2) and entry.V.shape == (32, 2)
    assert torch.allclose(
        sdk.weight("model.layers.0.mlp.down_proj.weight").float(), mlp_new.float(), rtol=0.02, atol=0.15
    )


def test_import_checkpoint_remote_upload_fallback_and_standalone_delta(tmp_path: Path) -> None:
    state, base = make_state(tmp_path)
    tc = TestClient(create_app(state))

    # Simulate remote client (base_url not loopback) importing local LoRA and local standalone delta
    sdk = Client(base_url="https://remote.example", http_client=tc)
    lora_dir, _ = _make_peft_lora(tmp_path / "remote_lora")
    rec_lora = sdk.import_checkpoint(lora_dir, tag="remote_trained", scale=0.5)
    assert rec_lora.id == 1 and "remote_trained" in rec_lora.tags
    assert isinstance(sdk.patch("lm_head.weight", ref="remote_trained"), LowRank)

    # Standalone delta .safetensors with scale=2.0
    delta_file = encode_patch_to_file(
        {"lm_head.weight": rows([5], torch.ones((1, 16)) * 2.0)}, tmp_path / "d.safetensors"
    )
    rec_delta = sdk.import_checkpoint(delta_file, tag="scaled_delta", scale=2.0)
    assert rec_delta.id == 2
    p = sdk.patch("lm_head.weight", ref="scaled_delta")
    assert isinstance(p, RowSparse)
    assert torch.allclose(p.delta, torch.ones((1, 16)) * 4.0)
    assert torch.allclose(
        sdk.weight("lm_head.weight", ref="scaled_delta")[5].float(),
        base["lm_head.weight"][5].float() + 4.0,
        atol=0.05,
    )


def test_cli_with_specs_bootstrap_and_from_separation(tmp_path: Path, monkeypatch) -> None:
    assert parse_with_spec("trained=./my-lora") == ("trained", "./my-lora")
    assert parse_with_spec("./my-lora") == ("trained", "./my-lora")
    with pytest.raises(ValueError, match="Invalid tag"):
        parse_with_spec("base=./my-lora")
    with pytest.raises(ValueError, match="Invalid tag"):
        parse_with_spec("#1=./my-lora")

    lora_dir, _ = _make_peft_lora(tmp_path / "lora_a")
    assert classify_checkpoint_source(lora_dir) == "lora"
    assert classify_checkpoint_source("org/some-lora") == "hf_hub"

    model_dir = tmp_path / "hf_m"
    make_model(model_dir)
    assert classify_checkpoint_source(model_dir) == "hf_model"

    delta_file = encode_patch_to_file({"lm_head.weight": rows([0], torch.ones((1, 16)))}, tmp_path / "d.safetensors")
    assert classify_checkpoint_source(delta_file) == "delta"

    # --from now rejects single delta files with a clear pointer to --with
    with pytest.raises(ValueError, match="Use --with"):
        pack_saved_session(launch_config(resume_from=delta_file))

    # Bootstrap script forwards server-side --with / --with-rank / --with-atol
    checkpoints = [("sft", "org/sft-lora"), ("rl", "org/rl-model")]
    imports = Imports(checkpoints=checkpoints, rank=16, atol=1e-4)
    script = build_bootstrap_script(launch_config("Qwen/Fake-8B", imports=imports))
    assert '"checkpoints":[["sft","org/sft-lora"],["rl","org/rl-model"]],"rank":16,"atol":0.0001' in script

    # Remote provider rejects local full HF model dir up front (before calling provider.up)
    fake_prov = Mock()
    monkeypatch.setattr("lwsp.compute.get_provider", lambda _: fake_prov)
    res_bad = CliRunner().invoke(
        cli_app,
        ["up", "Qwen/Fake-8B", "--provider", "modal", "--with", f"rl={model_dir}", "--no-attach", "--no-browser"],
    )
    assert res_bad.exit_code != 0
    assert "is a full model, which is too big to upload" in plain(res_bad.output)
    fake_prov.up.assert_not_called()

    # Duplicate --with tags are rejected up front
    res_dup = CliRunner().invoke(
        cli_app,
        [
            "up",
            "Qwen/Fake-8B",
            "--provider",
            "modal",
            "--with",
            f"trained={lora_dir}",
            "--with",
            f"trained={delta_file}",
            "--no-attach",
            "--no-browser",
        ],
    )
    assert res_dup.exit_code != 0
    assert "Duplicate --with tag" in plain(res_dup.output)
    fake_prov.up.assert_not_called()

    # Remote provider: when the remote HF item is last, the server already serves it, so the CLI must not switch
    fake_prov.up.return_value = Session(
        name="lora-sess",
        provider="modal",
        machine_id="sb-lora",
        model="Qwen/Fake-8B",
        engine="vllm",
        url="https://lora.modal.host",
    )
    import_spy = Mock(return_value=lwsp.types.CheckpointRecord(id=1, ref="#1", timestamp=0.0, tags=["trained"]))
    serve_spy = Mock()
    monkeypatch.setattr("lwsp.client.Client.import_checkpoint", import_spy)
    monkeypatch.setattr("lwsp.client.Client.serve", serve_spy)
    res_ok = CliRunner().invoke(
        cli_app,
        [
            "up",
            "Qwen/Fake-8B",
            "--provider",
            "modal",
            "--with",
            f"sft={lora_dir}",
            "--with",
            "rl=org/rl-model",
            "--no-attach",
            "--no-browser",
            "--session",
            "lora-sess",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    passed_cfg = fake_prov.up.call_args.args[0]
    assert passed_cfg.imports.checkpoints == [("rl", "org/rl-model")]
    import_spy.assert_called_once_with(str(lora_dir.resolve()), tag="sft", max_loss=1.0)
    serve_spy.assert_not_called()

    # Reverse order: when the local item is last, the CLI serves it
    import_spy.reset_mock()
    res_rev = CliRunner().invoke(
        cli_app,
        [
            "up",
            "Qwen/Fake-8B",
            "--provider",
            "modal",
            "--with",
            "rl=org/rl-model",
            "--with",
            f"sft={lora_dir}",
            "--no-attach",
            "--no-browser",
            "--session",
            "lora-sess",
        ],
    )
    assert res_rev.exit_code == 0, res_rev.output
    import_spy.assert_called_once_with(str(lora_dir.resolve()), tag="sft", max_loss=1.0)
    serve_spy.assert_called_once_with("sft")


def test_rank_truncation_reports_true_loss_and_warns(tmp_path: Path, capsys) -> None:
    """Fix 1: --with-rank / rank SVD truncation measures loss against the full un-truncated diff and warns."""
    state, base = make_state(tmp_path)
    tc = TestClient(create_app(state))
    sdk = Client(base_url="http://testserver", http_client=tc)

    rl_dir = tmp_path / "full_rank_rl"
    rl_dir.mkdir()
    torch.manual_seed(123)
    # Full-rank random delta on [64, 16] -> rank-1 SVD keeps only ~15% and drops ~85%
    full_noise = torch.randn(64, 16) * 5.0
    lm_new = (base["lm_head.weight"].float() + full_noise).to(torch.bfloat16)
    save_file(
        {
            "lm_head.weight": lm_new,
            "model.layers.0.mlp.down_proj.weight": base["model.layers.0.mlp.down_proj.weight"],
            "model.layers.1.mlp.down_proj.weight": base["model.layers.1.mlp.down_proj.weight"],
            "model.layers.1.mlp.down_proj.weight_scale_inv": base["model.layers.1.mlp.down_proj.weight_scale_inv"],
            "model.norm.weight": base["model.norm.weight"],
        },
        str(rl_dir / "model.safetensors"),
    )
    (rl_dir / "config.json").write_text((Path(state.store.base_index.model_dir) / "config.json").read_text())

    with pytest.warns(UserWarning, match="Rank-1 SVD truncation dropped"):
        rec = sdk.import_checkpoint(rl_dir, tag="rl_r1", rank=1)

    surv = rec.survival["lm_head.weight"]
    assert surv.kept < 0.35
    assert surv.lost > 0.65
    assert "lm_head.weight" in rec.mostly_lost
    assert any("Rank-1 SVD truncation dropped" in w for w in rec.warnings)
    err = capsys.readouterr().err
    assert "Rank-1 SVD truncation dropped" in err
    assert any(ev["kind"] == "warning" and "Rank-1 SVD truncation" in ev["message"] for ev in state.events.recent())


def test_import_full_model_rejects_extra_parameters(tmp_path: Path) -> None:
    """Fix 4: Extra layers/parameters in an imported full HF model are rejected instead of silently ignored."""
    state, base = make_state(tmp_path)
    tc = TestClient(create_app(state))
    sdk = Client(base_url="http://testserver", http_client=tc)

    extra_dir = tmp_path / "extra_layer_model"
    extra_dir.mkdir()
    save_file(
        {
            "lm_head.weight": (base["lm_head.weight"].float() + 1.0).to(torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": base["model.layers.0.mlp.down_proj.weight"],
            "model.layers.1.mlp.down_proj.weight": base["model.layers.1.mlp.down_proj.weight"],
            "model.layers.1.mlp.down_proj.weight_scale_inv": base["model.layers.1.mlp.down_proj.weight_scale_inv"],
            "model.norm.weight": base["model.norm.weight"],
            "model.layers.99.mlp.down_proj.weight": torch.ones((16, 32), dtype=torch.bfloat16),
        },
        str(extra_dir / "model.safetensors"),
    )
    (extra_dir / "config.json").write_text((Path(state.store.base_index.model_dir) / "config.json").read_text())

    with pytest.raises(lwsp.InvalidEditError, match="extra parameter.*model.layers.99.mlp.down_proj.weight"):
        sdk.import_checkpoint(extra_dir, tag="extra")
    assert sdk.status().active_ckpt_id == 0


def test_lora_different_base_model_emits_warning_local_and_remote(tmp_path: Path, capsys) -> None:
    """Fix 5: LoRA declaring a different base_model_name_or_path emits a clear warning (both server-side and remote upload)."""
    state, _ = make_state(tmp_path)  # model_id = "Qwen/Fake-8B"
    tc = TestClient(create_app(state))

    mismatch_lora, _ = _make_peft_lora(tmp_path / "wrong_base_lora", base_model_name_or_path="Qwen/Other-8B-Instruct")
    matching_lora, _ = _make_peft_lora(tmp_path / "right_base_lora", base_model_name_or_path="Qwen/Fake-8B")

    # 1. Server-side import warns on mismatch and stays quiet on match
    sdk_local = Client(base_url="http://testserver", http_client=tc)
    with pytest.warns(UserWarning, match="Qwen/Other-8B-Instruct"):
        rec_bad = sdk_local.import_checkpoint(mismatch_lora, tag="bad_local")
    assert any("Qwen/Other-8B-Instruct" in w and "Qwen/Fake-8B" in w for w in rec_bad.warnings)
    assert "Qwen/Other-8B-Instruct" in capsys.readouterr().err

    rec_good = sdk_local.import_checkpoint(matching_lora, tag="good_local")
    assert rec_good.warnings == []
    assert "Warning" not in capsys.readouterr().err

    # 2. Remote upload path also warns on mismatch
    sdk_remote = Client(base_url="https://remote.example", http_client=tc)
    rec_rem = sdk_remote.import_checkpoint(mismatch_lora, tag="bad_remote")
    assert any("Qwen/Other-8B-Instruct" in w for w in rec_rem.warnings)
    assert "Qwen/Other-8B-Instruct" in capsys.readouterr().err


def test_failed_post_boot_upload_stops_gpu_and_preflight_blocks_bad_lora(tmp_path: Path, monkeypatch) -> None:
    """Fix 3: Bad local LoRAs fail before renting a GPU, and post-boot upload failures stop the sandbox cleanly."""
    # 1. Malformed local LoRA (DoRA) fails BEFORE calling provider.up
    dora_dir, _ = _make_peft_lora(tmp_path / "bad_dora", use_dora=True)
    fake_prov = Mock()
    monkeypatch.setattr("lwsp.compute.get_provider", lambda _: fake_prov)
    res_pre = CliRunner().invoke(
        cli_app,
        ["up", "Qwen/Fake-8B", "--provider", "modal", "--with", f"trained={dora_dir}", "--no-attach", "--no-browser"],
    )
    assert res_pre.exit_code != 0
    assert "DoRA" in res_pre.output
    fake_prov.up.assert_not_called()

    # 2. Valid local LoRA whose remote upload fails after boot -> prov.stop(handle) IS called so GPU doesn't keep billing
    ok_lora, _ = _make_peft_lora(tmp_path / "ok_lora")
    handle = Session(
        name="fail-upload",
        provider="modal",
        machine_id="sb-leak",
        model="Qwen/Fake-8B",
        engine="vllm",
        url="https://leak.modal.host",
    )
    fake_prov.up.return_value = handle
    monkeypatch.setattr(
        "lwsp.client.Client.import_checkpoint",
        Mock(side_effect=lwsp.InvalidEditError("Shape mismatch on remote model")),
    )
    res_fail = CliRunner().invoke(
        cli_app,
        [
            "up",
            "Qwen/Fake-8B",
            "--provider",
            "modal",
            "--with",
            f"trained={ok_lora}",
            "--no-attach",
            "--no-browser",
            "--session",
            "fail-upload",
        ],
    )
    assert res_fail.exit_code == 1
    assert "Shape mismatch" in res_fail.output
    assert "Stopped modal session 'fail-upload'" in res_fail.output
    fake_prov.stop.assert_called_once_with(handle)

    # 3. Even if prov.stop itself fails, user gets an explicit `lwsp stop <session>` instruction
    fake_prov.stop.reset_mock()
    fake_prov.stop.side_effect = RuntimeError("modal api down")
    res_stop_fail = CliRunner().invoke(
        cli_app,
        [
            "up",
            "Qwen/Fake-8B",
            "--provider",
            "modal",
            "--with",
            f"trained={ok_lora}",
            "--no-attach",
            "--no-browser",
            "--session",
            "fail-upload",
        ],
    )
    assert res_stop_fail.exit_code == 1
    assert "lwsp stop fail-upload" in res_stop_fail.output


def test_agents_md_documents_mounted_baselines(tmp_path: Path) -> None:
    from lwsp.agents_md import write_agents_md

    p = write_agents_md(work_dir=tmp_path, model_id="Qwen/Demo", mounted_tags=["sft", "rl"])
    text = p.read_text(encoding="utf-8")
    assert "Mounted Baselines" in text
    assert 'lwsp.diff("rl", "base")' in text
    assert "lwsp.check(" not in text
    assert "apply_delta" not in text
    assert "read_tensor" not in text
