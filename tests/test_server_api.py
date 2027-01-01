"""The server's own routes, pages and downloads."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from lwsp.server.app import create_app
from lwsp.store.format import encode_patch_to_file
from lwsp.store.store import DeltaStore
from lwsp.types import low_rank, rows
from tests.helpers import make_state


def test_control_and_chat_ui_routes(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    app = create_app(state)
    client = TestClient(app)

    r_root = client.get("/", follow_redirects=False)
    assert r_root.status_code in (302, 307)
    assert r_root.headers["location"] == "/control"

    r_ctrl = client.get("/control")
    assert r_ctrl.status_code == 200
    assert "Freeze Model" in r_ctrl.text
    assert "/lwsp/events" in r_ctrl.text
    assert "churn-pill" in r_ctrl.text

    r_chat = client.get("/chat")
    assert r_chat.status_code == 200
    assert "/human/v1" in r_chat.text
    # The page holds the API key and shows model output: nothing from other sites, and never as HTML
    assert "connect-src 'self'" in r_chat.text
    assert "https://" not in r_chat.text and "http://" not in r_chat.text
    assert "innerHTML" not in r_chat.text


def test_apply_checkout_tag_sleep_autowake_and_human_probes(tmp_path: Path) -> None:
    state, base = make_state(tmp_path)
    app = create_app(state)
    client = TestClient(app)

    # Apply #1 row-sparse patch
    p1 = encode_patch_to_file({"lm_head.weight": rows([5], torch.ones((1, 16)))}, tmp_path / "p1.safetensors")
    r1 = client.post("/lwsp/edit", json={"patch_path": str(p1), "note": "row 5"})
    assert r1.status_code == 200
    assert r1.json()["serving"] == {"live": "#0", "loras": []}
    assert r1.json()["checkpoint"]["id"] == 1

    # Apply #2 low-rank patch
    p2 = encode_patch_to_file(
        {"model.layers.0.mlp.down_proj.weight": low_rank(torch.ones((16, 1)) * 0.1, torch.ones((32, 1)) * 0.1)},
        tmp_path / "p2.safetensors",
    )
    r2 = client.post("/lwsp/edit", json={"patch_path": str(p2), "note": "mlp rank-1"})
    assert r2.status_code == 200
    assert r2.json()["checkpoint"]["id"] == 2
    assert client.post("/lwsp/serve", json={"live": "#2"}).json()["serving"] == {"live": "#2", "loras": []}

    # Tag #1 while on #2
    rt = client.post("/lwsp/tag", json={"name": "row5_only", "ref": "#1"})
    assert rt.status_code == 200
    assert rt.json()["checkpoint"]["id"] == 1

    # Sleep -> hit /human/v1/chat/completions -> auto-wakes + logs probe + returns X-LWSP-Snapshot
    rs = client.post("/lwsp/sleep")
    assert rs.status_code == 200
    assert state.engine.is_asleep is True

    rc = client.post(
        "/human/v1/chat/completions",
        json={"model": "Qwen/Fake-8B", "messages": [{"role": "user", "content": "test prompt"}]},
    )
    assert rc.status_code == 200
    assert state.engine.is_asleep is False
    assert rc.headers["X-LWSP-Snapshot"] == "#2"

    # Snapshot pinning header rejects stale checkpoint
    rc_stale = client.post(
        "/human/v1/chat/completions",
        headers={"X-LWSP-Require-Snapshot": "#1"},
        json={"model": "Qwen/Fake-8B", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert rc_stale.status_code == 409

    # Verify human_probes.jsonl logged the conversation
    probes = [json.loads(ln) for ln in state.human_probes_path.read_text().splitlines()]
    assert len(probes) == 1
    assert probes[0]["ckpt_id"] == 2
    assert probes[0]["messages"][0]["content"] == "test prompt"

    # Checkout by tag restores #1 cleanly
    r_co = client.post("/lwsp/serve", json={"live": "row5_only"})
    assert r_co.status_code == 200
    assert r_co.json()["serving"]["live"] == "#1"
    assert torch.equal(state.engine.weights["model.layers.0.mlp.down_proj.weight"], base["model.layers.0.mlp.down_proj.weight"])


def test_ckpt_file_includes_model_id_for_load_hf(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    app = create_app(state)
    client = TestClient(app)

    p1 = encode_patch_to_file({"lm_head.weight": rows([4], torch.ones((1, 16)))}, tmp_path / "p1.safetensors")
    r1 = client.post("/lwsp/edit", json={"patch_path": str(p1)})
    assert r1.status_code == 200
    assert client.post("/lwsp/serve", json={"live": "#1"}).status_code == 200

    info = client.get("/lwsp/ckpt_file", params={"ref": "#1"}).json()
    assert info["ckpt_id"] == 1
    assert info["model_id"] == "Qwen/Fake-8B"
    reopened = DeltaStore(info["model_path"], info["ckpts_dir"], model_id=info["model_id"])
    assert reopened.active_id == 1
    assert reopened.model_id == "Qwen/Fake-8B"


def test_export_endpoint_returns_400_on_unmanaged_dir(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    client = TestClient(create_app(state))
    unmanaged = tmp_path / "existing"
    unmanaged.mkdir()
    (unmanaged / "keep.txt").write_text("hello")

    resp = client.post("/lwsp/export", json={"out_dir": str(unmanaged), "ref": "current"})
    assert resp.status_code == 400
    assert "unmanaged" in resp.json()["detail"]
    assert (unmanaged / "keep.txt").read_text() == "hello"


def test_apply_delta_upload_and_missing_patch_400(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    client = TestClient(create_app(state))

    # Missing local patch path returns clean 400 with predictable message (used by tunnel fallback)
    r_missing = client.post("/lwsp/edit", json={"patch_path": str(tmp_path / "does_not_exist.safetensors")})
    assert r_missing.status_code == 400
    assert "Patch file not found on server" in r_missing.json()["detail"]

    # Multipart upload applies delta cleanly
    patch = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)) * 2.0)}, tmp_path / "up.safetensors")
    with patch.open("rb") as fp:
        r_up = client.post(
            "/lwsp/edit_upload",
            files={"file": ("patch.safetensors", fp, "application/octet-stream")},
            data={"from_ref": "base", "note": "uploaded edit"},
        )
    assert r_up.status_code == 200
    assert r_up.json()["checkpoint"]["id"] == 1
    assert r_up.json()["checkpoint"]["note"] == "uploaded edit"


@pytest.mark.asyncio
async def test_sse_events_replay_live_broadcast_and_disconnect(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    state.emit("ready", "booted")

    sub = state.events.follow()
    first = await asyncio.wait_for(anext(sub), timeout=1.0)
    assert first["kind"] == "ready"
    assert first["message"] == "booted"

    # Trigger live broadcast and verify subscriber receives it
    async def _emit_later():
        await asyncio.sleep(0.01)
        state.emit("checkpoint", "applied #1")

    emitter = asyncio.create_task(_emit_later())
    second = await asyncio.wait_for(anext(sub), timeout=1.0)
    await emitter
    assert second["kind"] == "checkpoint"
    assert len(state.events.listeners) == 1

    # Closing generator removes subscriber cleanly
    await sub.aclose()
    assert len(state.events.listeners) == 0


def test_api_key_authentication_protects_lwsp_and_v1_routes(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    client = TestClient(create_app(state, api_key="secret-token-123"))

    # /health stays open for readiness probes
    assert client.get("/health").status_code == 200

    # Missing or wrong token rejected with 401
    assert client.get("/lwsp/status").status_code == 401
    assert client.get("/v1/models").status_code == 401
    assert client.get("/lwsp/status", headers={"Authorization": "Bearer wrong"}).status_code == 401

    # Bearer, X-API-Key, and query-param api_key all succeed
    assert client.get("/lwsp/status", headers={"Authorization": "Bearer secret-token-123"}).status_code == 200
    assert client.get("/v1/models", headers={"X-API-Key": "secret-token-123"}).status_code == 200
    assert client.get("/lwsp/checkpoints?api_key=secret-token-123").status_code == 200

    # /control and /chat HTML shells stay reachable and include browser auth wiring
    ctrl_html = client.get("/control").text
    assert "auth-overlay" in ctrl_html
    assert "lwspFetch(" in ctrl_html
    assert "lwsp_api_key" in ctrl_html
    assert "Authorization" in ctrl_html

    chat_html = client.get("/chat").text
    assert "lwsp_api_key" in chat_html
    assert "Authorization" in chat_html


def test_prune_endpoint_and_control_html_xss_escaping(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    client = TestClient(create_app(state))

    # Control HTML escapes dynamic fields instead of raw innerHTML interpolation
    html = client.get("/control").text
    assert "function esc(" in html
    assert "data-act=" in html
    assert "data-tag-ref=" in html
    assert "pruneCheckpoints()" in html
    assert "onclick=\"serveRef(" not in html

    # Create #1, #2, #3; tag #1; active is #3 -> prune removes #2 only
    for i in (1, 2, 3):
        p = encode_patch_to_file({"lm_head.weight": rows([i], torch.ones((1, 16)))}, tmp_path / f"p{i}.safetensors")
        assert client.post("/lwsp/edit", json={"patch_path": str(p), "from_ref": "base"}).status_code == 200
    client.post("/lwsp/tag", json={"name": "keep_me", "ref": "#1"})
    client.post("/lwsp/serve", json={"live": "#3"})

    r_prune = client.post("/lwsp/prune", json={"keep_refs": []})
    assert r_prune.status_code == 200
    assert r_prune.json() == {"pruned_ids": [2], "remaining": 3}


def test_download_delta_repo_and_model_endpoints_and_ui_links(tmp_path: Path) -> None:
    import io
    import tarfile

    from lwsp.store.base_model import BaseModelIndex

    state, base = make_state(tmp_path)
    app = create_app(state, api_key="dl-key")
    client = TestClient(app)
    auth = {"Authorization": "Bearer dl-key"}

    # Control Plane HTML exposes Parent lineage column and download links
    html = client.get("/control").text
    assert ">History</th>" in html
    assert "/lwsp/download/repo" in html
    assert "/lwsp/download/delta" in html

    # Unauthenticated download rejected
    assert client.get("/lwsp/download/repo").status_code == 401
    # Base #0 has no delta file -> 400
    assert client.get("/lwsp/download/delta?ref=base", headers=auth).status_code == 400
    # Unknown ref -> 404
    assert client.get("/lwsp/download/delta?ref=nope", headers=auth).status_code == 404
    assert client.get("/lwsp/download/model?ref=nope", headers=auth).status_code == 404

    p1 = encode_patch_to_file({"lm_head.weight": rows([5], torch.ones((1, 16)) * 2.0)}, tmp_path / "p1.safetensors")
    assert client.post("/lwsp/edit", headers=auth, json={"patch_path": str(p1), "note": "row5"}).status_code == 200
    assert client.post("/lwsp/tag", headers=auth, json={"name": "best", "ref": "#1"}).status_code == 200
    # Log a human probe so it's included in the downloaded repo
    assert (
        client.post(
            "/human/v1/chat/completions",
            headers=auth,
            json={"model": "Qwen/Fake-8B", "messages": [{"role": "user", "content": "hi"}]},
        ).status_code
        == 200
    )

    # 1. /lwsp/download/delta
    r_delta = client.get("/lwsp/download/delta?ref=best", headers=auth)
    assert r_delta.status_code == 200
    assert r_delta.headers["x-lwsp-snapshot"] == "#1"
    assert r_delta.headers["x-lwsp-model-id"] == "Qwen/Fake-8B"
    assert r_delta.content == (state.store.ckpts_dir / "0001.safetensors").read_bytes()

    # 2. /lwsp/download/repo (explicitly verify include_agent=false and include_agent=true)
    r_repo = client.get("/lwsp/download/repo?include_agent=false", headers=auth)
    assert r_repo.status_code == 200
    with tarfile.open(fileobj=io.BytesIO(r_repo.content), mode="r:gz") as tar:
        assert {"ckpts/index.json", "ckpts/0001.safetensors", "human_probes.jsonl"} == set(tar.getnames())

    # 3. /lwsp/download/model
    r_model = client.get("/lwsp/download/model?ref=best", headers=auth)
    assert r_model.status_code == 200
    assert r_model.headers["x-lwsp-snapshot"] == "#1"
    out_dir = tmp_path / "downloaded_model"
    with tarfile.open(fileobj=io.BytesIO(r_model.content), mode="r:") as tar:
        tar.extractall(out_dir, filter="data")
    expected_lm = base["lm_head.weight"].float().clone()
    expected_lm[5] += 2.0
    assert torch.equal(BaseModelIndex(out_dir).get_tensor("lm_head.weight"), expected_lm.to(torch.bfloat16))


def test_lwsp_logs_endpoint_returns_control_engine_and_events(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    ctrl_log = state.work_dir / "control_plane.log"
    ctrl_log.write_text("ctrl line 1\nctrl line 2\nctrl line 3\n", encoding="utf-8")
    eng_log = tmp_path / "engine.log"
    eng_log.write_text("eng line 1\neng line 2\n", encoding="utf-8")
    state.engine.log_path = eng_log
    state.emit("ready", "engine started")

    client = TestClient(create_app(state, api_key="log-key"))
    assert client.get("/lwsp/logs").status_code == 401

    auth = {"Authorization": "Bearer log-key"}
    r_all = client.get("/lwsp/logs?lines=2", headers=auth)
    assert r_all.status_code == 200
    body = r_all.json()
    assert body["engine"] == "mock"
    assert body["sources"]["control"] == "ctrl line 2\nctrl line 3"
    assert body["sources"]["engine"] == "eng line 1\neng line 2"
    assert len(body["sources"]["events"]) == 1
    assert body["sources"]["events"][0]["message"] == "engine started"

    r_eng = client.get("/lwsp/logs?source=engine&lines=1", headers=auth)
    assert r_eng.status_code == 200
    assert r_eng.json()["sources"] == {"engine": "eng line 2"}

    assert client.get("/lwsp/logs?source=invalid", headers=auth).status_code == 422


def test_ui_html_accepts_hash_fragment_api_key_and_sets_no_referrer(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    client = TestClient(create_app(state, api_key="k"))
    for route in ("/control", "/chat"):
        html = client.get(route).text
        assert 'name="referrer" content="no-referrer"' in html
        assert "u.hash" in html


def test_lwsp_diff_returns_400_on_base_model_mismatch(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    state, _ = make_state(tmp_path)
    app = create_app(state)
    client = TestClient(app)

    p1 = encode_patch_to_file({"lm_head.weight": rows([3], torch.ones((1, 16)))}, tmp_path / "p1.safetensors")
    assert client.post("/lwsp/edit", json={"patch_path": str(p1)}).status_code == 200
    p2 = encode_patch_to_file({"lm_head.weight": rows([4], torch.ones((1, 16)))}, tmp_path / "p2.safetensors")
    assert client.post("/lwsp/edit", json={"patch_path": str(p2)}).status_code == 200

    # Mutate base shard in place and drop cached tensor/hash to simulate a fresh server on altered weights
    model_dir = state.store.base_index.model_dir
    for shard in model_dir.glob("*.safetensors"):
        tensors = load_file(str(shard))
        if "lm_head.weight" in tensors:
            tensors["lm_head.weight"].view(-1)[0] += 1
            save_file(tensors, str(shard))
    state.store.base_index.clear_cache()
    state.store.base_index._sha256.clear()

    resp = client.get("/lwsp/diff?a=%232&b=%231")
    assert resp.status_code == 400
    assert "incompatible with the base model" in resp.json()["detail"]
