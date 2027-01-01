"""Edits, chats and sleeping at the same time: the freeze lock, and recovery from failed pushes."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
import torch

from lwsp.errors import EngineError
from lwsp.inference.base import WeightsNotSentError
from lwsp.server.app import create_app
from lwsp.server.state import WeightSyncError
from lwsp.store.format import encode_patch_to_file
from lwsp.types import rows
from tests.helpers import make_state, state_edit


@pytest.mark.asyncio
async def test_freeze_blocks_agent_until_unfrozen_while_allowing_human(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    app = create_app(state)
    p1 = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)))}, tmp_path / "p1.safetensors")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        assert (await ac.post("/lwsp/edit", json={"patch_path": str(p1)})).status_code == 200
        # Freeze the model
        rf = await ac.post("/lwsp/freeze", json={"frozen": True, "reason": "human check"})
        assert rf.status_code == 200 and rf.json()["frozen"] is True

        # Non-blocking agent call gets 423 Locked immediately
        r_423 = await ac.post("/lwsp/serve?wait=false", json={"live": "#1"})
        assert r_423.status_code == 423

        # Blocking agent call pauses while frozen
        agent_task = asyncio.create_task(
            ac.post("/lwsp/serve?wait=true", json={"live": "#1"})
        )
        await asyncio.sleep(0.05)
        assert not agent_task.done()

        # Meanwhile, human can still chat while frozen, and saving an edit doesn't wait
        saved = await ac.post("/lwsp/edit", json={"patch_path": str(p1)})
        assert saved.json()["checkpoint"]["id"] == 2 and saved.json()["serving"]["live"] == "#0"
        r_human = await ac.post(
            "/human/v1/chat/completions",
            json={"model": "Qwen/Fake-8B", "messages": [{"role": "user", "content": "still #0"}]},
        )
        assert r_human.status_code == 200
        assert r_human.headers["X-LWSP-Snapshot"] == "#0"
        assert not agent_task.done()

        # Unfreeze -> blocked agent call completes cleanly!
        await ac.post("/lwsp/freeze", json={"frozen": False})
        r_resumed = await asyncio.wait_for(agent_task, timeout=2.0)
        assert r_resumed.status_code == 200
        assert r_resumed.json()["serving"]["live"] == "#1"


@pytest.mark.parametrize("back", [False, True])
async def test_partial_push_rolls_back(tmp_path, monkeypatch, back):
    state, base = make_state(tmp_path)
    name = "lm_head.weight"
    patch = encode_patch_to_file({name: rows([2], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    await state.edit(patch_path=str(patch))
    if back:
        await state.serve(live="#1")
    expected = state.engine.weights.get(name, base[name]).clone()
    before = state.store.manifest_path.read_bytes()
    push = state.engine.push_weights

    def partial(updates):
        push(updates[:1])
        monkeypatch.setattr(state.engine, "push_weights", push)
        raise RuntimeError("partial push")

    monkeypatch.setattr(state.engine, "push_weights", partial)
    with pytest.raises(RuntimeError, match="partial push"):
        await state.serve(live="base" if back else "#1")
    assert torch.equal(state.engine.weights[name], expected)
    assert state.store.active_id == int(back)
    assert state.store.manifest_path.read_bytes() == before


@pytest.mark.parametrize("sent", [False, True])
async def test_only_an_unsent_edit_skips_recovery(tmp_path, monkeypatch, sent):
    state, _ = make_state(tmp_path)
    patch = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    calls = []

    def no_room(updates):
        calls.append(1)
        raise RuntimeError("no room") if sent else WeightsNotSentError("no room")

    monkeypatch.setattr(state.engine, "push_weights", no_room)
    with pytest.raises(EngineError, match="Update error: no room" if sent else "live model is unchanged: no room"):
        await state_edit(state, patch_path=str(patch))
    assert len(calls) == 1 + sent
    assert state._sync_failed is sent
    assert state.store.active_id == 0 and len(state.store.checkpoints) == 2  # the edit itself is kept


async def test_failed_recovery_blocks_inference(tmp_path, monkeypatch):
    state, _ = make_state(tmp_path)

    def fail(updates):
        raise RuntimeError("offline")

    patch = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    monkeypatch.setattr(state.engine, "push_weights", fail)
    with pytest.raises(WeightSyncError, match="recovery failed") as error:
        await state_edit(state, patch_path=str(patch))
    assert str(error.value.__cause__) == "offline"
    assert str(error.value.__cause__.__context__) == "offline"
    with pytest.raises(RuntimeError, match="recovery failed"):
        await state.wake_engine()


@pytest.mark.parametrize("operation", ["serve", "sleep"])
async def test_freeze_while_mutation_queued_allows_human_wake(tmp_path, operation):
    state, _ = make_state(tmp_path)
    async with state._op_lock:
        if operation == "serve":
            task = asyncio.create_task(state.serve(live="base"))
        else:
            task = asyncio.create_task(state.sleep_engine())
        await asyncio.sleep(0)
        state.set_frozen(True)
    try:
        await asyncio.wait_for(state.wake_engine(), timeout=1)
        assert not task.done()
    finally:
        state.set_frozen(False)
        await asyncio.wait_for(task, timeout=2)


async def test_snapshot_checked_after_queued_mutation(tmp_path):
    state, _ = make_state(tmp_path)
    patch = encode_patch_to_file({"lm_head.weight": rows([3], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    transport = httpx.ASGITransport(app=create_app(state))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await state.edit(patch_path=str(patch))
        async with state._op_lock:
            mutation = asyncio.create_task(state.serve(live="#1"))
            request = asyncio.create_task(client.get("/v1/models", headers={"X-LWSP-Require-Snapshot": "#0"}))
            await asyncio.sleep(0)
        await mutation
        assert (await request).status_code == 409
        assert state._idle.is_set()


async def test_stream_holds_snapshot_until_last_chunk(tmp_path, monkeypatch):
    state, _ = make_state(tmp_path)
    state.engine.name = "test-upstream"
    started, finish = asyncio.Event(), asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"first"
            started.set()
            await finish.wait()
            yield b"last"

    transport = httpx.ASGITransport(app=create_app(state))
    upstream = httpx.MockTransport(lambda request: httpx.Response(200, stream=Stream()))
    client_type = httpx.AsyncClient
    async with client_type(transport=transport, base_url="http://test") as client:
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_type(transport=upstream, **kw))
        request = asyncio.create_task(client.post("/human/v1/chat/completions", json={"stream": True}))
        try:
            await asyncio.wait_for(started.wait(), 2)
            async with state.inference_snapshot() as snapshot:
                assert snapshot == 0
            mutation = asyncio.create_task(state.serve(live="base"))
            await asyncio.sleep(0)
            assert state._op_lock.locked() and not state._idle.is_set()
            assert not mutation.done()
        finally:
            finish.set()
            response = await asyncio.wait_for(request, 2)
        assert response.content == b"firstlast"
        assert response.headers["X-LWSP-Snapshot"] == "#0"
        await asyncio.wait_for(mutation, 2)


async def test_failed_recovery_surfaces_error_status_and_503(tmp_path: Path, monkeypatch) -> None:
    state, _ = make_state(tmp_path)
    p1 = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)))}, tmp_path / "p1.safetensors")

    def fail(updates):
        raise RuntimeError("offline")

    monkeypatch.setattr(state.engine, "push_weights", fail)
    transport = httpx.ASGITransport(app=create_app(state))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/lwsp/edit", json={"patch_path": str(p1)})).status_code == 200
        failed = await client.post("/lwsp/serve", json={"live": "#1"})
        assert failed.status_code == 503
        assert "recovery failed" in failed.json()["detail"]
        assert state.store.active_id == 0
        assert not list(state.store.ckpts_dir.glob(".pending-*"))

        st = await client.get("/lwsp/status")
        assert st.status_code == 200
        assert st.json()["engine_state"] == "error"

        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["engine_healthy"] is False

        assert (await client.post("/lwsp/sleep")).status_code == 503
        assert (await client.post("/lwsp/wake")).status_code == 503
        assert (await client.get("/v1/models")).status_code == 503
        assert (await client.post("/lwsp/serve", json={"live": "base"})).status_code == 503
        assert (await client.post("/lwsp/edit", json={"patch_path": str(p1)})).status_code == 200  # still safe to save


async def test_freeze_while_agent_waits_for_stream_yields_op_lock_to_human(tmp_path: Path, monkeypatch) -> None:
    state, _ = make_state(tmp_path)
    state.engine.name = "test-upstream"
    patch = encode_patch_to_file({"lm_head.weight": rows([3], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    started, finish = asyncio.Event(), asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"first"
            started.set()
            await finish.wait()
            yield b"last"

    def _mock_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": []})
        return httpx.Response(200, stream=Stream())

    transport = httpx.ASGITransport(app=create_app(state))
    upstream = httpx.MockTransport(_mock_handler)
    client_type = httpx.AsyncClient
    async with client_type(transport=transport, base_url="http://test") as client:
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_type(transport=upstream, **kw))
        stream_task = asyncio.create_task(client.post("/human/v1/chat/completions", json={"stream": True}))
        agent_task: asyncio.Task | None = None
        try:
            await asyncio.wait_for(started.wait(), 2)
            # Agent mutation acquires _op_lock and blocks waiting for the stream to drain
            agent_task = asyncio.create_task(state_edit(state, patch_path=str(patch)))
            await asyncio.sleep(0.02)
            assert state._op_lock.locked()
            assert not state._idle.is_set()
            assert not agent_task.done()

            # Freezing must wake the waiting agent mutation so it drops _op_lock immediately
            state.set_frozen(True, reason="human chat")
            r_human = await asyncio.wait_for(client.get("/v1/models"), timeout=1.0)
            assert r_human.status_code == 200
            assert r_human.headers["X-LWSP-Snapshot"] == "#0"
            assert not agent_task.done()
        finally:
            finish.set()
            stream_resp = await asyncio.wait_for(stream_task, 2)
            state.set_frozen(False)

        assert stream_resp.content == b"firstlast"
        assert stream_resp.headers["X-LWSP-Snapshot"] == "#0"
        assert agent_task is not None
        rec = await asyncio.wait_for(agent_task, 2)
        assert rec.id == 1


async def test_cancelled_push_marks_sync_failed(tmp_path: Path, monkeypatch) -> None:
    import threading

    state, _ = make_state(tmp_path)
    patch = encode_patch_to_file({"lm_head.weight": rows([1], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    push_entered = threading.Event()
    release_push = threading.Event()

    def slow_push(updates):
        push_entered.set()
        release_push.wait(timeout=5.0)
        return {"total_s": 0.01}

    monkeypatch.setattr(state.engine, "push_weights", slow_push)
    task = asyncio.create_task(state_edit(state, patch_path=str(patch)))
    try:
        while not push_entered.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release_push.set()

    assert state._sync_failed is True
    assert state.status().engine_state == "error"
    assert state.store.active_id == 0


async def test_cancelled_preparation_cannot_overwrite_retry(tmp_path, monkeypatch):
    import threading

    import lwsp.store.store as store_module

    state, _ = make_state(tmp_path)
    name = "lm_head.weight"
    patches = [
        encode_patch_to_file({name: rows([i], torch.ones((1, 16)))}, tmp_path / f"p{i}.safetensors")
        for i in (1, 2)
    ]
    entered, release = threading.Event(), threading.Event()
    write = store_module.write_entries

    def pause_first(entries, path, metadata):
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        write(entries, path, metadata)

    monkeypatch.setattr(store_module, "write_entries", pause_first)
    first = asyncio.create_task(state.edit(patch_path=str(patches[0])))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        first.cancel()
        await asyncio.sleep(0)
        retry = asyncio.create_task(state_edit(state, patch_path=str(patches[1])))
        await asyncio.sleep(0)
        assert not first.done() and not retry.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    rec = await asyncio.wait_for(retry, 3)
    assert rec.file == "0001.safetensors"
    assert {p.name for p in state.store.ckpts_dir.iterdir()} == {"index.json", rec.file}
    assert torch.equal(state.store.active_weights()[0][1], state.engine.weights[name])


async def test_freeze_acknowledges_completed_push(tmp_path, monkeypatch):
    import threading

    state, _ = make_state(tmp_path)
    patch = encode_patch_to_file({"lm_head.weight": rows([1], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    entered, release = threading.Event(), threading.Event()
    push = state.engine.push_weights

    def slow_push(updates):
        entered.set()
        assert release.wait(5)
        return push(updates)

    monkeypatch.setattr(state.engine, "push_weights", slow_push)
    transport = httpx.ASGITransport(app=create_app(state))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        mutation = asyncio.create_task(state_edit(state, patch_path=str(patch)))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            freeze = asyncio.create_task(client.post("/lwsp/freeze", json={"frozen": True, "reason": "human chat"}))
            await asyncio.wait_for(state._frozen_event.wait(), 1)
            assert not freeze.done() and not state.status().frozen
            assert (await client.get("/lwsp/status")).json()["engine_state"] == "updating"
            assert (await client.get("/health")).json()["engine_healthy"] is True
            blocked = await client.post("/lwsp/serve?wait=false", json={"live": "base"})
            assert blocked.status_code == 423
            assert "human chat" in blocked.json()["detail"]
        finally:
            release.set()
        await mutation
        response = await asyncio.wait_for(freeze, 2)
        assert response.json()["active_ref"] == "#1"
        assert state.frozen and state.store.active_id == 1
