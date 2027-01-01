"""OpenAI requests on their way to the engine."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from lwsp.server.app import create_app
from lwsp.store.format import encode_patch_to_file
from lwsp.types import rows
from tests.helpers import make_state


@pytest.mark.parametrize("stream", [False, True])
async def test_engine_request_stops_when_the_client_gives_up(tmp_path: Path, monkeypatch, stream: bool) -> None:
    """Over real sockets, since that is where a disconnect shows up."""
    import uvicorn

    generating, stopped = asyncio.Event(), asyncio.Event()
    connections: list[asyncio.StreamWriter] = []

    async def engine(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connections.append(writer)
        await reader.readuntil(b"\r\n\r\n")
        generating.set()
        while await reader.read(1024):  # never answers; returns empty once the proxy hangs up
            pass
        stopped.set()
        writer.close()

    state, _ = make_state(tmp_path)
    state.engine.name = "test-upstream"
    fake_engine = await asyncio.start_server(engine, "127.0.0.1", 0)
    engine_url = f"http://127.0.0.1:{fake_engine.sockets[0].getsockname()[1]}"
    monkeypatch.setattr(type(state.engine), "base_url", engine_url, raising=False)
    server = uvicorn.Server(uvicorn.Config(create_app(state), host="127.0.0.1", port=0, log_level="warning"))
    serving = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/v1/chat/completions"
        async with httpx.AsyncClient(timeout=0.5) as client:
            with pytest.raises(httpx.ReadTimeout):
                await client.post(url, json={"messages": [], "stream": stream})
        assert generating.is_set()
        await asyncio.wait_for(stopped.wait(), 2)
        await asyncio.wait_for(state.serve(live="base"), 2)  # and edits are no longer held up
    finally:
        server.should_exit = server.force_exit = True
        fake_engine.close()
        for connection in connections:
            connection.close()  # so a stuck request fails the test instead of hanging it
        await asyncio.wait_for(serving, 5)


async def test_openai_proxy_pools_client_preserves_query_handles_errors_and_tags(tmp_path: Path, monkeypatch) -> None:
    state, _ = make_state(tmp_path)
    state.engine.name = "vllm"  # exercise real upstream proxy path
    state.tag("baseline", "base")

    seen_urls: list[str] = []
    created_clients: list[httpx.AsyncClient] = []

    def _upstream_handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        if req.url.path.endswith("/fail-connect"):
            raise httpx.ConnectError("engine down", request=req)
        if req.url.path.endswith("/fail-timeout"):
            raise httpx.ReadTimeout("slow decode", request=req)
        return httpx.Response(200, json={"ok": True, "query": req.url.query.decode("ascii")})

    real_async_client = httpx.AsyncClient
    upstream = httpx.MockTransport(_upstream_handler)

    def _fake_async_client(**kw):
        c = real_async_client(transport=upstream, **kw)
        created_clients.append(c)
        return c

    app = create_app(state)
    monkeypatch.setattr(httpx, "AsyncClient", _fake_async_client)

    with TestClient(app) as client:
        # Tag-based snapshot pinning succeeds for matching tag and returns 409 on mismatch
        r1 = client.get("/v1/models?foo=bar&n=2", headers={"X-LWSP-Require-Snapshot": "baseline"})
        assert r1.status_code == 200
        assert r1.headers["X-LWSP-Snapshot"] == "#0"
        assert r1.json()["query"] == "foo=bar&n=2"

        r_bad_tag = client.get("/v1/models", headers={"X-LWSP-Require-Snapshot": "nonexistent"})
        assert r_bad_tag.status_code == 409

        # Second request reuses the exact same pooled AsyncClient
        r2 = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r2.status_code == 200
        assert len(created_clients) == 1

        # Clean 502 / 504 on upstream connection/timeout failures (non-streaming and streaming)
        r_502 = client.post("/v1/fail-connect", json={"stream": False})
        assert r_502.status_code == 502
        r_502_stream = client.post("/v1/fail-connect", json={"stream": True})
        assert r_502_stream.status_code == 502
        r_504 = client.post("/v1/fail-timeout", json={"stream": False})
        assert r_504.status_code == 504
        r_504_stream = client.post("/v1/fail-timeout", json={"stream": True})
        assert r_504_stream.status_code == 504
        assert len(created_clients) == 1

    # Lifespan shutdown closes the pooled client cleanly
    assert created_clients[0].is_closed
    assert any(u.endswith("/v1/models?foo=bar&n=2") for u in seen_urls)


@pytest.mark.asyncio
async def test_extract_sse_reply_and_streaming_human_probe_logging(tmp_path: Path, monkeypatch) -> None:
    from lwsp.server.proxy import _extract_sse_reply

    sse_payload = (
        'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    assert _extract_sse_reply(sse_payload) == "think answer"

    state, _ = make_state(tmp_path)
    state.engine.name = "test-upstream"

    class _SSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield sse_payload.encode("utf-8")

    transport = httpx.ASGITransport(app=create_app(state))
    upstream = httpx.MockTransport(lambda req: httpx.Response(200, stream=_SSEStream()))
    client_type = httpx.AsyncClient
    async with client_type(transport=transport, base_url="http://test") as client:
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_type(transport=upstream, **kw))
        resp = await client.post(
            "/human/v1/chat/completions",
            json={"model": "Qwen/Fake-8B", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert b"answer" in resp.content

    probes = [json.loads(ln) for ln in state.human_probes_path.read_text().splitlines()]
    assert len(probes) == 1
    assert probes[0]["reply"] == "think answer"


def test_url_path_snapshot_pinning_enforces_ref_auth_and_forwarding(tmp_path: Path, monkeypatch) -> None:
    state, _ = make_state(tmp_path)
    state.engine.name = "test-upstream"
    seen_urls: list[str] = []

    def _upstream_handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(200, json={"ok": True, "path": req.url.path, "query": req.url.query.decode("ascii")})

    real_async_client = httpx.AsyncClient
    upstream = httpx.MockTransport(_upstream_handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=upstream, **kw))

    app = create_app(state, api_key="pin-secret")
    auth = {"Authorization": "Bearer pin-secret"}

    with TestClient(app) as client:
        # Auth is enforced on /ref/{ref}/v1/*
        assert client.get("/ref/base/v1/models").status_code == 401

        # Matching tag and numeric ID succeed and strip /ref/{ref} before forwarding upstream
        r_base = client.get("/ref/base/v1/models?x=1", headers=auth)
        assert r_base.status_code == 200
        assert r_base.headers["X-LWSP-Snapshot"] == "#0"
        assert r_base.json() == {"ok": True, "path": "/v1/models", "query": "x=1"}

        r_zero = client.post("/ref/0/v1/chat/completions", headers=auth, json={"messages": []})
        assert r_zero.status_code == 200
        assert r_zero.headers["X-LWSP-Snapshot"] == "#0"
        assert r_zero.json()["path"] == "/v1/chat/completions"

        # Pinning to "current" is rejected with 400 (URL or header)
        assert client.get("/ref/current/v1/models", headers=auth).status_code == 400
        assert client.get("/v1/models", headers={**auth, "X-LWSP-Require-Snapshot": "current"}).status_code == 400

        # Create #1 tagged "v1" -> /ref/base and /ref/0 now return 409, while /ref/1, /ref/v1, and /ref/%231 succeed
        p1 = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)))}, tmp_path / "p1.safetensors")
        assert client.post("/lwsp/edit", headers=auth, json={"patch_path": str(p1), "tag": "v1"}).status_code == 200
        assert client.post("/lwsp/serve", headers=auth, json={"live": "v1"}).status_code == 200

        r_stale = client.get("/ref/base/v1/models", headers=auth)
        assert r_stale.status_code == 409
        assert "Serving #1" in r_stale.json()["detail"]

        assert client.get("/ref/0/v1/models", headers=auth).status_code == 409
        assert client.get("/ref/nonexistent/v1/models", headers=auth).status_code == 409
        assert client.get("/ref/1/v1/models", headers=auth).status_code == 200
        assert client.get("/ref/v1/v1/models", headers=auth).status_code == 200
        assert client.get("/ref/%231/v1/models", headers=auth).status_code == 200

        # Conflicting header + URL ref also returns 409
        assert client.get("/ref/1/v1/models", headers={**auth, "X-LWSP-Require-Snapshot": "base"}).status_code == 409

        # Switching back to base flips /ref/v1 to 409 and restores /ref/base to 200
        assert client.post("/lwsp/serve", headers=auth, json={"live": "base"}).status_code == 200
        assert client.get("/ref/v1/v1/models", headers=auth).status_code == 409
        assert client.get("/ref/base/v1/models", headers=auth).status_code == 200

    assert all("/ref/" not in u for u in seen_urls)
