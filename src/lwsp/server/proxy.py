"""Passes OpenAI requests on to the engine, and labels each reply with the version that gave it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from typing import Any

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from lwsp.server.state import ControlPlaneState


class OpenAIProxy:
    def __init__(self, state: ControlPlaneState):
        self.state = state
        self._client: httpx.AsyncClient | None = None

    def _connections(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
                timeout=httpx.Timeout(connect=10.0, read=300.0, write=60.0, pool=30.0),
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @staticmethod
    async def _unless_client_leaves(request: Request, call: Coroutine[Any, Any, httpx.Response]) -> httpx.Response:
        """Drop the engine request when the client gives up, so it stops using the GPU and delaying edits."""

        async def client_left() -> None:
            while (await request.receive())["type"] != "http.disconnect":
                pass

        work, left = asyncio.ensure_future(call), asyncio.ensure_future(client_left())
        try:
            await asyncio.wait({work, left}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                raise HTTPException(status_code=499, detail="Client closed the request.")
            return work.result()
        finally:
            # Closing our connection is what tells the engine to stop generating.
            for task in (work, left):
                task.cancel()
            await asyncio.gather(work, left, return_exceptions=True)

    async def forward(self, request: Request, subpath: str, cid: int, *, is_human: bool) -> Any:
        state = self.state
        lora = state.loras.get(cid)
        snap_headers = {"X-LWSP-Snapshot": f"#{cid}"}

        if state.engine.name == "mock":
            return await self._mock_reply(request, subpath, cid, is_human=is_human, headers=snap_headers)

        target_url = f"{state.engine.base_url}/v1/{subpath}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"
        raw_body = await request.body()
        parsed_body: dict[str, Any] = {}
        is_stream = False
        if raw_body:
            try:
                parsed_body = json.loads(raw_body)
                is_stream = bool(parsed_body.get("stream", False))
            except Exception:
                pass
        if is_human and lora is None and isinstance(parsed_body, dict) and str(parsed_body.get("model")).startswith("#"):
            parsed_body["model"] = state.store.model_id  # chosen while it was a LoRA, and is live now
            raw_body = json.dumps(parsed_body).encode()
        if state.loras and request.method == "POST":
            if not isinstance(parsed_body, dict) or not parsed_body:
                raise HTTPException(status_code=400, detail="While LoRAs are served, requests need a JSON body.")
            if lora is not None:
                parsed_body["model"] = state.engine.lora_model(lora)
                parsed_body.pop("lora_path", None)
                raw_body = json.dumps(parsed_body).encode()
            elif parsed_body.get("lora_path") or any(n in str(parsed_body.get("model")) for n in state.loras.values()):
                # Otherwise the reply would come from the LoRA but be labelled as the live version
                raise HTTPException(status_code=400, detail="To use a version served as a LoRA, send the request to /ref/{ref}/v1.")

        fwd_headers = {"Content-Type": request.headers.get("content-type", "application/json")}
        client = self._connections()
        if is_stream:
            upstream_req = client.build_request(
                request.method,
                target_url,
                content=raw_body,
                headers=fwd_headers,
                timeout=httpx.Timeout(connect=10.0, read=None, write=60.0, pool=30.0),
            )
            try:
                upstream_resp = await self._unless_client_leaves(request, client.send(upstream_req, stream=True))
            except httpx.TimeoutException as exc:
                raise HTTPException(status_code=504, detail=f"Inference engine timed out: {exc}") from exc
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=f"Inference engine unreachable: {exc}") from exc
            collected_chunks: list[str] = []

            async def _stream_gen():
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        if is_human and subpath == "chat/completions":
                            collected_chunks.append(chunk.decode("utf-8", errors="ignore"))
                        yield chunk
                finally:
                    await upstream_resp.aclose()
                    if is_human and subpath == "chat/completions" and parsed_body.get("messages"):
                        reply_text = _extract_sse_reply("".join(collected_chunks))
                        state.log_human_probe(cid, messages=parsed_body["messages"], reply=reply_text)

            return StreamingResponse(
                _stream_gen(),
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
                headers=snap_headers,
            )

        try:
            resp = await self._unless_client_leaves(
                request, client.request(request.method, target_url, content=raw_body, headers=fwd_headers)
            )
        except httpx.TimeoutException as exc:
            raise HTTPException(status_code=504, detail=f"Inference engine timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Inference engine unreachable: {exc}") from exc
        content_type = resp.headers.get("content-type", "application/json")
        if is_human and subpath == "chat/completions" and resp.status_code == 200 and parsed_body.get("messages"):
            try:
                resp_json = resp.json()
                reply_text = resp_json["choices"][0]["message"]["content"]
                state.log_human_probe(cid, messages=parsed_body["messages"], reply=reply_text)
            except Exception:
                pass
        return StreamingResponse(
            iter([resp.content]),
            status_code=resp.status_code,
            media_type=content_type,
            headers=snap_headers,
        )

    async def _mock_reply(
        self, request: Request, subpath: str, cid: int, *, is_human: bool, headers: dict[str, str]
    ) -> JSONResponse:
        state = self.state
        if subpath == "models":
            return JSONResponse(
                {"object": "list", "data": [{"id": state.store.model_id, "object": "model"}]},
                headers=headers,
            )
        body = await request.json() if request.method == "POST" else {}
        msgs = body.get("messages") or [{"role": "user", "content": str(body.get("prompt", ""))}]
        reply = f"[mock #{cid}] Echo: {msgs[-1].get('content', '')}"
        if is_human and subpath == "chat/completions":
            state.log_human_probe(cid, messages=msgs, reply=reply)
        if subpath == "chat/completions":
            return JSONResponse(
                {
                    "id": f"chatcmpl-mock-{cid}",
                    "object": "chat.completion",
                    "model": state.store.model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 8, "total_tokens": 16},
                },
                headers=headers,
            )
        return JSONResponse(
            {
                "id": f"cmpl-mock-{cid}",
                "object": "text_completion",
                "model": state.store.model_id,
                "choices": [{"index": 0, "text": reply, "finish_reason": "stop"}],
            },
            headers=headers,
        )


def _extract_sse_reply(sse_text: str) -> str:
    parts: list[str] = []
    for line in sse_text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
            delta = (obj.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("reasoning_content"):
                parts.append(delta["reasoning_content"])
            if delta.get("content"):
                parts.append(delta["content"])
        except Exception:
            pass
    return "".join(parts)
