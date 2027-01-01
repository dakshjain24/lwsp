"""FastAPI Control Plane application (:8000).

Routes:
- `/control`           Control Plane UI (checkpoints, diff norms, Freeze/Unfreeze, live SSE logs, Open Chat)
- `/chat`              Chat page for comparing the versions being served
- `/lwsp/*`             Save edits, serve, tag, diff, export, sleep/wake, freeze, SSE events
- `/v1/*`              OpenAI-compatible proxy to SGLang/vLLM (auto-wake + `X-LWSP-Snapshot` header)
- `/ref/{ref}/v1/*`    Same proxy pinned to a checkpoint ID or tag (`409` if weights changed)
- `/human/v1/*`        Same proxy for human testing (logs conversations to `/work/human_probes.jsonl`)
"""

from __future__ import annotations

import hmac
import json
import shutil
import tempfile
import traceback
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import iterate_in_threadpool, run_in_threadpool
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)

from lwsp import __version__
from lwsp.errors import EditLostError, LWSPError
from lwsp.server.proxy import OpenAIProxy
from lwsp.server.state import ControlPlaneState
from lwsp.types import (
    EditRequest,
    ExportRequest,
    FreezeRequest,
    ImportCheckpointRequest,
    PruneRequest,
    ServeRequest,
    TagRequest,
    WakeRequest,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@contextmanager
def _refusals(unknown_ref: int = 400) -> Iterator[None]:
    """Answer a wrong request with 4xx and the reason."""
    try:
        yield
    except KeyError as exc:
        raise HTTPException(status_code=unknown_ref, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(state: ControlPlaneState, *, api_key: str | None = None) -> FastAPI:
    configured_key = (api_key or "").strip() or None

    def _check_auth(request: Request) -> None:
        if configured_key is None:
            return
        auth = request.headers.get("authorization", "")
        token = ""
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        elif request.headers.get("x-api-key"):
            token = request.headers["x-api-key"].strip()
        elif request.query_params.get("api_key"):
            token = request.query_params["api_key"].strip()
        if not token or not hmac.compare_digest(token, configured_key):
            raise HTTPException(status_code=401, detail="Unauthorized: invalid or missing API key")

    proxy = OpenAIProxy(state)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await proxy.close()

    app = FastAPI(title="lwsp Control Plane", version=__version__, lifespan=lifespan)
    app.state.lwsp = state

    @app.exception_handler(LWSPError)
    async def lwsp_error(_request: Request, exc: LWSPError) -> JSONResponse:
        body: dict[str, Any] = {"detail": str(exc), "error": type(exc).__name__}
        if isinstance(exc, EditLostError):
            body["survival"] = {name: s.model_dump() for name, s in exc.survival.items()}
            body["max_loss"] = exc.max_loss
        return JSONResponse(body, status_code=exc.status_code)

    @app.exception_handler(RuntimeError)
    async def engine_failure(_request: Request, exc: RuntimeError) -> JSONResponse:
        traceback.print_exception(exc)  # keep it in the server log
        return JSONResponse({"detail": str(exc), "error": "EngineError"}, status_code=500)

    auth_dep = [Depends(_check_auth)]

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/control")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "engine_healthy": (not state._sync_failed) and state.engine.health(),
            "active_ref": f"#{state.store.active_id}",
        }

    @app.get("/control", response_class=HTMLResponse)
    async def control_ui() -> HTMLResponse:
        html = (STATIC_DIR / "control.html").read_text(encoding="utf-8")
        return HTMLResponse(content=html)

    @app.get("/chat", response_class=HTMLResponse)
    async def chat_ui() -> HTMLResponse:
        return HTMLResponse(content=(STATIC_DIR / "chat.html").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Control Plane / Agent SDK API (/lwsp/*)
    # ------------------------------------------------------------------

    @app.get("/lwsp/status", dependencies=auth_dep)
    async def lwsp_status(request: Request) -> dict[str, Any]:
        origin = str(request.base_url).rstrip("/")
        return state.status(base_url_override=origin).model_dump()

    @app.get("/lwsp/checkpoints", dependencies=auth_dep)
    async def lwsp_checkpoints() -> dict[str, Any]:
        return {
            "active_id": state.store.active_id,
            "tags": state.store.tags,
            "checkpoints": [
                rec.model_dump() for _, rec in sorted(state.store.checkpoints.items(), reverse=True)
            ],
        }

    @app.get("/lwsp/diff", dependencies=auth_dep)
    async def lwsp_diff(a: str = "current", b: str = "base") -> dict[str, Any]:
        with _refusals(unknown_ref=404):
            d = state.store.diff(a=a, b=b)
        return {"a": a, "b": b, "tensors": {k: v.model_dump() for k, v in d.items()}}

    @app.post("/lwsp/edit", dependencies=auth_dep)
    async def lwsp_edit(req: EditRequest) -> dict[str, Any]:
        if req.patch_path is not None and not Path(req.patch_path).is_file():
            raise HTTPException(
                status_code=400,
                detail=f"Patch file not found on server: {req.patch_path}",
            )
        with _refusals():
            rec = await state.edit(**req.model_dump())
        return {"checkpoint": rec.model_dump(), "serving": state.serving.model_dump()}

    @app.post("/lwsp/edit_upload", dependencies=auth_dep)
    async def lwsp_edit_upload(
        file: Annotated[UploadFile, File()],
        replace_keys: Annotated[str, Form()] = "[]",
        reset: Annotated[str, Form()] = "[]",
        from_ref: Annotated[str, Form()] = "current",
        tag: Annotated[str | None, Form()] = None,
        note: Annotated[str, Form()] = "",
        max_loss: Annotated[float | None, Form(ge=0, le=1)] = None,
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="lwsp-upload-") as folder, _refusals():
            patch = Path(folder) / "patch.safetensors"
            with patch.open("wb") as out:
                await run_in_threadpool(shutil.copyfileobj, file.file, out)
            req = EditRequest(
                patch_path=str(patch), replace_keys=json.loads(replace_keys), reset=json.loads(reset),
                from_ref=from_ref, tag=tag or None, note=note, max_loss=max_loss,
            )
            rec = await state.edit(**req.model_dump())
        return {"checkpoint": rec.model_dump(), "serving": state.serving.model_dump()}

    @app.post("/lwsp/import", dependencies=auth_dep)
    async def lwsp_import(req: ImportCheckpointRequest) -> dict[str, Any]:
        with _refusals():
            rec = await state.import_checkpoint(**req.model_dump())
        return {"checkpoint": rec.model_dump(), "serving": state.serving.model_dump()}

    @app.post("/lwsp/serve", dependencies=auth_dep)
    async def lwsp_serve(
        req: ServeRequest,
        wait: bool = Query(default=True),
        x_lwsp_human: str | None = Header(default=None),
    ) -> dict[str, Any]:
        with _refusals(unknown_ref=404):
            serving, push_info = await state.serve(
                live=req.live,
                loras=req.loras,
                is_human=(x_lwsp_human == "1"),
                wait_if_frozen=wait,
            )
        return {"serving": serving.model_dump(), "push": push_info}

    @app.post("/lwsp/tag", dependencies=auth_dep)
    async def lwsp_tag(req: TagRequest) -> dict[str, Any]:
        with _refusals():
            rec = state.tag(req.name, req.ref)
        return {"tag": req.name, "checkpoint": rec.model_dump()}

    @app.post("/lwsp/prune", dependencies=auth_dep)
    async def lwsp_prune(
        req: PruneRequest | None = None,
        wait: bool = Query(default=True),
        x_lwsp_human: str | None = Header(default=None),
    ) -> dict[str, Any]:
        keep_refs = req.keep_refs if req is not None else []
        with _refusals(unknown_ref=404):
            pruned = await state.prune_checkpoints(
                keep_refs=keep_refs,
                is_human=(x_lwsp_human == "1"),
                wait_if_frozen=wait,
            )
        return {"pruned_ids": pruned, "remaining": len(state.store.checkpoints)}

    @app.post("/lwsp/export", dependencies=auth_dep)
    async def lwsp_export(req: ExportRequest) -> dict[str, Any]:
        with _refusals(unknown_ref=404):
            out = state.store.export_checkpoint(req.out_dir, ref=req.ref, standalone=req.standalone)
        state.emit("export", f"Exported {req.ref} to {out} (standalone={req.standalone})", {"out_dir": str(out)})
        return {"out_dir": str(out), "ref": req.ref, "standalone": req.standalone}

    @app.post("/lwsp/sleep", dependencies=auth_dep)
    async def lwsp_sleep(
        wait: bool = Query(default=True),
        x_lwsp_human: str | None = Header(default=None),
    ) -> dict[str, Any]:
        dt, telemetry = await state.sleep_engine_with_telemetry(
            is_human=(x_lwsp_human == "1"),
            wait_if_frozen=wait,
        )
        return {"status": "asleep", "sleep_s": dt, **telemetry}

    @app.post("/lwsp/wake", dependencies=auth_dep)
    async def lwsp_wake(req: WakeRequest | None = None) -> dict[str, Any]:
        force = req.force if req is not None else False
        dt, telemetry = await state.wake_engine_with_telemetry(force=force)
        return {"status": "awake", "wake_s": dt, **telemetry}

    @app.post("/lwsp/freeze", dependencies=auth_dep)
    async def lwsp_freeze(req: FreezeRequest) -> dict[str, Any]:
        await state.request_freeze(req.frozen, reason=req.reason)
        return {"frozen": state.frozen, "reason": state.freeze_reason, "active_ref": f"#{state.store.active_id}"}

    @app.get("/lwsp/ckpt_file", dependencies=auth_dep)
    async def lwsp_ckpt_file(ref: str = "current") -> dict[str, Any]:
        """Return local filesystem paths so `lwsp.load_hf()` can replay deltas with zero HTTP overhead."""
        with _refusals(unknown_ref=404):
            cid = state.store.resolve_ref(ref)
        rec = state.store.checkpoints[cid]
        return {
            "ckpt_id": cid,
            "ref": rec.ref,
            "model_id": state.store.model_id,
            "model_path": str(state.store.base_index.model_dir),
            "ckpts_dir": str(state.store.ckpts_dir),
            "ckpt_file": str(state.store.ckpts_dir / rec.file) if rec.file else None,
        }

    @app.get("/lwsp/download/delta", dependencies=auth_dep)
    async def lwsp_download_delta(ref: str = "current") -> FileResponse:
        """Download a single `lwsp-delta/v1` `.safetensors` checkpoint file."""
        with _refusals(unknown_ref=404):
            cid = state.store.resolve_ref(ref)
        rec = state.store.checkpoints[cid]
        if cid == 0 or not rec.file:
            raise HTTPException(
                status_code=400,
                detail="Checkpoint #0 (base) has no delta file; pass an edited ref or use /lwsp/download/model.",
            )
        delta_path = state.store.ckpts_dir / rec.file
        if not delta_path.is_file():
            raise HTTPException(status_code=404, detail=f"Checkpoint file missing on disk: {rec.file}")
        return FileResponse(
            path=delta_path,
            media_type="application/octet-stream",
            filename=f"lwsp_ckpt_{cid:04d}.safetensors",
            headers={
                "X-LWSP-Snapshot": f"#{cid}",
                "X-LWSP-Model-Id": state.store.model_id,
            },
        )

    @app.get("/lwsp/download/repo", dependencies=auth_dep)
    async def lwsp_download_repo(include_agent: bool = Query(default=True)) -> StreamingResponse:
        """Download the entire LWSP delta repo (`ckpts/` + `human_probes.jsonl` + optional agent session history)."""
        from lwsp.agent_state import stage_agent_state

        def _iter_repo_with_cleanup():
            with tempfile.TemporaryDirectory(prefix="lwsp-repo-dl-") as stage_raw:
                extra_files: dict[str, Path] = {}
                if state.human_probes_path.is_file():
                    extra_files["human_probes.jsonl"] = state.human_probes_path
                if include_agent:
                    extra_files.update(stage_agent_state(Path(stage_raw), work_dir=state.work_dir))
                yield from state.store.iter_repo_tar_gz_chunks(extra_files=extra_files or None)

        return StreamingResponse(
            iterate_in_threadpool(_iter_repo_with_cleanup()),
            media_type="application/gzip",
            headers={
                "Content-Disposition": 'attachment; filename="lwsp_repo.tar.gz"',
                "X-LWSP-Snapshot": f"#{state.store.active_id}",
                "X-LWSP-Model-Id": state.store.model_id,
            },
        )

    @app.get("/lwsp/download/model", dependencies=auth_dep)
    async def lwsp_download_model(ref: str = "current") -> StreamingResponse:
        """Stream a full standalone native-dtype HF checkpoint as an uncompressed `.tar`."""
        with _refusals(unknown_ref=404):
            cid = state.store.resolve_ref(ref)
        chunks = state.store.iter_export_tar_chunks(ref=f"#{cid}")
        return StreamingResponse(
            iterate_in_threadpool(chunks),
            media_type="application/x-tar",
            headers={
                "Content-Disposition": f'attachment; filename="lwsp_model_{cid:04d}.tar"',
                "X-LWSP-Snapshot": f"#{cid}",
                "X-LWSP-Model-Id": state.store.model_id,
            },
        )

    @app.get("/lwsp/events", dependencies=auth_dep)
    async def lwsp_events() -> StreamingResponse:
        async def _gen():
            async for ev in state.events.follow():
                yield f"data: {json.dumps(ev)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.get("/lwsp/logs", dependencies=auth_dep)
    async def lwsp_logs(
        source: str = Query(default="all", pattern="^(all|control|engine|events)$"),
        lines: int = Query(default=100, ge=1, le=5000),
    ) -> dict[str, Any]:
        """Return recent Control Plane logs, inference engine logs, and/or structured events."""
        return state.tail_logs(source=source, lines=lines)

    # ------------------------------------------------------------------
    # OpenAI Proxy (/v1/*, /ref/{ref}/v1/*, and /human/v1/*)
    # ------------------------------------------------------------------

    def _resolve_served(ref: str) -> int:
        """Checkpoint ID for a pinned ref. A ref that isn't being served is a 409."""
        cleaned = ref.strip()
        if cleaned == "current":
            raise HTTPException(
                status_code=400,
                detail="Cannot pin to 'current'; use a numeric checkpoint ID (e.g. /ref/3/v1) or a tag (e.g. /ref/best_v1/v1).",
            )
        try:
            cid: int | None = state.store.resolve_ref(cleaned)
        except KeyError:
            cid = None
        if cid is None or (cid != state.store.active_id and cid not in state.loras):
            now = state.serving
            loras = f" and, as LoRA, {', '.join(now.loras)}" if now.loras else ""
            raise HTTPException(status_code=409, detail=f"{cleaned} is not being served. Serving {now.live}{loras}.")
        return cid

    async def _picked_in_chat(request: Request) -> str | None:
        """The served version a person chose in the chat page's model list, such as '#3 best'."""
        if request.method != "POST" or not request.url.path.startswith("/human/"):
            return None
        try:
            model = str((await request.json()).get("model") or "")
        except (ValueError, AttributeError):
            return None
        return model.split()[0] if model.startswith("#") else None

    async def pinned_snapshot(request: Request):
        picked = await _picked_in_chat(request)
        # Request-scoped dependency cleanup runs after the last streaming chunk.
        async with state.inference_snapshot() as active_id:
            path_ref = request.path_params.get("ref") or picked
            cid = _resolve_served(path_ref) if path_ref else active_id
            header_req = request.headers.get("X-LWSP-Require-Snapshot")
            if header_req and _resolve_served(header_req) != cid:
                raise HTTPException(
                    status_code=409,
                    detail=f"This URL is answered by #{cid}, not {header_req}. Use /ref/{header_req.lstrip('#')}/v1.",
                )
            yield cid

    @app.api_route("/v1/{subpath:path}", methods=["GET", "POST"], dependencies=auth_dep)
    async def proxy_v1(
        request: Request,
        subpath: str,
        snapshot: int = Depends(pinned_snapshot, scope="request"),
    ) -> Any:
        return await proxy.forward(request, subpath, snapshot, is_human=False)

    @app.api_route("/ref/{ref}/v1/{subpath:path}", methods=["GET", "POST"], dependencies=auth_dep)
    async def proxy_pinned_v1(
        request: Request,
        ref: str,
        subpath: str,
        snapshot: int = Depends(pinned_snapshot, scope="request"),
    ) -> Any:
        return await proxy.forward(request, subpath, snapshot, is_human=False)

    @app.get("/human/v1/models", dependencies=auth_dep)
    async def human_models() -> dict[str, Any]:
        """The versions a person can chat with: the live one, then the LoRAs. Never wakes the engine."""
        loras = [" ".join([f"#{cid}", *state.store.checkpoints[cid].tags]) for cid in state.loras]
        return {"object": "list", "data": [{"id": name, "object": "model"} for name in [state.store.model_id, *loras]]}

    @app.api_route("/human/v1/{subpath:path}", methods=["GET", "POST"], dependencies=auth_dep)
    async def proxy_human_v1(
        request: Request,
        subpath: str,
        snapshot: int = Depends(pinned_snapshot, scope="request"),
    ) -> Any:
        return await proxy.forward(request, subpath, snapshot, is_human=True)

    return app
