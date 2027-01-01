"""Minimal Python client SDK (`import lwsp`) for coding agents on the GPU machine."""

from __future__ import annotations

import functools
import inspect
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, Concatenate

import httpx

from lwsp.archive import extract_tar
from lwsp.compute.session import resolve_api_key
from lwsp.errors import EditLostError, EngineError, InvalidEditError, LWSPError, ModelFrozenError
from lwsp.types import (
    CheckpointRecord,
    EditSurvival,
    LowRank,
    RawOverride,
    RowSparse,
    ServerStatus,
    Serving,
    TensorDiffStats,
)


def _default_base_url() -> str:
    return os.environ.get("LWSP_URL", "http://127.0.0.1:8000").rstrip("/")


_CHURN_WARN_COUNT = 3
_CHURN_WARN_TIME_COUNT = 2
_CHURN_WARN_TIME_S = 15.0


def _maybe_warn_sleep_churn(data: dict[str, Any]) -> None:
    if os.environ.get("LWSP_NO_CHURN_WARN", "").strip().lower() in ("1", "true", "yes"):
        return
    transitioned = data.get("transitioned")
    if transitioned is None:
        transitioned = float(data.get("sleep_s", 0.0)) > 0.0
    if not transitioned:
        return
    sleep_count = int(data.get("sleep_count", 0))
    total_s = float(data.get("total_sleep_wake_s", 0.0))
    if sleep_count >= _CHURN_WARN_COUNT or (sleep_count >= _CHURN_WARN_TIME_COUNT and total_s >= _CHURN_WARN_TIME_S):
        print(
            f"[lwsp] Hint: sleep cycle #{sleep_count} ({total_s:.1f}s spent sleeping/waking so far).\n"
            "      Avoid sleeping inside an edit/eval loop:\n"
            "      - Inspecting weights or deltas? Use lwsp.weight(name) / lwsp.delta(name) / lwsp.patch(name) (zero GPU sleep).\n"
            "      - Extracting activations/probes? Batch in one asleep pass, cache to /dev/shm/*.pt, "
            "then sweep lwsp.edit() while awake.",
            file=sys.stderr,
        )


def _shm_dir() -> Path:
    shm = Path("/dev/shm")
    if shm.exists() and os.access(shm, os.W_OK):
        return shm
    return Path(tempfile.gettempdir())


def _extract_to(archive: Path, folder: Path, *, overwrite: bool) -> Path:
    """Unpack into `folder` in one step, so a failure never leaves it half-written."""
    folder = folder.resolve()
    if folder.exists():
        if not folder.is_dir():
            raise FileExistsError(f"Destination exists and is not a directory: {folder}")
        if any(folder.iterdir()) and not overwrite:
            raise FileExistsError(f"Destination directory {folder} is not empty. Choose a new path or pass overwrite=True.")
    stage = archive.parent / "extracted"
    stage.mkdir()
    extract_tar(archive, stage)
    if folder.exists():
        shutil.rmtree(folder)
    stage.replace(folder)
    return folder


def _response_error(r: httpx.Response, method: str, path: str) -> LWSPError:
    """Turn an error response into the matching exception."""
    try:
        body = r.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        body = {}
    detail = body.get("detail") or r.text
    if body.get("error") == "EditLostError":
        lost = {name: EditSurvival.model_validate(s) for name, s in body["survival"].items()}
        return EditLostError(detail, lost, body["max_loss"])
    kind: type[LWSPError] = LWSPError
    if r.status_code == ModelFrozenError.status_code:
        kind = ModelFrozenError
    elif r.status_code >= 500 or body.get("error") in ("EngineError", "VRAMGuardError"):
        kind = EngineError
    elif path.startswith(("/lwsp/edit", "/lwsp/import", "/lwsp/serve")) and r.status_code in (400, 422):
        kind = InvalidEditError
    error = kind(f"{detail} (HTTP {r.status_code} on {method} {path})")
    error.status_code = r.status_code
    return error


def _warn_checkpoint_issues(rec: CheckpointRecord) -> None:
    for msg in rec.warnings:
        print(f"[lwsp] Warning: {msg}", file=sys.stderr)
    if rec.rounding_warning:
        print(f"[lwsp] Warning: {rec.rounding_warning}", file=sys.stderr)


def _saved(data: dict[str, Any]) -> CheckpointRecord:
    rec, now = CheckpointRecord.model_validate(data["checkpoint"]), Serving.model_validate(data["serving"])
    beside = f" with {', '.join(now.loras)} as LoRA" if now.loras else ""
    print(f"[lwsp] Saved as {rec.ref}. Still serving {now.live}{beside}.", file=sys.stderr)
    _warn_checkpoint_issues(rec)
    return rec


def _move_patch_device(val: Any, device: Any) -> Any:
    if val is None or device is None or str(device) == "cpu":
        return val
    if isinstance(val, LowRank):
        return LowRank(U=val.U.to(device=device), V=val.V.to(device=device))
    if isinstance(val, RowSparse):
        return RowSparse(rows=val.rows.to(device=device), delta=val.delta.to(device=device))
    if isinstance(val, RawOverride):
        return RawOverride(tensor=val.tensor.to(device=device))
    return val.to(device=device)


class Client:
    """Thin HTTP client talking to the local or remote lwsp Control Plane (:8000)."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 600.0,
        http_client: httpx.Client | None = None,
        api_key: str | None = None,
    ):
        self.base_url = (base_url or _default_base_url()).rstrip("/")
        self.timeout = timeout
        self._external_client = http_client
        self._api_key = api_key if api_key is not None else resolve_api_key(self.base_url)
        self._pool_client: httpx.Client | None = None
        self._force_upload: bool = False

    def _auth_headers(self) -> dict[str, str]:
        if self._api_key:
            return {"Authorization": f"Bearer {self._api_key}"}
        return {}

    def _get_client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        if self._pool_client is None or self._pool_client.is_closed:
            self._pool_client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                headers=self._auth_headers(),
            )
        return self._pool_client

    def close(self) -> None:
        if self._pool_client is not None and not self._pool_client.is_closed:
            self._pool_client.close()
        self._pool_client = None

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _is_loopback(self) -> bool:
        return self.base_url.startswith(("http://127.0.0.1", "http://localhost", "http://testserver"))

    def _raw_request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        client = self._get_client()
        if self._external_client is not None and self._api_key:
            headers = dict(kwargs.pop("headers", None) or {})
            headers.setdefault("Authorization", f"Bearer {self._api_key}")
            kwargs["headers"] = headers
        try:
            return client.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise EngineError(
                f"No answer from the lwsp server at {self.base_url} ({type(exc).__name__}: {exc}). "
                "The request may still have gone through, so check lwsp.status() before repeating it."
            ) from exc

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        r = self._raw_request(method, path, **kwargs)
        if r.status_code >= 400:
            raise _response_error(r, method, path)
        return r.json()

    def status(self) -> ServerStatus:
        return ServerStatus.model_validate(self._request("GET", "/lwsp/status"))

    def checkpoints(self) -> list[CheckpointRecord]:
        data = self._request("GET", "/lwsp/checkpoints")
        return [CheckpointRecord.model_validate(c) for c in data["checkpoints"]]

    def logs(self, *, source: str = "all", lines: int = 100) -> dict[str, Any]:
        """Fetch recent Control Plane logs, engine logs, and/or structured events."""
        return self._request("GET", "/lwsp/logs", params={"source": source, "lines": lines})

    def events(self) -> Iterator[dict[str, Any]]:
        """What happens on the server: recent events first, then new ones as they come, without end."""
        headers = self._auth_headers() if self._external_client is not None else None
        with self._get_client().stream("GET", "/lwsp/events", headers=headers, timeout=None) as resp:
            if resp.status_code >= 400:
                resp.read()
                raise _response_error(resp, "GET", "/lwsp/events")
            for line in resp.iter_lines():
                if line.startswith("data:") and (data := line[5:].strip()):
                    yield json.loads(data)

    def diff(self, a: str = "current", b: str = "base") -> dict[str, TensorDiffStats]:
        data = self._request("GET", "/lwsp/diff", params={"a": a, "b": b})
        return {k: TensorDiffStats.model_validate(v) for k, v in data["tensors"].items()}

    def edit(
        self,
        add: dict[str, Any] | None = None,
        *,
        replace: dict[str, Any] | None = None,
        reset: Iterable[str] | None = None,
        from_ref: str = "current",
        tag: str | None = None,
        note: str = "",
        max_loss: float | None = None,
    ) -> CheckpointRecord:
        """Save a new checkpoint built from `from_ref`. What is being served doesn't change until `serve`.

        - `add`: `{name: tensor | lwsp.rows(...) | lwsp.low_rank(...) | lwsp.raw(...)}` added onto `from_ref`.
        - `replace`: `{name: ...}` replaces ONLY those tensors' deltas while keeping all other tensors from `from_ref`.
        - `reset`: `[name, ...]` drops those tensors' deltas so they cleanly revert to `#0` (`base`).
        - `tag`: optional tag name to attach atomically to the new checkpoint.
        """
        from lwsp.store.format import encode_patch_to_file

        add_map = dict(add or {})
        replace_map = dict(replace or {})
        reset_list = list(reset or ())
        if not add_map and not replace_map and not reset_list:
            raise InvalidEditError("Edit must specify at least one of add, replace, or reset")
        if overlap_ar := set(add_map) & set(replace_map):
            raise InvalidEditError(f"Tensors cannot appear in both add and replace: {sorted(overlap_ar)}")
        combined = {**add_map, **replace_map}
        if overlap_r := set(combined) & set(reset_list):
            raise InvalidEditError(f"Cannot both edit and reset the same tensor(s): {sorted(overlap_r)}")
        options = {
            "replace_keys": sorted(replace_map),
            "reset": reset_list,
            "from_ref": from_ref,
            "tag": tag,
            "note": note,
            "max_loss": max_loss,
        }
        if not combined:
            return _saved(self._request("POST", "/lwsp/edit", json=options))

        patch = _shm_dir() / f"lwsp_patch_{uuid.uuid4().hex}.safetensors"
        try:
            try:
                encode_patch_to_file(combined, patch)
            except (TypeError, ValueError) as exc:
                raise InvalidEditError(str(exc)) from exc
            if self._is_loopback() and not self._force_upload:
                r = self._raw_request("POST", "/lwsp/edit", json={"patch_path": str(patch), **options})
                if r.status_code < 400:
                    return _saved(r.json())
                if r.status_code != 400 or "Patch file not found on server" not in r.text:
                    raise _response_error(r, "POST", "/lwsp/edit")
                self._force_upload = True  # this address must be a tunnel to another machine
            return self._upload_patch(patch, options)
        finally:
            patch.unlink(missing_ok=True)

    def _upload_patch(self, file: Path, options: dict[str, Any], *, name: str = "patch.safetensors") -> CheckpointRecord:
        form = {k: json.dumps(v) if isinstance(v, list) else str(v) for k, v in options.items() if v is not None}
        with file.open("rb") as content:
            upload = {"file": (name, content, "application/octet-stream")}
            return _saved(self._request("POST", "/lwsp/edit_upload", files=upload, data=form))

    def _upload_local_checkpoint(
        self,
        src: Path,
        kind: str,
        *,
        tag: str | None,
        scale: float,
        max_loss: float,
        note: str,
    ) -> CheckpointRecord:
        if kind == "lora":
            from lwsp.store.peft import lora_base_model_warning, read_lora

            base_warn: str | None = None
            try:
                st_data = self._request("GET", "/lwsp/status")
                if isinstance(st_data, dict) and st_data.get("model_id"):
                    base_warn = lora_base_model_warning(
                        src, str(st_data["model_id"]), st_data.get("model_path")
                    )
            except Exception:
                pass

            deltas = read_lora(src, scale=scale)
            rec = self.edit(
                deltas,
                from_ref="base",
                tag=tag,
                note=note or f"Imported LoRA {src.name}",
                max_loss=max_loss,
            )
            if base_warn:
                rec.warnings.append(base_warn)
                print(f"[lwsp] Warning: {base_warn}", file=sys.stderr)
            return rec
        if kind == "delta":
            from lwsp.store.format import (
                decode_patch_file,
                read_patch_metadata,
                scale_entry,
                write_entries,
            )

            options = {"from_ref": "base", "note": note or f"Imported delta {src.name}", "max_loss": max_loss, "tag": tag}
            if scale == 1.0:
                return self._upload_patch(src, options, name=src.name)
            scaled = _shm_dir() / f"lwsp_import_{uuid.uuid4().hex}.safetensors"
            try:
                entries = {k: scale_entry(v, float(scale), k) for k, v in decode_patch_file(src).items()}
                write_entries(entries, scaled, metadata=read_patch_metadata(src))
                return self._upload_patch(scaled, options, name=src.name)
            finally:
                scaled.unlink(missing_ok=True)
        raise InvalidEditError(
            f"Cannot upload full local HF model directory {src!r} to a remote server; "
            "push it to Hugging Face Hub or put it on the GPU machine."
        )

    def import_checkpoint(
        self,
        source: str | Path,
        *,
        tag: str | None = "trained",
        scale: float = 1.0,
        rank: int | None = None,
        atol: float = 0.0,
        max_loss: float = 1.0,
        note: str = "",
    ) -> CheckpointRecord:
        """Save a PEFT LoRA, full HF checkpoint, or standalone delta file as a checkpoint on `#0` (`base`).

        What is being served doesn't change until `serve`. Serving it live rounds it to the model's own
        number format, which can lose part of it. Imports accept any loss by default and warn above 10%.
        Pass `max_loss` to refuse with `EditLostError` instead. The session's `max_loss` applies to edits only.
        """
        from lwsp.store.source import classify_checkpoint_source

        raw_source = str(source)
        local_path = Path(raw_source).expanduser()
        local_kind: str | None = None
        if local_path.exists():
            try:
                local_kind = classify_checkpoint_source(local_path)
            except (FileNotFoundError, ValueError) as exc:
                raise InvalidEditError(str(exc)) from exc

        options = {"tag": tag, "scale": scale, "max_loss": max_loss, "note": note}
        can_upload = local_kind in ("lora", "delta")
        if can_upload and (not self._is_loopback() or self._force_upload):
            return self._upload_local_checkpoint(local_path.resolve(), str(local_kind), **options)

        source_on_server = str(local_path.resolve()) if local_kind is not None else raw_source
        r = self._raw_request(
            "POST", "/lwsp/import", json={"source": source_on_server, "rank": rank, "atol": atol, **options}
        )
        if r.status_code == 400 and can_upload and "Checkpoint source does not exist" in r.text:
            self._force_upload = True  # this address must be a tunnel to another machine
            return self._upload_local_checkpoint(local_path.resolve(), str(local_kind), **options)
        if r.status_code >= 400:
            raise _response_error(r, "POST", "/lwsp/import")
        return _saved(r.json())

    def serve(self, ref: str, loras: Iterable[str] = (), *, wait_if_frozen: bool = True) -> Serving:
        """Serve exactly these versions, replacing whatever was served before.

        `ref` becomes the live version: it goes into the engine's weights and answers `/v1`. Each of `loras` is served next to it, without
        rounding, and answers `/ref/{ref}/v1`. Anything that can't be served this way raises, and what was
        served before stays up. LoRAs need a session launched with `--lora-slots`.
        """
        if isinstance(loras, str):
            raise TypeError('loras must be a list of refs, such as ["#2"]')
        data = self._request(
            "POST",
            "/lwsp/serve",
            params={"wait": str(wait_if_frozen).lower()},
            json={"live": ref, "loras": list(loras)},
        )
        return Serving.model_validate(data["serving"])

    def tag(self, name: str, ref: str = "current") -> CheckpointRecord:
        data = self._request("POST", "/lwsp/tag", json={"name": name, "ref": ref})
        return CheckpointRecord.model_validate(data["checkpoint"])

    def export(self, out_dir: str | Path, *, ref: str = "current", standalone: bool = False) -> Path:
        data = self._request(
            "POST",
            "/lwsp/export",
            json={"out_dir": str(out_dir), "ref": ref, "standalone": standalone},
        )
        return Path(data["out_dir"])

    def sleep(self, *, wait_if_frozen: bool = True, warn: bool = True) -> float:
        data = self._request("POST", "/lwsp/sleep", params={"wait": str(wait_if_frozen).lower()})
        if warn:
            _maybe_warn_sleep_churn(data)
        return float(data["sleep_s"])

    def wake(self, *, force: bool = False) -> float:
        data = self._request("POST", "/lwsp/wake", json={"force": force})
        return float(data["wake_s"])

    def freeze(self, reason: str = "sdk freeze") -> dict[str, Any]:
        return self._request("POST", "/lwsp/freeze", json={"frozen": True, "reason": reason})

    def unfreeze(self) -> dict[str, Any]:
        return self._request("POST", "/lwsp/freeze", json={"frozen": False, "reason": ""})

    def prune(self, *, keep_refs: list[str] | None = None, wait_if_frozen: bool = True) -> list[int]:
        """Delete untagged, non-active checkpoints to reclaim disk space."""
        data = self._request(
            "POST",
            "/lwsp/prune",
            params={"wait": str(wait_if_frozen).lower()},
            json={"keep_refs": list(keep_refs or [])},
        )
        return [int(cid) for cid in data["pruned_ids"]]

    def _stream_download(
        self,
        path: str,
        dest_file: Path,
        *,
        params: dict[str, Any] | None = None,
        progress_cb: Callable[[int], None] | None = None,
    ) -> dict[str, str]:
        client = self._get_client()
        headers = self._auth_headers() if self._external_client is not None else None
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_file.with_name(f".{dest_file.name}.{uuid.uuid4().hex}.tmp")
        try:
            try:
                with client.stream("GET", path, params=params, headers=headers) as resp:
                    if resp.status_code >= 400:
                        resp.read()
                        raise _response_error(resp, "GET", path)
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    with tmp.open("wb") as fp:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if chunk:
                                fp.write(chunk)
                                if progress_cb is not None:
                                    progress_cb(len(chunk))
            except httpx.TransportError as exc:
                raise EngineError(
                    f"No answer from the lwsp server at {self.base_url} ({type(exc).__name__}: {exc}). "
                    "Check lwsp.status() before retrying."
                ) from exc
            os.replace(tmp, dest_file)
            return resp_headers
        finally:
            tmp.unlink(missing_ok=True)

    def download_delta(
        self,
        out_path: str | Path,
        *,
        ref: str = "current",
        progress_cb: Callable[[int], None] | None = None,
    ) -> Path:
        """Download a single `lwsp-delta/v1` `.safetensors` checkpoint from the Control Plane."""
        dst = Path(out_path)
        self._stream_download(
            "/lwsp/download/delta",
            dst,
            params={"ref": ref},
            progress_cb=progress_cb,
        )
        return dst.resolve()

    def download_repo(
        self,
        out_path: str | Path,
        *,
        extract: bool = True,
        overwrite: bool = False,
        include_agent: bool = True,
        progress_cb: Callable[[int], None] | None = None,
    ) -> Path:
        """Download the full LWSP delta repo (`ckpts/` + `human_probes.jsonl` + optional agent session history)."""
        params = {"include_agent": str(include_agent).lower()}
        extract = extract and not str(out_path).endswith((".tar.gz", ".tgz"))
        return self._download_archive("/lwsp/download/repo", out_path, params, extract, overwrite, progress_cb)

    def _download_archive(
        self,
        path: str,
        out_path: str | Path,
        params: dict[str, Any],
        extract: bool,
        overwrite: bool,
        progress_cb: Callable[[int], None] | None,
    ) -> Path:
        dst = Path(out_path)
        if not extract:
            self._stream_download(path, dst, params=params, progress_cb=progress_cb)
            return dst.resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".lwsp-download-") as scratch:
            archive = Path(scratch) / "archive"
            self._stream_download(path, archive, params=params, progress_cb=progress_cb)
            return _extract_to(archive, dst, overwrite=overwrite)

    def download_model(
        self,
        out_path: str | Path,
        *,
        ref: str = "current",
        extract: bool = True,
        overwrite: bool = False,
        progress_cb: Callable[[int], None] | None = None,
    ) -> Path:
        """Download the full standalone native-dtype HF checkpoint for `ref`."""
        extract = extract and not str(out_path).endswith(".tar")
        return self._download_archive("/lwsp/download/model", out_path, {"ref": ref}, extract, overwrite, progress_cb)

    def _local_ckpt_info(self, ref: str, caller: str) -> dict[str, Any]:
        info = self._request("GET", "/lwsp/ckpt_file", params={"ref": ref})
        model_path = Path(info["model_path"])
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model path {str(model_path)!r} is not accessible on this machine "
                "(the Control Plane appears to be running on a remote host or SSH tunnel). "
                f"Run lwsp.{caller}() on the GPU machine."
            )
        return info

    def weight(
        self,
        name: str,
        *,
        ref: str = "current",
        device: Any = "cpu",
        dtype: Any = None,
    ) -> Any:
        """Read a single materialized parameter at `ref`—zero GPU sleep needed.

        For FP8 models, pass `dtype=torch.float32` to get real weights. Without a dtype you get the
        stored FP8 numbers, which are not real weights until multiplied by `weight_scale_inv`.
        """
        import torch

        from lwsp.store.read import read_single_tensor

        info = self._local_ckpt_info(ref, "weight")
        target_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        tensor = read_single_tensor(
            info["model_path"],
            name,
            ckpt_file=info.get("ckpt_file"),
            real=target_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64),
        )
        if target_dtype is not None or (device is not None and str(device) != "cpu"):
            tensor = tensor.to(device=device, dtype=target_dtype)
        return tensor

    def delta(
        self,
        name: str,
        *,
        ref: str = "current",
        vs: str = "base",
        device: Any = "cpu",
        dtype: Any = None,
    ) -> Any:
        """Read the realized FP32 weight difference `W(ref) - W(vs)` for one parameter—zero GPU sleep."""
        import torch

        from lwsp.store.read import read_single_delta

        info_ref = self._local_ckpt_info(ref, "delta")
        vs_ckpt_file: str | None = None
        if vs == ref:
            vs_ckpt_file = info_ref.get("ckpt_file")
        elif vs != "base":
            vs_ckpt_file = self._local_ckpt_info(vs, "delta").get("ckpt_file")
        tensor = read_single_delta(
            info_ref["model_path"],
            name,
            ref_ckpt_file=info_ref.get("ckpt_file"),
            vs_ckpt_file=vs_ckpt_file,
        )
        target_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        if target_dtype is not None or (device is not None and str(device) != "cpu"):
            tensor = tensor.to(device=device, dtype=target_dtype)
        return tensor

    def patch(
        self,
        name: str,
        *,
        ref: str = "current",
        device: Any = "cpu",
    ) -> Any:
        """Read the exact stored patch (`LowRank`, `RowSparse`, `RawOverride`, `Tensor`, or `None`) at `ref`."""
        from lwsp.store.read import read_single_entry

        info = self._local_ckpt_info(ref, "patch")
        entry = read_single_entry(info["model_path"], name, ckpt_file=info.get("ckpt_file"))
        return _move_patch_device(entry, device)

    def load_hf(
        self,
        *,
        ref: str = "current",
        dtype: Any = "auto",
        device_map: Any = "auto",
        auto_sleep: bool = True,
        **from_pretrained_kwargs: Any,
    ) -> tuple[Any, Any]:
        """Auto-sleep the inference engine, load the cached HF model from warm OS page cache,
        and replay checkpoint `ref`, so native PyTorch matches the live server when `ref` is live.
        A version served as a LoRA differs slightly here, because this rounds it into the weights.
        """
        os.environ.setdefault("USE_HUB_KERNELS", "0")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        info = self._local_ckpt_info(ref, "load_hf")
        model_path = info["model_path"]
        ckpts_dir = info["ckpts_dir"]

        if auto_sleep:
            self.sleep()
            if ref == "current":
                info = self._request("GET", "/lwsp/ckpt_file", params={"ref": ref})

        has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if dtype == "auto" and (torch.cuda.is_available() or has_mps):
            dtype = torch.bfloat16
        if device_map == "auto":
            if torch.cuda.is_available() and torch.cuda.device_count() == 1:
                device_map = {"": 0}
            elif not torch.cuda.is_available() and has_mps:
                device_map = {"": "mps"}

        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=device_map,
            local_files_only=True,
            **from_pretrained_kwargs,
        )
        model.eval()

        if info["ckpt_id"] != 0:
            from lwsp.store.store import DeltaStore

            store = DeltaStore(model_path, ckpts_dir, model_id=info.get("model_id", ""))
            store.apply_to_hf_model(model, ref=info["ckpt_id"])
        return model, tok


def _shortcut[**P, R](method: Callable[Concatenate[Client, P], R]) -> Callable[P, R]:
    """The same call as a plain function, `lwsp.edit(...)`, on the default server."""

    @functools.wraps(method)
    def call(*args: P.args, **kwargs: P.kwargs) -> R:
        with Client() as client:
            return getattr(client, method.__name__)(*args, **kwargs)

    signature = inspect.signature(method)
    call.__signature__ = signature.replace(parameters=list(signature.parameters.values())[1:])  # type: ignore[attr-defined]
    return call


status = _shortcut(Client.status)
checkpoints = _shortcut(Client.checkpoints)
diff = _shortcut(Client.diff)
edit = _shortcut(Client.edit)
import_checkpoint = _shortcut(Client.import_checkpoint)
serve = _shortcut(Client.serve)
tag = _shortcut(Client.tag)
export = _shortcut(Client.export)
sleep = _shortcut(Client.sleep)
wake = _shortcut(Client.wake)
prune = _shortcut(Client.prune)
download_delta = _shortcut(Client.download_delta)
download_repo = _shortcut(Client.download_repo)
download_model = _shortcut(Client.download_model)
weight = _shortcut(Client.weight)
delta = _shortcut(Client.delta)
patch = _shortcut(Client.patch)
load_hf = _shortcut(Client.load_hf)


def auth_headers() -> dict[str, str]:
    """Headers for calling this server's `/v1` directly; empty when it has no key."""
    with Client() as client:
        return client._auth_headers()
