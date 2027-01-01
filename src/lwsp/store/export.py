"""Writing a version out as a normal Hugging Face model, to a folder or as a tar stream."""

from __future__ import annotations

import ctypes
import errno
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
import uuid
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lwsp.store.apply import native_tensor, touched_names, validate_entries
from lwsp.store.base_model import BaseModelIndex, resolve_model_dir, verify_base_model
from lwsp.store.format import DeltaEntry, decode_patch_file, read_patch_metadata
from lwsp.store.manifest import load_repo_manifest, resolve_manifest_ref

INDEX_FILE = "model.safetensors.index.json"
EDITS_FILE = "lwsp_edits.safetensors"
MARKER_FILE = ".lwsp-export.json"  # lists what we wrote, so a later export replaces only its own files


class _Export:
    """The files that make up one version of a model."""

    def __init__(self, index: BaseModelIndex, entries: dict[str, DeltaEntry], label: str):
        self.index, self.entries, self.label = index, entries, label
        self.touched = set(touched_names(index, entries))
        self.shards: dict[str, list[str]] = {}
        for name, shard in sorted(index.weight_map.items()):
            self.shards.setdefault(shard, []).append(name)

    def other_files(self) -> Iterator[tuple[str, Path]]:
        """Config, tokenizer and anything else that holds no weights."""
        root = self.index.model_dir
        for path in sorted(root.rglob("*")):
            name = str(path.relative_to(root))
            top_level_weights = path.parent == root and (path.name.endswith(".safetensors") or path.name in (INDEX_FILE, MARKER_FILE))
            if path.is_file() and not top_level_weights:
                yield name, path

    def is_edited(self, shard: str) -> bool:
        return not self.touched.isdisjoint(self.shards[shard])

    def write_shard(self, shard: str, out: Path) -> None:
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(self.index.model_dir / shard), framework="pt", device="cpu") as f:
            for name in self.shards[shard]:
                tensors[name] = native_tensor(self.index, self.entries, name) if name in self.touched else f.get_tensor(name)
        save_file(tensors, str(out), metadata={"format": "pt"})

    def index_json(self, renamed: dict[str, str]) -> str | None:
        """The shard index, or None for a model that is one plain file."""
        if len(self.shards) == 1 and not (self.index.model_dir / INDEX_FILE).exists():
            return None
        weight_map = {name: renamed.get(shard, shard) for name, shard in self.index.weight_map.items()}
        metadata = {**self.index._index_meta, "lwsp_exported_ckpt": self.label}
        return json.dumps({"metadata": metadata, "weight_map": weight_map}, indent=2)

    def write_to(self, dst: Path, *, standalone: bool) -> None:
        for name, path in self.other_files():
            (dst / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst / name)
        renamed: dict[str, str] = {}
        for shard in sorted(self.shards):
            source = self.index.model_dir / shard
            if self.is_edited(shard):
                # The first edited shard gets a telling name, so it stands out among the links.
                if not standalone and not renamed and len(self.shards) > 1 and EDITS_FILE not in self.shards:
                    renamed[shard] = EDITS_FILE
                self.write_shard(shard, dst / renamed.get(shard, shard))
            elif standalone:
                shutil.copy2(source, dst / shard)
            else:
                (dst / shard).symlink_to(source)
        if (text := self.index_json(renamed)) is not None:
            (dst / INDEX_FILE).write_text(text)


def export_to_dir(
    index: BaseModelIndex,
    entries: dict[str, DeltaEntry],
    out_dir: str | Path,
    *,
    label: str,
    standalone: bool = False,
    protected: Path,
) -> Path:
    """Write a version to `out_dir`, replacing an earlier export only once the new one is complete.

    Unedited shards are links to the base model, unless `standalone` asks for real copies.
    """
    dst = Path(out_dir).resolve()
    if Path(out_dir).is_symlink() or any(
        dst.is_relative_to(root) or root.is_relative_to(dst) for root in (index.model_dir, protected)
    ):
        raise ValueError("Choose an export directory separate from the base model and checkpoints")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".lwsp-export-") as scratch:
        stage = Path(scratch) / "model"
        stage.mkdir()
        _Export(index, entries, label).write_to(stage, standalone=standalone)
        if BaseModelIndex(stage).shapes != index.shapes:
            raise ValueError("Exported tensor names or shapes differ from the base model")
        (stage / MARKER_FILE).write_text(json.dumps(_contents(stage)))
        _publish_export(stage, dst)
    return dst


def materialize_delta_file(
    model_dir: str | Path, delta_path: str | Path, out_dir: str | Path, *, standalone: bool = False
) -> Path:
    """Build a full model from a downloaded delta file and a local base model."""
    path = Path(delta_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Delta file does not exist: {path}")
    index = BaseModelIndex(model_dir)
    entries = _checked_entries(index, path)
    meta = read_patch_metadata(path)
    label = f"#{meta['ckpt_id']}" if meta.get("ckpt_id") else path.name
    return export_to_dir(index, entries, out_dir, label=label, standalone=standalone, protected=path)


def materialize_repo(
    repo_dir: str | Path,
    out_dir: str | Path,
    *,
    ref: str = "current",
    model_dir: str | Path | None = None,
    standalone: bool = False,
) -> tuple[Path, int, str]:
    """Build a full model from any version in a downloaded session. Returns `(out_path, ckpt_id, model_id)`."""
    ckpts_dir, manifest = load_repo_manifest(repo_dir)
    cid = resolve_manifest_ref(manifest, ref)
    model_id = str(manifest.get("model_id", ""))
    if model_dir is None and not model_id:
        raise ValueError("Repo manifest has no model_id; pass --model explicitly")
    index = BaseModelIndex(resolve_model_dir(model_dir or model_id))
    file = manifest["checkpoints"][str(cid)].get("file")
    entries: dict[str, DeltaEntry] = {}
    if cid != 0 and file:
        if not (ckpts_dir / file).is_file():
            raise FileNotFoundError(f"Checkpoint file missing from repo: {ckpts_dir / file}")
        entries = _checked_entries(index, ckpts_dir / file)
    out = export_to_dir(index, entries, out_dir, label=f"#{cid}", standalone=standalone, protected=ckpts_dir)
    return out, cid, model_id


def _checked_entries(index: BaseModelIndex, path: Path) -> dict[str, DeltaEntry]:
    verify_base_model(index, path, warn_if_unknown=True)
    entries = decode_patch_file(path)
    validate_entries(index, entries)
    return entries


def stream_model_tar(
    index: BaseModelIndex, entries: dict[str, DeltaEntry], *, label: str, chunk_bytes: int = 1 << 20
) -> Iterator[bytes]:
    """A standalone export as a `.tar`. Holds at most one edited shard at a time, and copies the rest from disk."""
    export = _Export(index, entries, label)

    def files() -> Iterator[tuple[str, Path | bytes]]:
        yield from export.other_files()
        for shard in sorted(export.shards):
            if not export.is_edited(shard):
                yield shard, index.model_dir / shard
                continue
            with tempfile.TemporaryDirectory(prefix="lwsp-stream-") as scratch:
                export.write_shard(shard, Path(scratch) / "shard")
                yield shard, Path(scratch) / "shard"
        if (text := export.index_json({})) is not None:
            yield INDEX_FILE, text.encode()

    return stream_tar(files(), mode="w|", chunk_bytes=chunk_bytes)


class _ChunkedBuffer:
    """In-memory write sink for streaming `tarfile` output in bounded chunks."""

    def __init__(self) -> None:
        self._chunks: deque[bytes] = deque()
        self._size = 0

    def write(self, data: bytes) -> int:
        if data:
            self._chunks.append(bytes(data))
            self._size += len(data)
        return len(data)

    def drain(self) -> bytes:
        if not self._chunks:
            return b""
        out = b"".join(self._chunks)
        self._chunks.clear()
        self._size = 0
        return out

    @property
    def size(self) -> int:
        return self._size


def stream_tar(files: Iterator[tuple[str, Path | bytes]], *, mode: str, chunk_bytes: int = 1 << 20) -> Iterator[bytes]:
    """Turn `(name in the archive, path or contents)` pairs into the bytes of a tar file, a chunk at a time."""
    buf = _ChunkedBuffer()
    with tarfile.open(fileobj=buf, mode=mode) as tar:  # type: ignore[call-overload]
        for name, content in files:
            if isinstance(content, Path):
                yield from _stream_file_into_tar(tar, buf, content, name, chunk_bytes=chunk_bytes)
            else:
                info = tarfile.TarInfo(name=name)
                info.size, info.mtime, info.mode = len(content), int(time.time()), 0o644
                tar.addfile(info, io.BytesIO(content))
    if tail := buf.drain():
        yield tail


def _stream_file_into_tar(
    tar: tarfile.TarFile,
    buf: _ChunkedBuffer,
    src_path: Path,
    arcname: str,
    *,
    chunk_bytes: int,
) -> Iterator[bytes]:
    """Stream `src_path` into `tar` under `arcname`, yielding tar chunks as they accumulate."""
    st = src_path.stat()
    info = tarfile.TarInfo(name=arcname)
    info.size = st.st_size
    info.mtime = int(st.st_mtime)
    info.mode = 0o644

    # Write everything through `tar.fileobj` so `_Stream` buffering/compression stays ordered.
    header = info.tobuf(tar.format, tar.encoding, tar.errors)
    tar.fileobj.write(header)
    tar.offset += len(header)
    with src_path.open("rb") as fp:
        remaining = st.st_size
        while remaining > 0:
            data = fp.read(min(chunk_bytes, remaining))
            if not data:
                break
            tar.fileobj.write(data)
            tar.offset += len(data)
            remaining -= len(data)
            if buf.size >= chunk_bytes:
                yield buf.drain()
    pad = (-st.st_size) % tarfile.BLOCKSIZE
    if pad:
        tar.fileobj.write(b"\0" * pad)
        tar.offset += pad
    if buf.size >= chunk_bytes:
        yield buf.drain()


def _contents(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p != root / MARKER_FILE)


def _atomic_swap_dirs(stage: Path, dst: Path) -> bool:
    """Attempt an atomic directory exchange via OS syscall.

    Returns True if swapped atomically, or False when the platform/filesystem
    does not support directory exchange (e.g., gVisor / FUSE returning EINVAL/ENOSYS/ENOTSUP).
    Raises OSError on unexpected filesystem errors.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        fn = libc.renamex_np
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        result = fn(os.fsencode(stage), os.fsencode(dst), 2)  # RENAME_SWAP
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        fn = libc.renameat2
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        result = fn(-100, os.fsencode(stage), -100, os.fsencode(dst), 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        return False
    if result == 0:
        return True
    code = ctypes.get_errno()
    unsupported = {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}
    if hasattr(errno, "ENOTSUP"):
        unsupported.add(errno.ENOTSUP)
    if code in unsupported:
        return False
    raise OSError(code, os.strerror(code), str(dst))


def _publish_export(stage: Path, dst: Path) -> None:
    """Prefer atomic exchange. On unsupported filesystems, preserve a recoverable backup."""
    if dst.exists() and not dst.is_dir():
        raise ValueError(f"Refusing to replace non-directory path {dst}. Choose an empty directory.")
    if not dst.exists() or not any(dst.iterdir()):
        stage.replace(dst)
        return
    marker = dst / MARKER_FILE
    try:
        recorded = json.loads(marker.read_text()) if marker.is_file() else None
    except (OSError, ValueError):
        recorded = None
    if recorded != _contents(dst):
        raise ValueError(f"Refusing to replace unmanaged files in {dst}. Choose an empty directory.")

    # os.replace cannot replace a non-empty directory. Prefer an atomic exchange
    # syscall; fall back to a rollback-safe same-filesystem swap on FUSE/gVisor.
    if _atomic_swap_dirs(stage, dst):
        return
    # Keep the backup outside the staging directory's automatic cleanup.
    backup = dst.parent / f".lwsp-previous-{uuid.uuid4().hex}"
    dst.replace(backup)
    try:
        stage.replace(dst)
    except BaseException as failure:
        try:
            if dst.exists() or dst.is_symlink():
                raise FileExistsError(f"Destination was recreated: {dst}")
            backup.replace(dst)
        except OSError as rollback_error:
            failure.add_note(f"Could not restore {dst}: {rollback_error}. Previous export retained at {backup}")
        raise
    shutil.rmtree(backup)
