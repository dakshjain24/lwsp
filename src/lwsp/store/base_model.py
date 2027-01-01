"""The original model on disk: reading its tensors, and checking that a saved edit belongs to it."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import warnings
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from lwsp.errors import InvalidEditError
from lwsp.store import fp8
from lwsp.store.format import read_patch_metadata

_DEFAULT_MAX_CACHE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB cap
_FALLBACK_CACHE_BYTES = 512 * 1024 * 1024  # 512 MiB if psutil unavailable


def _default_base_cache_bytes() -> int:
    raw = os.environ.get("LWSP_BASE_CACHE_MB")
    if raw is not None and raw.strip():
        try:
            mb = float(raw.strip())
            return max(0, int(mb * 1024 * 1024))
        except ValueError:
            pass
    try:
        import psutil

        avail = int(psutil.virtual_memory().available)
        return min(_DEFAULT_MAX_CACHE_BYTES, max(0, int(avail * 0.10)))
    except Exception:
        return _FALLBACK_CACHE_BYTES


def is_float(dt: torch.dtype) -> bool:
    return dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def resolve_model_dir(source: str | Path) -> Path:
    """A model or adapter's folder: a local path, or its downloaded copy from the Hugging Face Hub."""
    path = Path(source).expanduser()
    if path.is_dir():
        return path.resolve()
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(str(source), local_files_only=True)).resolve()
    except Exception:
        return Path(snapshot_download(str(source))).resolve()


def chunks(n: int, size: int = 1 << 24) -> Iterator[slice]:
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def sum_sq(t: torch.Tensor) -> float:
    """Sum of squares in FP64; FP32 sums drift by a fraction of a percent on large layers."""
    return float(torch.linalg.vector_norm(t, dtype=torch.float64)) ** 2


def norm(t: torch.Tensor) -> float:
    flat = t.reshape(-1)
    return sum(sum_sq(flat[part].to(torch.float32)) for part in chunks(flat.numel())) ** 0.5


class BaseModelMismatchError(InvalidEditError):
    """A saved delta was made from different base weights than the ones it is being applied to."""


def _tensor_sha256(t: torch.Tensor) -> str:
    """Fingerprint a tensor's dtype, shape, and exact raw bytes."""
    h = hashlib.sha256(f"{t.dtype}:{list(t.shape)}:".encode())
    if t.numel():
        h.update(t.contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


class BaseModelIndex:
    """Read-only mmap index over a local Hugging Face safetensors directory with bounded LRU tensor cache."""

    def __init__(self, model_dir: str | Path, *, cache_max_bytes: int | None = None):
        self.model_dir = Path(model_dir).resolve()
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory does not exist: {self.model_dir}")
        self.weight_map: dict[str, str] = {}
        self.shapes: dict[str, list[int]] = {}
        self.dtypes: dict[str, torch.dtype] = {}
        self._index_meta: dict[str, Any] = {}
        self.cache_max_bytes: int = (
            _default_base_cache_bytes() if cache_max_bytes is None else max(0, int(cache_max_bytes))
        )
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._cache_bytes: int = 0
        self._cache_lock = threading.Lock()
        self._sha256: dict[str, str] = {}
        self._norms: dict[str, float] = {}
        self._quantization = self._read_quantization()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self._scan()
        from lwsp.store.codecs import ParameterIndex

        self.parameters = ParameterIndex(self)

    def _scan(self) -> None:
        idx_file = self.model_dir / "model.safetensors.index.json"
        if idx_file.exists():
            data = json.loads(idx_file.read_text())
            self._index_meta = data.get("metadata", {})
            self.weight_map = dict(data["weight_map"])
            shards = sorted(set(self.weight_map.values()))
        else:
            single = self.model_dir / "model.safetensors"
            if not single.exists():
                st_files = sorted(p.name for p in self.model_dir.glob("*.safetensors"))
                if not st_files:
                    raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
                shards = st_files
            else:
                shards = ["model.safetensors"]
            for shard in shards:
                with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        self.weight_map[k] = shard

        # Inspect headers only (zero tensor data copied)
        for shard in shards:
            with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    sl = f.get_slice(k)
                    self.shapes[k] = list(sl.get_shape())
                    # dtype string from safetensors header via tiny slice or dtype attr
                    dt_str = sl.get_dtype()
                    self.dtypes[k] = _safetensors_dtype_to_torch(dt_str)

    def _read_quantization(self) -> dict[str, Any]:
        try:
            config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
            found = config.get("quantization_config")
        except (OSError, ValueError, AttributeError):
            return {}
        return found if isinstance(found, dict) else {}

    def _dtype(self, name: str) -> torch.dtype:
        return self.dtypes[name] if name in self.dtypes else self.get_tensor(name).dtype

    def fp8_scale(self, name: str) -> str | None:
        """Name of the per-block scale tensor when `name` is an FP8 weight we can edit in real units."""
        scale = f"{name}_scale_inv"
        if scale not in self.weight_map or name not in self.weight_map:
            return None
        if self._dtype(name) != torch.float8_e4m3fn or not is_float(self._dtype(scale)):
            return None
        return scale if self.fp8_block(name) else None

    def fp8_block(self, name: str) -> tuple[int, int] | None:
        scale = f"{name}_scale_inv"
        shape = self.shapes.get(name) or list(self.get_tensor(name).shape)
        scale_shape = self.shapes.get(scale) or list(self.get_tensor(scale).shape)
        if len(shape) != 2 or len(scale_shape) != 2 or 0 in scale_shape:
            return None
        configured = self._quantization.get("weight_block_size")
        candidates = (
            [(configured[0], configured[1])]
            if isinstance(configured, list)
            and len(configured) == 2
            and all(isinstance(x, int) and not isinstance(x, bool) for x in configured)
            else []
        )
        # Without a configured size, only trust an exact division.
        if shape[0] % scale_shape[0] == 0 and shape[1] % scale_shape[1] == 0:
            candidates.append((shape[0] // scale_shape[0], shape[1] // scale_shape[1]))
        return next((b for b in candidates if fp8.valid_block(shape, scale_shape, b)), None)

    def tensor_norm(self, name: str, real: torch.Tensor) -> float:
        """Frobenius norm of a base tensor's real weights (computed once per index)."""
        with self._cache_lock:
            cached = self._norms.get(name)
        if cached is None:
            val = norm(real)
            with self._cache_lock:
                cached = self._norms.setdefault(name, val)
        return cached

    def has_param(self, name: str) -> bool:
        return name in self.weight_map

    @property
    def revision(self) -> str:
        """Hugging Face commit when loaded from the hub cache (`.../snapshots/<commit>`), else empty."""
        parent, name = self.model_dir.parent.name, self.model_dir.name
        return name if parent == "snapshots" else ""

    def tensor_sha256(self, name: str) -> str:
        """Fingerprint one base tensor's dtype, shape and exact bytes (computed once per index)."""
        with self._cache_lock:
            cached = self._sha256.get(name)
        if cached is None:
            digest = _tensor_sha256(self.get_tensor(name))
            with self._cache_lock:
                cached = self._sha256.setdefault(name, digest)
        return cached

    def served_bytes(self) -> int:
        """About how much memory the engine's copy of the weights takes. 32-bit weights are served in 16 bits."""
        return sum(math.prod(shape) * min(self.dtypes[n].itemsize, 2) for n, shape in self.shapes.items() if n in self.dtypes)

    @property
    def cache_bytes(self) -> int:
        with self._cache_lock:
            return self._cache_bytes

    def clear_cache(self) -> int:
        """Evict all cached base tensors and return the number of bytes freed."""
        with self._cache_lock:
            freed = self._cache_bytes
            self._cache.clear()
            self._cache_bytes = 0
            return freed

    def get_tensor(self, name: str) -> torch.Tensor:
        if name not in self.weight_map:
            raise KeyError(f"Unknown model parameter: {name!r}")
        if self.cache_max_bytes > 0:
            with self._cache_lock:
                cached = self._cache.get(name)
                if cached is not None:
                    self._cache.move_to_end(name)
                    self.cache_hits += 1
                    return cached

        shard = self.weight_map[name]
        with safe_open(str(self.model_dir / shard), framework="pt", device="cpu") as f:
            tensor = f.get_tensor(name)

        nbytes = tensor.numel() * tensor.element_size()
        with self._cache_lock:
            self.cache_misses += 1
            if 0 < nbytes <= self.cache_max_bytes:
                prev = self._cache.pop(name, None)
                if prev is not None:
                    self._cache_bytes -= prev.numel() * prev.element_size()
                while self._cache and self._cache_bytes + nbytes > self.cache_max_bytes:
                    _, evicted = self._cache.popitem(last=False)
                    self._cache_bytes -= evicted.numel() * evicted.element_size()
                self._cache[name] = tensor
                self._cache_bytes += nbytes
        return tensor


def _safetensors_dtype_to_torch(dt_str: str) -> torch.dtype:
    mapping: dict[str, torch.dtype] = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    if hasattr(torch, "float8_e4m3fn"):
        mapping["F8_E4M3"] = torch.float8_e4m3fn
    if hasattr(torch, "float8_e5m2"):
        mapping["F8_E5M2"] = torch.float8_e5m2
    if dt_str not in mapping:
        raise ValueError(
            f"Unsupported safetensors dtype: {dt_str}. This model is probably quantized in a format "
            "lwsp cannot edit; use its bf16 version."
        )
    return mapping[dt_str]


class LazyIndex(BaseModelIndex):
    """Finds tensors through the shard index alone, for reading one without opening every shard."""

    def _scan(self) -> None:
        idx_file = self.model_dir / "model.safetensors.index.json"
        if idx_file.exists():
            self.weight_map = dict(json.loads(idx_file.read_text()).get("weight_map", {}))
        else:
            super()._scan()


def verify_base_model(
    index: BaseModelIndex, delta_path: str | Path, *, names: Iterable[str] | None = None, warn_if_unknown: bool = False
) -> bool:
    """Refuse a saved edit that was made from other weights than the ones in `index`.

    Checks the tensors the edit changes, or only those in `names`. Returns whether there was anything to check:
    edits fresh from the SDK carry no fingerprints and pass. Set `warn_if_unknown` for files from elsewhere.
    """
    meta = read_patch_metadata(delta_path)
    file = Path(delta_path).name
    if "base_sha256" not in meta:
        if warn_if_unknown and meta.get("ckpt_id"):
            warnings.warn(
                f"{file} was saved without base model fingerprints, so lwsp cannot "
                f"check that it was made from these exact weights (base_model={meta.get('base_model')!r}).",
                stacklevel=2,
            )
        return False
    try:
        expected = json.loads(meta["base_sha256"])
    except ValueError as exc:
        raise BaseModelMismatchError(f"{file} has malformed base_sha256 metadata") from exc
    if not isinstance(expected, dict) or not all(isinstance(v, str) for v in expected.values()):
        raise BaseModelMismatchError(f"{file} has invalid base_sha256 metadata (expected JSON object)")
    checkpoint = f"Checkpoint #{meta.get('ckpt_id', '?')}"
    if not expected:
        with safe_open(str(delta_path), framework="pt", device="cpu") as f:
            if list(f.keys()):
                raise BaseModelMismatchError(f"{checkpoint} has empty base_sha256 metadata.")
        return False
    for name in expected if names is None else expected.keys() & set(names):
        if index.has_param(name) and index.tensor_sha256(name) == expected[name]:
            continue
        made_from = meta.get("base_model") or "unknown"
        if meta.get("base_revision"):
            made_from += f" @ {meta['base_revision']}"
        raise BaseModelMismatchError(
            f"{checkpoint} is incompatible with the base model: {name!r} differs from "
            f"the weights it was made from. Made from: {made_from}. Loaded: {index.model_dir}. "
            "Use the same model, revision and dtype."
        )
    return True
