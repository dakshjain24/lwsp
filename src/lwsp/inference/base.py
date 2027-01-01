"""What every inference engine can do, and how to run one as a separate process."""

from __future__ import annotations

import abc
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import torch

if TYPE_CHECKING:
    from lwsp.store.base_model import BaseModelIndex
    from lwsp.store.codecs import ParameterSpec


class WeightsNotSentError(RuntimeError):
    """An update failed before the engine was given any weights, so the live model is unchanged."""


@contextmanager
def preparing_weights(first: bool) -> Iterator[None]:
    """Wrap the work done before a batch is sent. Only a failure in the first batch leaves the model unchanged."""
    try:
        yield
    except Exception as exc:
        if not first:
            raise
        hint = ""
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            hint = "Not enough free GPU memory to hand over the edit. Free some, or restart with a lower --mem-fraction. "
        raise WeightsNotSentError(f"{hint}{exc}") from exc


def detect_quantization_config(model_dir: str | Path) -> dict[str, Any] | None:
    """Return `quantization_config` from `<model_dir>/config.json` if present, else None."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    qcfg = cfg.get("quantization_config")
    return qcfg if isinstance(qcfg, dict) and qcfg else None


_TP_FLAGS = {"--tensor-parallel-size", "--tp-size", "--tp", "-tp"}


def extract_tp_size_arg(extra_args: list[str]) -> int | None:
    """Parse an explicit tensor-parallel size from engine CLI args if present."""
    for idx, arg in enumerate(extra_args):
        flag, sep, inline_val = arg.partition("=")
        norm = flag.replace("_", "-")
        if norm not in _TP_FLAGS:
            continue
        raw = inline_val if sep else (extra_args[idx + 1] if idx + 1 < len(extra_args) else None)
        if raw is not None:
            try:
                val = int(raw)
                if val >= 1:
                    return val
            except ValueError:
                pass
    return None


def wait_for_http_health(
    base_url: str,
    *,
    timeout_s: float = 360.0,
    proc: subprocess.Popen | None = None,
) -> float:
    """Poll `{base_url}/health` until HTTP 200 or early subprocess exit."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    last_err: Exception | None = None
    with httpx.Client(timeout=3.0) as client:
        while time.perf_counter() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"Inference server exited early with code {proc.returncode}")
            try:
                r = client.get(f"{base_url}/health")
                if r.status_code == 200:
                    return time.perf_counter() - t0
            except Exception as exc:
                last_err = exc
            time.sleep(0.5)
    raise TimeoutError(f"Inference server at {base_url} not healthy after {timeout_s}s ({last_err})")


class InferenceEngine(abc.ABC):
    """An engine whose weights can be replaced while it runs."""

    name: str = "base"

    def __init__(
        self,
        model_path: str,
        *,
        host: str = "127.0.0.1",
        port: int = 30000,
        dtype: str = "auto",
        context_length: int | None = None,
        mem_fraction: float = 0.80,
        tp_size: int = 1,
        lora_slots: int = 0,
        lora_rank: int = 16,
        extra_args: list[str] | None = None,
    ):
        if tp_size < 1:
            raise ValueError(f"tp_size must be >= 1, got {tp_size}")
        self.model_path = model_path
        self.host = host
        self.port = port
        self.dtype = dtype
        self.context_length = context_length  # what was asked for; None = as long as fits
        self.context_limit = context_length  # what the engine accepts, known once it has started
        self.mem_fraction = mem_fraction
        self.tp_size = int(tp_size)
        self.lora_slots = lora_slots  # how many LoRAs can be served next to the live version
        self.lora_rank = lora_rank
        self.extra_args = list(extra_args or [])
        self.is_asleep: bool = False

    def _read_context_limit(self, path: str, pick: Callable[[Any], int]) -> int | None:
        """Ask a started engine how long a request can be. Never fails startup: it is only reported."""
        try:
            r = httpx.get(f"{self.base_url}{path}", timeout=30.0)
            r.raise_for_status()
            return int(pick(r.json()))
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            return self.context_length

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def pid(self) -> int | None:
        return None

    @abc.abstractmethod
    def start(self) -> float:
        """Start the inference server and return startup duration in seconds."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Terminate the inference server cleanly."""

    def companions(self, names: list[str], index: BaseModelIndex) -> list[str]:
        """Other tensors the engine needs in the same push as `names` (none by default)."""
        return []

    def runtime_dtype(self, spec: ParameterSpec) -> torch.dtype | None:
        """Return the unpacked floating dtype expected for this weight, or None for native components."""
        return None

    def swap_capabilities(self):
        """Encoding kinds this engine can swap while live (defaults to native floats and block FP8)."""
        from lwsp.inference.deployment import SwapCapabilities

        return SwapCapabilities()

    def swap_groups(
        self, names: list[str], index: BaseModelIndex
    ) -> list[list[str]]:
        """Atomic tensor groups for one push; keeps multi-tensor encodings together."""
        from lwsp.store.codecs import group_names

        available = set(names)
        groups: list[list[str]] = []
        done: set[str] = set()
        for name in names:
            if name in done:
                continue
            group = [n for n in group_names(index, name) if n in available and n not in done]
            if name not in group:
                group.append(name)
            done.update(group)
            groups.append(group)
        return groups

    @abc.abstractmethod
    def push_weights(
        self,
        named_cpu_tensors: list[tuple[str, torch.Tensor]],
        *,
        chunk_size: int = 4,
    ) -> dict[str, Any]:
        """Push updated tensors into live GPU VRAM and flush KV/prefix caches."""

    @abc.abstractmethod
    def load_lora(self, name: str, path: Path) -> None:
        """Serve the PEFT adapter in `path` as `name`, next to the live weights."""

    @abc.abstractmethod
    def unload_lora(self, name: str) -> None:
        """Stop serving the LoRA called `name`."""

    def lora_model(self, name: str) -> str:
        """What an OpenAI request must put in `model` to be answered by this LoRA."""
        return name

    @abc.abstractmethod
    def flush_cache(self) -> dict[str, Any]:
        """Invalidate KV / Radix / prefix cache."""

    @abc.abstractmethod
    def sleep(self) -> float:
        """Offload weights & KV cache from GPU VRAM; return elapsed seconds."""

    @abc.abstractmethod
    def wake(self) -> float:
        """Restore weights & KV cache onto GPU VRAM; return elapsed seconds."""

    @abc.abstractmethod
    def health(self) -> bool:
        """Return True if the server process is responsive."""


class SubprocessEngine(InferenceEngine):
    """An engine that runs as its own server process."""

    def __init__(self, model_path: str, *, python_bin: str | None = None, log_path: str | Path | None = None, **kwargs: Any):
        super().__init__(model_path, **kwargs)
        self.python_bin = python_bin or sys.executable
        self.log_path = Path(log_path or f"/tmp/lwsp_{self.name}.log")
        self._proc: subprocess.Popen | None = None
        self._log_fp: Any = None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    def _launch(self, cmd: list[str], env: dict[str, str]) -> float:
        """Start the process and wait until it answers. Returns the seconds it took."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fp = open(self.log_path, "w")
        self._proc = subprocess.Popen(
            cmd, env=env, stdout=self._log_fp, stderr=subprocess.STDOUT, start_new_session=True
        )
        seconds = wait_for_http_health(self.base_url, timeout_s=360.0, proc=self._proc)
        self.is_asleep = False
        return seconds

    def stop(self) -> None:
        if self._proc is not None:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
                self._proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            self._proc = None
        if self._log_fp is not None:
            self._log_fp.close()
            self._log_fp = None

    def health(self) -> bool:
        if self._proc is not None and self._proc.poll() is not None:
            return False
        try:
            return httpx.get(f"{self.base_url}/health", timeout=3.0).status_code == 200
        except Exception:
            return False
