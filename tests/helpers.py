"""Shared by the tests: a tiny model, a server on the mock engine, and settings."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import uvicorn
from safetensors.torch import save_file

from lwsp.compute import Session
from lwsp.inference import MockEngine
from lwsp.server import runner
from lwsp.server.app import create_app
from lwsp.server.gpu_guard import GPUGuard
from lwsp.server.state import ControlPlaneState
from lwsp.settings import GROUPS, LaunchConfig, ServerConfig, options
from lwsp.store.store import DeltaStore

_GROUP = {option.name: option.group for option in options()}


def launch_config(model: str = "demo", **settings) -> LaunchConfig:
    """A launch from flat settings: `launch_config(engine="vllm", gpu="L4")`."""
    data = {"compute": {}, "inference": {}}
    for name, value in settings.items():
        group = _GROUP.get(name, "")
        (data[group] if group in GROUPS and group else data)[name] = value
    return LaunchConfig(model=model, **data)


def run_server(model: str, work_dir: Path, *, api_key: str | None = None, **settings) -> None:
    """The server from flat settings, as `lwsp serve` starts it."""
    inference = {name: settings.pop(name) for name in list(settings) if _GROUP.get(name) == "inference"}
    runner.run_server(ServerConfig(model=model, work_dir=str(work_dir), inference=inference, **settings), api_key=api_key)


def session(name: str = "s", **fields) -> Session:
    defaults = {"provider": "modal", "machine_id": "sb-1", "model": "demo", "engine": "vllm", "url": "https://s.example"}
    return Session(name=name, **(defaults | fields))


@contextmanager
def running(state: ControlPlaneState) -> Iterator[str]:
    """A real server for `state`. Gives its address."""
    server = uvicorn.Server(uvicorn.Config(create_app(state), host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            time.sleep(0.01)
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


# Saving and serving are separate calls. Most tests want both, so these do one after the other.


def store_edit(store, **kwargs):
    rec = store.edit(**kwargs)
    return rec, store.set_live(rec.id)[1]


async def state_edit(state, **kwargs):
    rec = await state.edit(**kwargs)
    await state.serve(live=rec.ref)
    return rec


def sdk_edit(client, *args, **kwargs):
    rec = client.edit(*args, **kwargs)
    client.serve(rec.ref)
    return rec


def make_model(model_dir: Path) -> dict[str, torch.Tensor]:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    w_lm = torch.randn((64, 16), dtype=torch.bfloat16)
    w_mlp = torch.randn((16, 32), dtype=torch.bfloat16)
    w_norm = torch.ones((16,), dtype=torch.bfloat16)
    w_fp8 = torch.randn((16, 32), dtype=torch.float32).to(torch.float8_e4m3fn)
    w_scale = torch.ones((1, 1), dtype=torch.float32) * 0.5

    save_file({"lm_head.weight": w_lm, "model.norm.weight": w_norm}, str(model_dir / "model-00001-of-00002.safetensors"))
    save_file(
        {
            "model.layers.0.mlp.down_proj.weight": w_mlp,
            "model.layers.1.mlp.down_proj.weight": w_fp8,
            "model.layers.1.mlp.down_proj.weight_scale_inv": w_scale,
        },
        str(model_dir / "model-00002-of-00002.safetensors"),
    )
    index = {
        "metadata": {"total_size": 1000},
        "weight_map": {
            "lm_head.weight": "model-00001-of-00002.safetensors",
            "model.norm.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors",
            "model.layers.1.mlp.down_proj.weight": "model-00002-of-00002.safetensors",
            "model.layers.1.mlp.down_proj.weight_scale_inv": "model-00002-of-00002.safetensors",
        },
    }
    (model_dir / "model.safetensors.index.json").write_text(json.dumps(index))
    (model_dir / "config.json").write_text(json.dumps({"model_type": "fake"}))
    return {
        "lm_head.weight": w_lm,
        "model.norm.weight": w_norm,
        "model.layers.0.mlp.down_proj.weight": w_mlp,
        "model.layers.1.mlp.down_proj.weight": w_fp8,
        "model.layers.1.mlp.down_proj.weight_scale_inv": w_scale,
    }


def make_state(tmp_path: Path, gpu_guard: GPUGuard | None = None) -> tuple[ControlPlaneState, dict[str, torch.Tensor]]:
    model_dir = tmp_path / "hf_model"
    base = make_model(model_dir)
    store = DeltaStore(model_dir, tmp_path / "work" / ".lwsp" / "ckpts", model_id="Qwen/Fake-8B")
    adapter = MockEngine(str(model_dir))
    adapter.start()
    state = ControlPlaneState(
        store=store,
        engine=adapter,
        work_dir=tmp_path / "work",
        gpu_guard=gpu_guard,
    )
    return state, base


def plain(output: str) -> str:
    """CLI output without colors, box lines or wrapping, which differ between a laptop and GitHub Actions."""
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", re.sub(r"[│╭╮╰╯─]", " ", output)).split())
