"""Starts the inference engine and the control plane, next to the GPU."""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path
from typing import Any

import uvicorn

from lwsp.agents_md import write_agents_md
from lwsp.compute.session import server_key_path, write_server_key
from lwsp.inference import create_engine
from lwsp.inference.base import detect_quantization_config, extract_tp_size_arg
from lwsp.plugins import Server, load_plugins
from lwsp.server.app import create_app
from lwsp.server.gpu_guard import GPUGuard
from lwsp.server.state import ControlPlaneState
from lwsp.settings import ServerConfig
from lwsp.store.base_model import resolve_model_dir
from lwsp.store.store import DeltaStore
from lwsp.types import short_context_warning


def _resolve_tp_size(engine: str, explicit_tp_size: int | None, extra_args: list[str]) -> int:
    if explicit_tp_size is not None:
        return explicit_tp_size
    parsed = extract_tp_size_arg(extra_args)
    if parsed is not None:
        return parsed
    if engine in ("vllm", "sglang"):
        try:
            import torch

            if torch.cuda.is_available():
                return max(1, int(torch.cuda.device_count()))
        except Exception:
            pass
    return 1


def _default_mem_fraction(engine: str, model_dir: str, tp_size: int) -> float:
    """Share of each GPU to reserve. SGLang uses about 2 GB beyond its share, so on a small GPU 0.8 leaves
    too little room to hand over a large tensor such as the word table."""
    if engine == "sglang":
        gpus = GPUGuard().snapshot().devices
        smallest_mb = min((g.total_mb for g in gpus), default=0.0)
        weights_mb = sum(f.stat().st_size for f in Path(model_dir).glob("*.safetensors")) / 1024**2 / tp_size
        # A model that fills more than half the GPU needs the usual share to leave room for requests
        if 0 < smallest_mb <= 24 * 1024 + 512 and weights_mb <= smallest_mb / 2:
            return 0.7
    return 0.8


def run_server(config: ServerConfig, *, api_key: str | None = None) -> None:
    inference = config.inference
    engine_name, model, port = inference.engine, config.model, config.port
    active_plugins = load_plugins(config.plugin_settings)
    api_key = (api_key or os.environ.get("LWSP_API_KEY") or "").strip() or None
    if config.require_api_key and api_key is None:
        raise ValueError("Refusing to start the control plane without an API key.")

    model_dir = str(resolve_model_dir(model))
    work = Path(config.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    store = DeltaStore(model_dir, work / ".lwsp" / "ckpts", model_id=model)
    engine_args = list(inference.engine_args)
    tp_size = _resolve_tp_size(engine_name, inference.tp_size, engine_args)
    # Match the public ID used by status() and the generated AGENTS.md.
    if engine_name != "mock" and model != model_dir and not any(
        arg.split("=", 1)[0].replace("_", "-") == "--served-model-name" for arg in engine_args
    ):
        engine_args += ["--served-model-name", model]
    mem_fraction = inference.mem_fraction
    engine = create_engine(
        engine_name,
        model_dir,
        host="127.0.0.1",
        port=config.engine_port,
        dtype=inference.dtype,
        context_length=inference.context_length,
        mem_fraction=_default_mem_fraction(engine_name, model_dir, tp_size) if mem_fraction is None else mem_fraction,
        tp_size=tp_size,
        lora_slots=inference.lora_slots,
        lora_rank=inference.lora_rank,
        extra_args=engine_args,
    )
    state = ControlPlaneState(
        store=store, engine=engine, work_dir=work, public_base_url=f"http://127.0.0.1:{port}", max_loss=inference.max_loss
    )

    qcfg = detect_quantization_config(model_dir) if engine_name == "vllm" else None
    qmethod = str((qcfg or {}).get("quant_method", "quantized"))
    if qcfg is not None and qmethod != "fp8":
        warn_msg = (
            f"Model {model!r} uses {qmethod!r} quantization with engine='vllm'. "
            "Live weight swaps on vLLM are only tested for bf16 and FP8 models; check that your first "
            "edit changes the output, or use a bf16 or FP8 version."
        )
        print(f"[lwsp] WARNING: {warn_msg}", file=sys.stderr, flush=True)
        state.emit("warning", warn_msg, {"quant_method": qmethod, "engine": engine_name})

    print(f"[lwsp] Starting {engine_name} on {model} ({model_dir})...", flush=True)
    def _shutdown(*_args):
        sys.exit(0)

    previous = signal.signal(signal.SIGTERM, _shutdown)
    wrote_server_key = False
    try:
        t_ready = engine.start()

        def push(updates: list[tuple[str, Any]]) -> None:
            if updates:
                names = [k for k, _ in updates]
                extra = engine.companions(names, store.base_index)
                active = store.checkpoints[store.active_id]
                state.deployment.plan_updates(active.touched_tensors, names, extra).require_live_swap()
                if extra:
                    updates = updates + store.active_weights(extra)
                engine.push_weights(state.deployment.runtime_weights(updates))

        if store.active_id:
            push(store.active_weights())
        state.reconcile_deployment()
        imports = config.imports
        for tag, source in imports.checkpoints:
            rec = store.import_checkpoint(source, tag=tag, rank=imports.rank, atol=imports.atol, max_loss=imports.max_loss)
            print(f"[lwsp] Imported {source} -> {rec.ref} (tag={tag})", flush=True)
            for message in filter(None, [*rec.warnings, rec.rounding_warning]):
                print(f"[lwsp] WARNING: {message}", file=sys.stderr, flush=True)
                state.emit("warning", f"{rec.ref}: {message}", {"ckpt_id": rec.id})
        if imports.checkpoints:
            push(store.set_live(imports.checkpoints[-1][0])[1])  # the last one named is the one served
        state.record_awake_vram()
        limit = f", context length {engine.context_limit:,} tokens" if engine.context_limit else ""
        state.emit(
            "ready",
            f"{engine_name} ready on {model} in {t_ready:.1f}s{limit}",
            {"startup_s": round(t_ready, 2), "context_length": engine.context_limit},
        )
        print(f"[lwsp] Engine ready in {t_ready:.1f}s{limit}. Control Plane listening on :{port}", flush=True)
        # A length the user chose is deliberate, so only an automatic one gets a warning.
        if inference.context_length is None and (short := short_context_warning(engine.context_limit)):
            print(f"[lwsp] WARNING: {short}", file=sys.stderr, flush=True)
            state.emit("warning", short, {"context_length": engine.context_limit})
        server = Server(model_id=model, port=port, work_dir=work, context_limit=engine.context_limit)
        guides = "".join(plugin.setup(server) for plugin in active_plugins)
        mounted_tags = [t for t in store.tags if t != "base"]
        write_agents_md(
            work_dir=work,
            model_id=model,
            engine=engine_name,
            port=port,
            mounted_tags=mounted_tags,
            lora_slots=inference.lora_slots,
            lora_rank=inference.lora_rank,
            extra=guides,
        )
        write_server_key(port, api_key)
        wrote_server_key = api_key is not None
        if api_key is None and config.host not in ("127.0.0.1", "localhost", "::1"):
            print(
                f"[lwsp] WARNING: listening on {config.host} without an API key. Anyone who can reach port {port} "
                "can use and change this model. Set LWSP_API_KEY or --api-key.",
                file=sys.stderr,
                flush=True,
            )
        app = create_app(state, api_key=api_key)
        uvicorn.run(app, host=config.host, port=port, log_level="warning")
    finally:
        if wrote_server_key and api_key is not None:
            try:
                key_file = server_key_path(port)
                if key_file.read_text().strip() == api_key:
                    key_file.unlink(missing_ok=True)
            except OSError:
                pass
        signal.signal(signal.SIGTERM, previous)
        engine.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Started by `lwsp up` on the machine. To run a server yourself, use `lwsp serve`.")
    parser.add_argument("--config", required=True, type=ServerConfig.model_validate_json, help="ServerConfig as JSON")
    run_server(parser.parse_args().config)


if __name__ == "__main__":
    main()
