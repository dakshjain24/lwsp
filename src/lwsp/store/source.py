"""Working out what `--with` and `import_checkpoint` point at. Runs on the launching computer, so it must not need PyTorch."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from lwsp.store.manifest import validate_tag_name


def parse_with_spec(spec: str) -> tuple[str, str]:
    """Parse a `--with [TAG=]SOURCE` CLI specification into `(tag, source)`."""
    raw = spec.strip()
    if not raw:
        raise ValueError("--with specification cannot be empty")
    if "=" in raw and not Path(raw).expanduser().exists():
        tag_part, src_part = raw.split("=", 1)
        tag = validate_tag_name(tag_part)
        src = src_part.strip()
        if not src:
            raise ValueError(f"Missing source path or repo in --with {spec!r}")
        return tag, src
    return "trained", raw


def _looks_like_hf_repo_id(s: str) -> bool:
    if not s or s.startswith((".", "/", "~")) or s.endswith((".safetensors", ".bin", ".pt", ".tar", ".gz")):
        return False
    parts = s.split("/")
    return len(parts) == 2 and all(bool(p) and not p.startswith(".") for p in parts)


def classify_checkpoint_source(source: str | Path) -> Literal["delta", "lora", "hf_model", "hf_hub"]:
    """Classify an external checkpoint source for `--with` / `import_checkpoint`."""
    raw = str(source).strip()
    if not raw:
        raise ValueError("Checkpoint source cannot be empty")
    p = Path(raw).expanduser()
    if p.exists():
        if p.is_file():
            if p.suffix == ".safetensors":
                return "delta"
            raise ValueError(f"Unsupported checkpoint file {p}: expected a .safetensors delta file")
        if p.is_dir():
            if (p / "adapter_config.json").is_file():
                return "lora"
            if (p / "config.json").is_file() or any(p.glob("*.safetensors")):
                return "hf_model"
            raise ValueError(
                f"Directory {p} is neither a PEFT LoRA (missing adapter_config.json) "
                "nor a Hugging Face model directory (missing config.json / .safetensors)"
            )
        raise ValueError(f"Unsupported checkpoint source: {p}")
    if _looks_like_hf_repo_id(raw):
        return "hf_hub"
    raise FileNotFoundError(f"Checkpoint source does not exist: {source}")
