"""Setting up a rented machine: the image it starts from, and the script that starts the server and agent."""

from __future__ import annotations

import base64
import importlib.util
import shlex
import subprocess
import tempfile
from importlib.metadata import requires, version
from pathlib import Path

from lwsp.agent_state import SUPPORTED_RESUME_AGENTS, build_resume_agent_cmd
from lwsp.errors import LaunchError
from lwsp.settings import LaunchConfig

VENV = "/opt/lwsp-venv"
WORK_DIR = "/work"
TMUX_SESSION = "lwsp-agent"
CONTROL_LOG = "/tmp/lwsp_control_plane.log"
SEED_ARCHIVE = "/tmp/lwsp_seed.tar.gz"
_CHAT_RESTORED = "/tmp/.lwsp_resume_chat_ready"
# The engine has its own shorter limit, so this mostly bounds installing and downloading.
SETUP_TIMEOUT_S = 2700

DEFAULT_CUDA_BASE_IMAGE = "nvidia/cuda:12.8.0-devel-ubuntu24.04"

SYSTEM_PACKAGES = ("git", "curl", "tmux", "openssh-client", "build-essential", "ca-certificates", "ninja-build")

AGENT_NPM_PACKAGES: dict[str, str] = {
    "claude": "@anthropic-ai/claude-code",
    "codex": "@openai/codex",
    "opencode": "@opencode/cli",
}

AGENT_INSTALL_SCRIPTS: dict[str, str] = {
    "agy": "curl -fsSL https://antigravity.google/cli/install.sh | bash",
}


def runtime_packages() -> list[str]:
    """What lwsp needs on a GPU machine: everything but the SDKs that rent it, which only your computer uses."""
    needed = []
    for requirement in requires("lwsp") or ():
        package, _, marker = requirement.partition(";")
        if not package.startswith(("modal", "daytona")) and (not marker or "torch" in marker or "gpu" in marker):
            needed.append(package.strip())
    return needed


def engine_log(engine: str) -> str:
    return f"/tmp/lwsp_{engine}.log"


def engine_packages(engine: str) -> list[str]:
    """What to install for an engine. Exact versions, because live edits rely on engine internals: test before changing one."""
    if engine == "sglang":
        return ["sglang[all]==1.0.1", "torch-memory-saver", "flashinfer-cubin", "ninja"]
    if engine == "vllm":
        return ["vllm==0.36.0", "ninja"]
    return []


def prebaked_venv_setup_cmd(engine: str) -> str:
    """Shell command to build a cached `/opt/lwsp-venv` layer with PyTorch + inference engine."""
    pkgs = [*runtime_packages(), *engine_packages(engine)]
    pkg_args = " ".join(shlex.quote(p) for p in pkgs)
    return (
        f"UV_HTTP_TIMEOUT=300 uv venv --python 3.12 {VENV} "
        f"&& UV_HTTP_TIMEOUT=300 uv pip install --python {VENV}/bin/python {pkg_args}"
    )


def prebaked_agent_setup_cmd(agent_cmd: str) -> str | None:
    """Optional separate image layer command to pre-install a supported CLI coding agent."""
    agent = shlex.split(agent_cmd)[0]
    install_script = AGENT_INSTALL_SCRIPTS.get(agent)
    if install_script:
        q_agent = shlex.quote(agent)
        return (
            f"({install_script}) "
            f'&& if [ -x "$HOME/.local/bin/{agent}" ] && [ ! -e {VENV}/bin/{q_agent} ]; '
            f'then ln -sf "$HOME/.local/bin/{agent}" {VENV}/bin/{q_agent}; fi'
        )
    package = AGENT_NPM_PACKAGES.get(agent)
    if not package:
        return None
    return (
        f"UV_HTTP_TIMEOUT=300 uv pip install --python {VENV}/bin/python 'nodejs-wheel==24.22.1' "
        f"&& PATH={VENV}/bin:$PATH npm install --global --prefix {VENV} {shlex.quote(package)}"
    )


def require_runtime(engine: str | None = None) -> None:
    if importlib.util.find_spec("torch") is None:
        raise LaunchError("This needs PyTorch on this machine. In the lwsp folder, run: uv pip install -e '.[torch,gpu]'")
    if engine in ("vllm", "sglang") and importlib.util.find_spec(engine) is None:
        packages = " ".join(shlex.quote(p) for p in engine_packages(engine))
        raise LaunchError(
            f"{engine} isn't installed in this Python environment. Install it with: uv pip install {packages}"
        )


def source_wheel() -> tuple[str, bytes] | None:
    """When running from a source checkout: a wheel of it, with any uncommitted edits, to install instead of the release."""
    root = Path(__file__).resolve().parents[3]
    if not (root / "pyproject.toml").is_file() or not (root / "src/lwsp").is_dir():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["uv", "build", "--wheel", "--out-dir", tmp], cwd=root, check=True)
        (wheel,) = Path(tmp).glob("*.whl")
        return wheel.name, wheel.read_bytes()


def build_bootstrap_script(
    config: LaunchConfig,
    *,
    hf_home: str = "/cache/hf",
    cache_dir: str = "",
    prebaked: bool = False,
    resuming: bool = False,
) -> str:
    """The script that sets up a rented machine: the values for this launch, followed by `bootstrap.sh`.

    `prebaked` means the image already has the engine; `resuming`, that a saved session was uploaded.
    """
    unpack = ""
    if wheel := source_wheel():
        name, content = wheel
        package = f"/tmp/{name}" + ("" if prebaked else "[torch,gpu]")
        unpack = f"printf %s {base64.b64encode(content).decode()} | base64 -d > {shlex.quote(f'/tmp/{name}')}\n"
    else:
        package = f"lwsp{'' if prebaked else '[torch,gpu]'}=={version('lwsp')}"

    engine = config.inference.engine
    use_image_engine = config.compute.use_image_engine
    agent = shlex.split(config.agent)[0]
    server = config.server(work_dir=WORK_DIR, host="0.0.0.0", require_api_key=True)
    values = {
        "PORT": config.port,
        "MODEL": config.model,
        "ENGINE": engine,
        "HF_HOME": hf_home,
        "CACHE_DIR": cache_dir,
        "WORK_DIR": WORK_DIR,
        "VENV": VENV,
        "USE_IMAGE_ENGINE": use_image_engine,
        "PREBAKED": prebaked,
        "AGENT": agent,
        "AGENT_PACKAGE": AGENT_NPM_PACKAGES.get(agent, ""),
        "AGENT_INSTALLER": AGENT_INSTALL_SCRIPTS.get(agent, ""),
        "AGENT_COMMAND": _agent_command(config, resuming=resuming),
        "TMUX_SESSION": TMUX_SESSION,
        "SEED_ARCHIVE": SEED_ARCHIVE if resuming else "",
        "RESUME_CHAT": config.resume_chat,
        "CHAT_RESTORED": _CHAT_RESTORED,
        "SERVER_CONFIG": server.model_dump_json(),
        "CONTROL_LOG": CONTROL_LOG,
        "ENGINE_LOG": engine_log(engine),
        "WAIT_S": SETUP_TIMEOUT_S - 300,
    }
    packages = [package] + ([] if prebaked or use_image_engine else engine_packages(engine))
    lines = [f"{name}={shlex.quote(_text(value))}" for name, value in values.items()]
    lines.append(f"PACKAGES=({shlex.join(packages)})")
    script = Path(__file__).with_name("bootstrap.sh").read_text(encoding="utf-8")
    return "#!/usr/bin/env bash\nset -e\n" + unpack + "\n".join(lines) + "\n\n" + script


def _text(value: object) -> str:
    """A value for the script, where an empty string means no."""
    return {True: "1", False: ""}[value] if isinstance(value, bool) else str(value)


def _agent_command(config: LaunchConfig, *, resuming: bool) -> str:
    """What the agent's terminal runs."""
    args = shlex.split(config.agent)
    command = f"exec {shlex.join(args)}"
    if resuming and config.resume_chat and args[0] in SUPPORTED_RESUME_AGENTS:
        resume = f"exec {build_resume_agent_cmd(config.agent)}"
        command = f"if [ -f {_CHAT_RESTORED} ]; then rm -f {_CHAT_RESTORED}; {resume}; else {command}; fi"
    if args[0] == "agy":  # without a key it needs a person to sign in, so put the sign-in link in its terminal
        command = (
            'if [ -z "${ANTIGRAVITY_API_KEY:-}" ] && ! agy login --status >/dev/null 2>&1; then '
            'echo "[lwsp] Antigravity CLI is not signed in. Complete sign-in below to launch agy:"; '
            f"agy login --no-browser || exec bash; fi; {command}"
        )
    return command


def log_tail_cmd(engine: str, *, source: str = "all", lines: int = 100) -> str:
    """Shell command that prints the end of the server's and engine's logs."""
    logs = {"control": ("control plane", CONTROL_LOG), "engine": (f"{engine} engine", engine_log(engine))}
    return "; ".join(
        f'if [ -f {path} ]; then echo "=== {title} ==="; tail -n {max(1, lines)} {path}; fi'
        for name, (title, path) in logs.items()
        if source in ("all", name)
    ) or "true"
