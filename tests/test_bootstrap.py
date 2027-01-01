"""The script that sets up a rented machine."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from lwsp.compute import bootstrap
from lwsp.compute.bootstrap import build_bootstrap_script, prebaked_agent_setup_cmd
from lwsp.server import previous
from tests.helpers import launch_config, make_model


def values(script: str) -> dict[str, str]:
    """The values at the top of a script, as bash reads them."""
    top = script.split("# Sets up a rented GPU machine")[0]
    names = [line.split("=", 1)[0] for line in top.splitlines() if line.split("=", 1)[0].isupper()]
    show = "\n".join(f'printf "%s\\0" "${{{name}[*]}}"' for name in names)
    out = subprocess.run(["bash", "-c", f"{top}\n{show}"], capture_output=True, text=True, check=True).stdout
    return dict(zip(names, out.split("\0"), strict=False))


def test_values_reach_the_script_and_it_parses() -> None:
    config = launch_config("Qwen/Qwen3-8B", engine="sglang", agent="my-agent --name 'two words'", port=8123, tp_size=4)
    script = build_bootstrap_script(config, cache_dir="/cache/hf/.lwsp-cache")
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    got = values(script)
    assert got["PORT"] == "8123" and got["HF_HOME"] == "/cache/hf" and got["CACHE_DIR"] == "/cache/hf/.lwsp-cache"
    assert got["AGENT"] == "my-agent" and got["AGENT_COMMAND"] == "exec my-agent --name 'two words'"
    assert got["PACKAGES"].startswith("lwsp[torch,gpu]==") and "sglang[all]" in got["PACKAGES"]
    server = json.loads(got["SERVER_CONFIG"])
    assert server["inference"]["tp_size"] == 4 and server["require_api_key"] and server["host"] == "0.0.0.0"


def test_an_image_that_has_the_engine_only_gets_lwsp() -> None:
    config = launch_config(engine="sglang", provider="modal", image="x", use_image_engine=True)
    assert "sglang" not in values(build_bootstrap_script(config))["PACKAGES"]
    prebaked = values(build_bootstrap_script(launch_config(), prebaked=True))
    assert prebaked["PACKAGES"].startswith("lwsp==") and prebaked["PREBAKED"] == "1"


@pytest.mark.parametrize(
    ("agent", "package"),
    [("claude", "@anthropic-ai/claude-code"), ("codex", "@openai/codex"), ("opencode", "@opencode/cli"), ("other", "")],
)
def test_known_agents_are_installed(agent: str, package: str) -> None:
    assert values(build_bootstrap_script(launch_config(agent=agent)))["AGENT_PACKAGE"] == package
    layer = prebaked_agent_setup_cmd(f"{agent} --flag")
    assert (package in layer) if package else layer is None


def test_antigravity_is_installed_and_asks_for_a_sign_in() -> None:
    got = values(build_bootstrap_script(launch_config(agent="agy --mode auto")))
    assert "https://antigravity.google/cli/install.sh" in got["AGENT_INSTALLER"]
    assert "agy login --no-browser" in got["AGENT_COMMAND"] and got["AGENT_COMMAND"].endswith("exec agy --mode auto")
    layer = prebaked_agent_setup_cmd("agy --mode auto")
    assert layer and "https://antigravity.google/cli/install.sh" in layer and "npm" not in layer


@pytest.mark.parametrize(
    ("agent", "resumed"),
    [
        ("claude", "exec claude --continue"),
        ("codex --yolo", "exec codex --yolo resume --last --all"),
        ("agy --mode auto", "exec agy --continue --mode auto"),
    ],
)
def test_a_saved_chat_is_continued(agent: str, resumed: str) -> None:
    got = values(build_bootstrap_script(launch_config(agent=agent), resuming=True))
    assert got["SEED_ARCHIVE"] and resumed in got["AGENT_COMMAND"]
    fresh = values(build_bootstrap_script(launch_config(agent=agent, resume_chat=False), resuming=True))
    assert resumed not in fresh["AGENT_COMMAND"] and fresh["RESUME_CHAT"] == ""


def test_refuses_to_start_without_a_key() -> None:
    script = build_bootstrap_script(launch_config())
    guard = script[script.index('key="${LWSP_API_KEY:-}"') : script.index("nohup ")]
    env = {"PATH": os.environ["PATH"], "ENGINE": "vllm", "MODEL": "m"}
    for bad in (env, {**env, "LWSP_API_KEY": ""}, {**env, "LWSP_API_KEY": "   \t "}):
        blocked = subprocess.run(["bash", "-euc", guard], env=bad, capture_output=True, text=True)
        assert blocked.returncode == 1 and "unprotected" in blocked.stderr
    allowed = subprocess.run(["bash", "-euc", guard], env={**env, "LWSP_API_KEY": "k"}, capture_output=True)
    assert allowed.returncode == 0


def test_the_whole_script_runs_and_replaces_its_earlier_server(tmp_path: Path, monkeypatch) -> None:
    """Everything but the installs is real: the server, its health check and the agent's terminal command."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    tools, venv, work = tmp_path / "tools", tmp_path / "venv", tmp_path / "work"
    (venv / "bin").mkdir(parents=True)
    tools.mkdir()
    for path, body in {
        venv / "bin" / "python": f'exec {sys.executable} "$@"',
        tools / "uv": "exit 0",
        tools / "tmux": f'if [ "$1" = has-session ]; then test -f {tmp_path}/tmux; else printf "%s\\n" "$@" > {tmp_path}/tmux; fi',
    }.items():
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    make_model(tmp_path / "model")
    monkeypatch.setattr(bootstrap, "VENV", str(venv))
    monkeypatch.setattr(bootstrap, "WORK_DIR", str(work))
    monkeypatch.setattr(bootstrap, "CONTROL_LOG", str(tmp_path / "control.log"))
    config = launch_config(str(tmp_path / "model"), engine="mock", agent="bash --norc", port=port)
    script = build_bootstrap_script(config, hf_home=str(tmp_path / "hf"), cache_dir=str(tmp_path / "cache"))
    script = script.replace("0.0.0.0", "127.0.0.1")
    env = os.environ | {"PATH": f"{tools}:{os.environ['PATH']}", "LWSP_API_KEY": "secret-key"}
    pids = []
    try:
        for _ in range(2):
            done = subprocess.run(["bash"], input=script, env=env, capture_output=True, text=True, timeout=60)
            assert done.returncode == 0, done.stdout + done.stderr
            assert "[lwsp] Setup complete." in done.stdout
            pids.append(int((work / f".lwsp-runner-{port}.pid").read_text()))
        assert pids[0] != pids[1]
        with pytest.raises(ProcessLookupError):
            os.kill(pids[0], 0)
        url = f"http://127.0.0.1:{port}/lwsp/status"
        assert httpx.get(url).status_code == 401
        assert httpx.get(url, headers={"Authorization": "Bearer secret-key"}).json()["engine"] == "mock"
        terminal = (tmp_path / "tmux").read_text().splitlines()
        assert terminal[-1] == "exec bash --norc" and "IS_SANDBOX=1" in terminal
        assert f"LWSP_URL=http://127.0.0.1:{port}" in terminal and f"VLLM_CACHE_ROOT={tmp_path}/cache/vllm" in terminal
        assert not any("secret-key" in part for part in terminal)
    finally:
        for pid in pids[-1:]:
            os.kill(pid, signal.SIGTERM)
            time.sleep(0.1)


def test_only_our_own_earlier_server_is_stopped(tmp_path: Path, monkeypatch) -> None:
    server = launch_config().server(work_dir="/work").model_dump_json()
    ours = ["python", "-m", "lwsp.server.runner", "--config", server]
    assert previous.is_runner(ours, "/work", 8000)
    assert not previous.is_runner(ours, "/work", 8001) and not previous.is_runner(ours, "/other", 8000)
    assert not previous.is_runner(["python", "other.py"], "/work", 8000)
    assert not previous.is_runner([*ours[:4], "not json"], "/work", 8000)

    old = Mock()
    old.cmdline.return_value = ours
    monkeypatch.setattr(previous.psutil, "Process", Mock(return_value=old))
    pidfile = tmp_path / "runner.pid"
    previous.stop_previous(pidfile, "/work", 8000)  # no record of an earlier server
    pidfile.write_text("invalid")
    previous.stop_previous(pidfile, "/work", 8000)
    old.terminate.assert_not_called()

    pidfile.write_text("42")
    old.terminate.side_effect = previous.psutil.AccessDenied(42)
    with pytest.raises(SystemExit, match="PID 42 on port 8000"):
        previous.stop_previous(pidfile, "/work", 8000)
    old.kill.assert_not_called()
    old.terminate.side_effect = previous.psutil.NoSuchProcess(42)
    previous.stop_previous(pidfile, "/work", 8000)  # it had already exited
    old.terminate.side_effect = None
    old.wait.side_effect = [previous.psutil.TimeoutExpired(30), 0]
    previous.stop_previous(pidfile, "/work", 8000)
    old.kill.assert_called_once()
