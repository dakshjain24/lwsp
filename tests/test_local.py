"""`lwsp up --provider local`: starting, waiting and stopping."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from lwsp.compute import Session, bootstrap, get_provider
from lwsp.compute import local as local_provider
from lwsp.compute.launching import progress_context
from lwsp.errors import LaunchError
from tests.helpers import launch_config, session

SERVER = """
import http.server, sys, time
print("[lwsp] Starting vllm on demo...", flush=True)
time.sleep(0.8)
{end}
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self): self.send_response(200); self.end_headers()
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", {port}), H).serve_forever()
"""


def _launch(tmp_path: Path, end: str = "") -> tuple[list[str], str | None]:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log, engine_log = tmp_path / "server.log", tmp_path / "engine.log"
    with log.open("w") as fp:
        proc = subprocess.Popen([sys.executable, "-c", SERVER.format(port=port, end=end)], stdout=fp, stderr=fp)
    engine_log.write_text("old line\nLoading weights 10%\rLoading weights 60%\r")
    said: list[str] = []
    try:
        with progress_context(said.append, verbose=False):
            local_provider._wait_until_ready(proc, f"http://127.0.0.1:{port}", log, engine_log, hint_every_s=0.1)
        return said, None
    except RuntimeError as exc:
        return said, str(exc)
    finally:
        proc.kill()
        proc.wait()


def test_progress_is_shown_until_the_server_is_ready(tmp_path: Path) -> None:
    said, error = _launch(tmp_path)
    assert error is None
    assert sorted(said) == ["Loading weights 60%", "Starting vllm on demo..."]  # each once


def test_a_server_that_dies_shows_both_logs(tmp_path: Path) -> None:
    _, error = _launch(tmp_path, end="sys.exit('CUDA out of memory')")
    assert error is not None
    assert "code 1" in error and "CUDA out of memory" in error and "Loading weights 60%" in error


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_missing_engine_is_named_before_anything_starts(monkeypatch, engine: str) -> None:
    monkeypatch.setattr(bootstrap.importlib.util, "find_spec", lambda name: None if name == engine else object())
    with pytest.raises(LaunchError, match=f"{engine} isn't installed.*uv pip install"):
        bootstrap.require_runtime(engine)
    bootstrap.require_runtime("mock")


@pytest.fixture
def process(monkeypatch) -> Mock:
    """The started server, without starting one."""
    started = Mock(pid=43210)
    monkeypatch.setattr(local_provider, "require_runtime", lambda engine=None: None)
    monkeypatch.setattr(local_provider.subprocess, "Popen", Mock(return_value=started))
    monkeypatch.setattr(local_provider.shutil, "which", lambda _: None)
    return started


@pytest.mark.parametrize("stubborn", [False, True])
def test_a_failed_start_leaves_nothing_running(monkeypatch, process: Mock, stubborn: bool) -> None:
    kill = Mock(side_effect=[None, ProcessLookupError])  # it may exit just before the second signal
    monkeypatch.setattr(local_provider.os, "killpg", kill)
    monkeypatch.setattr(local_provider, "_wait_until_ready", Mock(side_effect=TimeoutError))
    if stubborn:
        process.wait.side_effect = [subprocess.TimeoutExpired("runner", 10), 0]
    with pytest.raises(TimeoutError):
        get_provider("local").up(launch_config(provider="local"))
    signals = [local_provider.signal.SIGTERM, local_provider.signal.SIGKILL]
    assert [call.args for call in kill.call_args_list] == [(43210, s) for s in signals[: 1 + stubborn]]
    assert not Session.list_sessions()


def test_the_servers_key_is_saved_with_the_session(monkeypatch, process: Mock) -> None:
    monkeypatch.setenv("LWSP_API_KEY", "  local-secret  ")
    monkeypatch.setattr(local_provider, "_wait_until_ready", lambda *a: None)
    saved = get_provider("local").up(launch_config(engine="mock", provider="local", session="local-sec", port=8765))
    assert saved.browser_url(saved.control_url) == "http://127.0.0.1:8765/control#api_key=local-secret"
    # A server started this way is recognised later by its command line
    command = local_provider.subprocess.Popen.call_args.args[0]
    listed = Mock(returncode=0, stdout=" ".join(command))
    monkeypatch.setattr(local_provider.subprocess, "run", lambda *a, **k: listed)
    assert local_provider.LocalProvider._is_our_server(43210, saved.work_dir)
    assert not local_provider.LocalProvider._is_our_server(43210, saved.work_dir + "-other")


@pytest.mark.parametrize("ours", [False, True])
def test_stop_only_kills_our_own_server(monkeypatch, process: Mock, ours: bool) -> None:
    saved = session(provider="local", machine_id="55555", work_dir="/tmp/w", metadata={"pid": 55555})
    saved.save()
    kill = Mock()
    monkeypatch.setattr(local_provider.LocalProvider, "_is_our_server", staticmethod(lambda pid, folder: ours))
    monkeypatch.setattr(local_provider.os, "killpg", kill)
    monkeypatch.setattr(local_provider.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(local_provider.os, "kill", lambda pid, sig: None)  # never exits
    monkeypatch.setattr(local_provider.time, "monotonic", iter([0.0, 11.0]).__next__)
    get_provider("local").stop(saved)
    signals = [local_provider.signal.SIGTERM, local_provider.signal.SIGKILL] if ours else []
    assert [call.args for call in kill.call_args_list] == [(55555, s) for s in signals]
    assert not Session.list_sessions()
