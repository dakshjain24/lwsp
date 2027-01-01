"""A launch that is cut off must not leave a machine running that nothing can find."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from lwsp.cli import app
from lwsp.compute.launching import unfinished_launches
from lwsp.compute.session import Session
from tests.helpers import session

LAUNCH = """
import pathlib, signal, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)  # background jobs start with Ctrl-C ignored
from lwsp import cli, compute
from lwsp.compute.launching import provisioning
out = pathlib.Path(sys.argv[1])

class Provider:
    def up(self, cfg):
        def cleanup():
            print("cleaning up")  # the terminal may be gone by now
            time.sleep(0.3)
            (out / "cleaned").touch()
        with provisioning(cfg.session, "modal", "sb-1", cleanup):
            (out / "rented").touch()
            time.sleep(30)

compute.get_provider = lambda name: Provider()
cli.app(["up", "demo", "--provider", "modal", "--no-attach", "--no-browser"])
"""


@pytest.fixture(autouse=True)
def config_dir(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LWSP_CONFIG_DIR", str(tmp_path / "cfg"))
    return tmp_path / "cfg"


def _record(config_dir: Path, name: str = "cut-off", provider: str = "modal") -> Path:
    path = config_dir / "provisioning" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"provider": provider, "machine_id": "sb-1", "session": name}))
    return path


def _launch(tmp_path: Path, **kwargs) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-c", LAUNCH, str(tmp_path)], start_new_session=True, **kwargs)
    deadline = time.monotonic() + 20
    while not (tmp_path / "rented").exists():
        assert proc.poll() is None and time.monotonic() < deadline
        time.sleep(0.05)
    return proc


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGTERM, signal.SIGINT])
def test_signal_during_launch_stops_the_machine(tmp_path: Path, sig: int) -> None:
    proc = _launch(tmp_path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc.send_signal(sig)
    if sig != signal.SIGINT:
        time.sleep(0.1)
        proc.send_signal(sig)  # terminals can send more than one
    assert proc.wait(timeout=10) != 0
    assert (tmp_path / "cleaned").exists() and not unfinished_launches()


def test_closing_the_terminal_stops_the_machine(tmp_path: Path) -> None:
    import pty

    main, terminal = pty.openpty()
    proc = _launch(tmp_path, stdin=terminal, stdout=terminal, stderr=terminal)
    os.close(terminal)
    os.close(main)  # writing to the terminal now fails
    proc.send_signal(signal.SIGHUP)
    proc.wait(timeout=10)
    assert (tmp_path / "cleaned").exists() and not unfinished_launches()


@pytest.mark.parametrize("args", [["cut-off"], ["--all"]])
def test_stop_finds_a_launch_that_was_killed(config_dir: Path, monkeypatch, args: list[str]) -> None:
    record, other = _record(config_dir), _record(config_dir, "other")
    provider = Mock()
    monkeypatch.setattr("lwsp.compute.get_provider", lambda _: provider)
    result = CliRunner().invoke(app, ["stop", *args])
    assert result.exit_code == 0, result.stdout
    assert provider.stop.call_args_list[0].args[0].machine_id == "sb-1"
    assert not record.exists() and other.exists() == (args != ["--all"])


def test_stop_keeps_the_record_until_the_machine_is_gone(config_dir: Path, monkeypatch) -> None:
    record = _record(config_dir)
    provider = Mock()
    monkeypatch.setattr("lwsp.compute.get_provider", lambda _: provider)
    provider.stop.side_effect = OSError("offline")
    assert CliRunner().invoke(app, ["stop", "cut-off"]).exit_code == 1 and record.exists()
    provider.stop.side_effect = None
    assert CliRunner().invoke(app, ["stop", "cut-off"]).exit_code == 0 and not record.exists()


def test_stop_handles_a_session_and_an_unfinished_launch_with_one_name(config_dir: Path, monkeypatch) -> None:
    _record(config_dir)
    session("cut-off", machine_id="sb-2", url="").save()
    provider = Mock()
    monkeypatch.setattr("lwsp.compute.get_provider", lambda _: provider)
    assert CliRunner().invoke(app, ["stop", "cut-off"]).exit_code == 0
    assert [c.args[0].machine_id for c in provider.stop.call_args_list] == ["sb-2", "sb-1"]


def test_interrupting_the_request_itself_undoes_it() -> None:
    from lwsp.compute.launching import cleanup_on_close, request_machine

    undone = []

    def create() -> str:
        time.sleep(0.3)  # let the main thread start waiting
        os.kill(os.getpid(), signal.SIGTERM)  # arrives before the provider has answered
        time.sleep(0.5)
        return "sb-late"

    with pytest.raises(SystemExit), cleanup_on_close():
        request_machine(create, undone.append)
    assert undone == ["sb-late"]

    assert request_machine(lambda: "sb-1", undone.append) == "sb-1"
    with pytest.raises(OSError, match="no capacity"):
        request_machine(Mock(side_effect=OSError("no capacity")), undone.append)
    assert undone == ["sb-late"]


def test_a_failed_stop_keeps_the_session(config_dir: Path, monkeypatch) -> None:
    from lwsp.compute.launching import forget_when_stopped

    handle = session(machine_id="sb-2")
    handle.save()
    with pytest.raises(OSError), forget_when_stopped(handle):
        raise OSError("offline")
    assert Session.load("s")
    with forget_when_stopped(session()):
        pass  # a different machine with the same name
    assert Session.load("s")
    with forget_when_stopped(handle):
        raise type("NotFoundError", (Exception,), {})("already gone")
    assert not Session.list_sessions()
