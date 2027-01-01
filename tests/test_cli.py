"""The `lwsp` command."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from typer.testing import CliRunner

from lwsp import __version__
from lwsp.agents_md import write_agents_md
from lwsp.cli import app
from lwsp.cli import launch as launch_commands
from lwsp.compute import PROVIDERS, Session, get_provider
from lwsp.store.base_model import BaseModelIndex
from lwsp.store.format import encode_patch_to_file
from lwsp.types import rows
from tests.helpers import make_state, plain, running, session, store_edit

real_context_length = launch_commands._context_length
QUIET = ("--no-attach", "--no-browser")


@pytest.fixture(autouse=True)
def _no_real_servers(monkeypatch) -> None:
    monkeypatch.setattr(launch_commands, "_context_length", lambda _: None)


@pytest.fixture
def provider(monkeypatch) -> Mock:
    fake = Mock()
    fake.up.return_value = session()
    monkeypatch.setattr("lwsp.compute.get_provider", lambda _: fake)
    return fake


def run(*args: str, code: int = 0) -> str:
    """Run a command and give what it printed, with line wrapping undone."""
    result = CliRunner().invoke(app, [str(arg) for arg in args])
    assert result.exit_code == code, result.output
    return plain(result.output)


def test_agents_md_writes_claude_symlink(tmp_path: Path) -> None:
    agents_path = write_agents_md(work_dir=tmp_path, model_id="Qwen/Qwen3-8B", engine="sglang", port=8000)
    assert agents_path.exists()
    txt = agents_path.read_text()
    assert "import lwsp" in txt
    assert "lwsp.weight(" in txt
    assert "lwsp.delta(" in txt
    assert "lwsp.patch(" in txt
    assert "lwsp.edit(" in txt
    assert "lwsp.load_hf()" in txt
    assert "ONE asleep phase" in txt
    assert "/dev/shm" in txt
    assert "batch_size=1" in txt
    assert "human_probes.jsonl" in txt
    assert (tmp_path / "CLAUDE.md").exists()


def test_launcher_does_not_import_torch() -> None:
    code = """
import sys
sys.modules["torch"] = None
from lwsp.cli import app
from typer.testing import CliRunner
assert CliRunner().invoke(app, ["up", "--help"]).exit_code == 0
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_sessions_are_saved_and_listed() -> None:
    saved = session("demo", model="Qwen/Qwen3-8B")
    assert saved.save().exists() and Session.load("demo") == saved
    assert "demo" in run("status")
    assert [get_provider(name).name for name in PROVIDERS] == ["modal", "daytona", "local"]
    saved.delete_file()
    assert Session.list_sessions() == [] and "No active" in run("status")


def test_version_and_unknown_sessions() -> None:
    assert run("--version") == f"lwsp {__version__}"
    for command in ("attach", "status", "stop", "key"):
        assert "No saved lwsp session" in run(command, "nope", code=2)


def test_serve_takes_the_same_settings_as_up(monkeypatch) -> None:
    served = Mock()
    monkeypatch.setattr("lwsp.compute.bootstrap.require_runtime", lambda engine=None: None)
    monkeypatch.setattr("lwsp.server.runner.run_server", served)
    Path("lwsp.toml").write_text(
        '[defaults]\nmodel = "from-file"\n[defaults.compute]\ndisk = 100\ngpu = "H100"\n[defaults.inference]\nlora_slots = 2\n'
    )
    run("serve", "--engine", "vllm", "--engine-port", "31000", "--api-key", "k1", "--engine-arg=--enforce-eager",
        "--engine-arg", "--load-format=dummy", "--with", "a=org/lora", "--work-dir", "w")
    (config,), options = served.call_args
    assert options == {"api_key": "k1"} and config.host == "127.0.0.1" and config.engine_port == 31000
    assert config.model == "from-file" and config.inference.lora_slots == 2 and config.inference.engine == "vllm"
    assert config.inference.engine_args == ["--enforce-eager", "--load-format=dummy"]
    assert config.imports.checkpoints == [("a", "org/lora")] and config.work_dir == str(Path("w").resolve())
    assert "No such option" in run("serve", "m", "--enforce-eager", code=2)


def test_checkpoint_commands_against_a_real_server(tmp_path: Path) -> None:
    state, base = make_state(tmp_path)
    first = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)) * 2.5)}, tmp_path / "p1.safetensors")
    second = encode_patch_to_file({"model.norm.weight": torch.full((16,), 0.25)}, tmp_path / "p2.safetensors")
    store_edit(state.store, patch_path=first, note="first edit")
    store_edit(state.store, patch_path=second, note="second edit")
    delta, repo, full = tmp_path / "pulled.safetensors", tmp_path / "repo", tmp_path / "full"
    with running(state) as url:
        assert "Tagged #1 as 'best_v1'" in run("tag", "best_v1", "#1", "--url", url)
        assert "Serving #1" in run("switch", "best_v1", "--url", url)
        assert state.store.active_id == 1 and 2 in state.store.checkpoints
        listed = run("checkpoints", "--url", url)
        assert "best_v1" in listed and "second edit" in listed
        run("pull", "--url", url, "--ref", "best_v1", "-o", delta)
        run("pull", "--url", url, "--repo", "-o", repo)
        run("pull", "--url", url, "--full", "--ref", "#2", "-o", full)
        assert "at most one" in run("pull", "--url", url, "--repo", "--full", code=2)
        assert "add --overwrite" in run("pull", "--url", url, "--repo", "-o", repo, code=2)
        assert "Deleted 1 checkpoint(s): #2" in run("prune", "--url", url)
        assert "none were deleted" in run("prune", "--url", url)
    assert (repo / "ckpts" / "index.json").is_file() and (full / "model.safetensors.index.json").is_file()

    # Downloads can be listed and turned into models without a server
    listed = run("checkpoints", repo)
    assert "best_v1" in listed and "second edit" in listed
    model = state.store.base_index.model_dir
    run("materialize", delta, "-o", tmp_path / "from-delta", "--model", model)
    head = base["lm_head.weight"].float().clone()
    head[2] += 2.5
    assert torch.equal(BaseModelIndex(tmp_path / "from-delta").get_tensor("lm_head.weight"), head.to(torch.bfloat16))
    run("materialize", repo, "--ref", "#2", "-o", tmp_path / "from-repo", "--model", model, "--standalone")
    norm = (base["model.norm.weight"].float() + 0.25).to(torch.bfloat16)
    assert torch.equal(BaseModelIndex(tmp_path / "from-repo").get_tensor("model.norm.weight"), norm)
    assert "does not exist" in run("materialize", tmp_path / "nope", "-o", tmp_path / "x", code=2)


def test_logs_from_the_server_or_without_it(tmp_path: Path) -> None:
    state, _ = make_state(tmp_path)
    (state.work_dir / "control_plane.log").write_text("boot ok\nready\n")
    state.engine.log_path = tmp_path / "vllm.log"
    state.engine.log_path.write_text("loaded weights\n")
    state.emit("ready", "server up")
    with running(state) as url:
        everything = run("logs", "--url", url, "-n", "10")
        assert "boot ok" in everything and "loaded weights" in everything and "server up" in everything
        engine = run("logs", "--url", url, "--source", "engine")
        assert "loaded weights" in engine and "boot ok" not in engine

    dead = tmp_path / "dead.log"
    dead.write_text("OOM traceback from dead server\n")
    session("dead", provider="local", url="http://127.0.0.1:1", metadata={"log_path": str(dead)}).save()
    assert "OOM traceback from dead server" in run("logs", "dead", "--source", "control")
    assert "Could not get the logs" in run("logs", "dead", "--source", "events", code=2)


def test_following_a_log_shows_each_line_once() -> None:
    from lwsp.cli.sessions import _new_lines

    assert _new_lines(["a", "b"], ["a", "b", "c"]) == ["c"]
    assert _new_lines(["a", "b", "c"], ["b", "c", "d"]) == ["d"]
    assert _new_lines(["a", "b"], ["a", "b"]) == [] and _new_lines([], ["a"]) == ["a"]


def test_stop_all_carries_on_after_a_failure(monkeypatch) -> None:
    assert "No active lwsp sessions" in run("stop", "--all")
    run("stop", "s1", "--all", code=2)
    run("stop", "--profile", "p1", "--all", code=2)

    stopped: list[tuple[str, str]] = []

    def fake(name: str) -> Mock:
        def stop(saved: Session) -> None:
            if saved.name == "a-bad":
                raise RuntimeError("API unreachable")
            stopped.append((name, saved.name))
            saved.delete_file()

        return Mock(stop=stop)

    monkeypatch.setattr("lwsp.compute.get_provider", fake)
    for name in ("modal", "daytona", "local"):
        session(f"s-{name}", provider=name, url="").save()
    run("stop", "--all")
    assert set(stopped) == {(name, f"s-{name}") for name in ("modal", "daytona", "local")}
    session("a-bad", url="").save()
    session("b-good", provider="local", url="").save()
    assert "Failed to stop modal session 'a-bad'" in run("stop", "--all", code=1)
    assert [saved.name for saved in Session.list_sessions()] == ["a-bad"]


def test_a_delta_is_uploaded_once_the_machine_is_up(tmp_path: Path, monkeypatch, provider: Mock) -> None:
    patch = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)))}, tmp_path / "p1.safetensors")
    saved = {
        "checkpoint": {"id": 1, "ref": "#1", "timestamp": 0.0, "tags": ["trained"]},
        "serving": {"live": "#1", "loras": []},
    }
    request = Mock(return_value=saved)
    monkeypatch.setattr("lwsp.client.Client._request", request)
    shown = run("up", "Qwen/Fake-8B", "--with", f"trained={patch}", *QUIET)
    assert "Mounted p1.safetensors -> #1 (tag=trained)" in shown
    assert [call.args[:2] for call in request.call_args_list] == [("POST", "/lwsp/edit_upload"), ("POST", "/lwsp/serve")]
    assert provider.up.call_args.args[0].imports.checkpoints == []  # the machine can't read this file itself
    provider.stop.assert_not_called()

    request.side_effect = RuntimeError("offline")
    assert "Stopped modal session" in run("up", "Qwen/Fake-8B", "--with", f"trained={patch}", *QUIET, code=1)
    provider.stop.assert_called_once()


def test_agy_without_a_key_warns_about_signing_in(monkeypatch, provider: Mock) -> None:
    monkeypatch.delenv("ANTIGRAVITY_API_KEY", raising=False)
    shown = run("up", "demo", "--agent", "agy", *QUIET)
    assert "agy login --no-browser" in shown and "lwsp attach s" in shown
    monkeypatch.setenv("ANTIGRAVITY_API_KEY", "agy-key")
    assert "Action required" not in run("up", "demo", "--agent", "agy", *QUIET)


def test_up_warns_when_the_automatic_context_is_short(monkeypatch, provider: Mock) -> None:
    for limit, extra, warns in ((3520, [], True), (40960, [], False), (None, [], False), (3520, ["--context-length", "3520"], False)):
        monkeypatch.setattr(launch_commands, "_context_length", lambda _, limit=limit: limit)
        assert ("limited to 3,520 tokens" in run("up", "demo", *QUIET, *extra)) is warns


def test_context_length_lookup_never_breaks_a_launch() -> None:
    assert real_context_length(session(url="http://127.0.0.1:9")) is None


def test_launching_does_not_need_pytorch(tmp_path) -> None:
    """The launching computer has no PyTorch, so launching with imports must work without it."""
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / "adapter_config.json").write_text("{}")
    code = f"""
import sys
from unittest import mock
sys.modules["torch"] = None
from typer.testing import CliRunner
from lwsp.cli import app, launch

class Started(Exception):
    pass

with mock.patch.object(launch, "_start", side_effect=Started):
    for extra in ([], ["--with", "org/lora"], ["--with", {str(lora)!r}]):
        result = CliRunner().invoke(app, ["up", "org/model", "--provider", "modal", "--gpu", "L4", "--agent", "bash", *extra])
        assert isinstance(result.exception, Started), (extra, result.exception, result.output)
import lwsp.client, lwsp.plugins.harbor
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path)
