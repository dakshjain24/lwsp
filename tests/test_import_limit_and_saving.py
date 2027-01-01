"""Imports report or refuse rounding losses, and stopping a session keeps its edits."""

from __future__ import annotations

import shlex
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import lwsp
from lwsp.cli import app
from lwsp.cli.launch import launch_flags
from lwsp.client import Client
from lwsp.compute.bootstrap import build_bootstrap_script
from lwsp.compute.session import Session
from lwsp.server.app import create_app
from lwsp.settings import Imports, Profile, resolve
from lwsp.store.format import encode_patch_to_file
from lwsp.store.peft import read_lora
from tests.helpers import launch_config, make_state, sdk_edit, session
from tests.test_import import _make_peft_lora

SMALL = 0.002  # shrinks the test LoRA until rounding removes a real share of it


@pytest.fixture
def served(tmp_path: Path):
    state, _ = make_state(tmp_path)
    return state, TestClient(create_app(state))


@pytest.mark.parametrize("path", ["server reads a LoRA", "uploaded LoRA", "uploaded delta"])
def test_import_warns_once_by_default_and_refuses_over_max_loss(served, tmp_path: Path, capsys, path: str) -> None:
    state, http = served
    source, _ = _make_peft_lora(tmp_path / "lora")
    if path == "uploaded delta":
        source = encode_patch_to_file(read_lora(source), tmp_path / "d.safetensors")
    url = "http://testserver" if path == "server reads a LoRA" else "https://remote.example"
    client = Client(base_url=url, http_client=http)
    client._is_loopback = lambda: path == "server reads a LoRA"  # type: ignore[method-assign]

    rec = client.import_checkpoint(source, scale=SMALL)
    assert len(rec.mostly_lost) == 2, rec.survival
    err = capsys.readouterr().err
    assert err.count("Warning") == 1 and "2 of 2 edited tensors lost more than 10% to rounding" in err
    assert sum(ev["kind"] == "warning" for ev in state.events.recent()) == 1
    assert client.status().active_ckpt_id == 0  # an import only saves
    client.serve(rec.ref)

    worst = max(s.lost for s in rec.survival.values())
    state.max_loss = 0.0  # the session's limit is for edits, so an import is still saved
    assert client.import_checkpoint(source, scale=SMALL, tag="again").id == rec.id + 1
    with pytest.raises(lwsp.EditLostError, match="pass max_loss=") as caught:
        client.import_checkpoint(source, scale=SMALL, tag="strict", max_loss=worst - 0.02)
    assert caught.value.survival and "strict" not in client.status().tags
    assert client.status().active_ckpt_id == rec.id
    client.import_checkpoint(source, scale=SMALL, tag="ok", max_loss=min(1.0, worst + 0.02))
    with pytest.raises(lwsp.InvalidEditError):
        client.import_checkpoint(source, max_loss=1.5)


def test_warning_names_edits_that_vanished(served, capsys) -> None:
    state, http = served
    client = Client(base_url="http://testserver", http_client=http)
    names = ["lm_head.weight", "model.layers.0.mlp.down_proj.weight"]
    tiny = {name: torch.full(state.store.base_index.shapes[name], 1e-9) for name in names}
    rec = sdk_edit(client, tiny, max_loss=1)
    assert "2 of 2 edited tensors" in rec.rounding_warning and "2 of them entirely" in rec.rounding_warning
    assert "none of your edit to lm_head.weight survived" in sdk_edit(client, {names[0]: tiny[names[0]]}, max_loss=1).rounding_warning
    assert sdk_edit(client, {names[0]: torch.ones(64, 16)}).rounding_warning is None


def test_launch_forwards_the_import_limit() -> None:
    strict = build_bootstrap_script(launch_config(imports=Imports(checkpoints=[("a", "org/a")], max_loss=0.2)))
    assert '"checkpoints":[["a","org/a"]]' in strict and '"max_loss":0.2}' in strict
    result = CliRunner().invoke(app, ["up", "m", "--with", "a=org/a", "--with-max-loss", "2"])
    assert result.exit_code == 2 and "max_loss" in result.output


@pytest.fixture
def provider(served, tmp_path: Path, monkeypatch):
    """A saved remote session whose server is the test server, and the provider that would stop it."""
    monkeypatch.setenv("LWSP_CONFIG_DIR", str(tmp_path / "cfg"))
    session("demo", model="m").save()
    real = Client.__init__
    monkeypatch.setattr(Client, "__init__", lambda self, base_url=None, **kw: real(self, base_url, **{**kw, "http_client": served[1]}))
    provider = Mock()
    provider.is_gone.return_value = False
    monkeypatch.setattr("lwsp.compute.get_provider", lambda _: provider)
    return provider


def _edit(served) -> None:
    Client(base_url="http://testserver", http_client=served[1]).edit({"lm_head.weight": torch.ones(64, 16)})


def test_stop_saves_edits_first(served, provider, tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["stop", "demo"])
    assert result.exit_code == 0 and "No edits to save" in result.output and not (tmp_path / "cfg/saved").exists()

    _edit(served)
    result = CliRunner().invoke(app, ["stop", "demo"])
    (saved,) = (tmp_path / "cfg/saved").iterdir()
    assert result.exit_code == 0 and "Saved 1 edit(s)" in result.output and "--from" in result.output
    assert (saved / "ckpts/index.json").is_file() and (saved / "ckpts/0001.safetensors").is_file()
    assert (tmp_path / "cfg/saved").stat().st_mode & 0o077 == 0  # it can hold the agent's chat
    assert provider.stop.call_count == 2


def test_stop_keeps_the_machine_when_saving_fails(served, provider, monkeypatch) -> None:
    _edit(served)
    monkeypatch.setattr(Client, "download_repo", Mock(side_effect=OSError("disk full")))
    result = CliRunner().invoke(app, ["stop", "demo"])
    assert result.exit_code == 1 and "disk full" in result.output and "--no-save" in result.output
    provider.stop.assert_not_called()

    assert CliRunner().invoke(app, ["stop", "demo", "--no-save"]).exit_code == 0
    provider.is_gone.return_value = True  # it ran out of time: nothing left to save, so clean up the session
    result = CliRunner().invoke(app, ["stop", "demo"])
    assert result.exit_code == 0 and "had already ended" in result.output and provider.stop.call_count == 2


@pytest.mark.parametrize("profile", [None, "big", "by default"])
def test_stop_prints_a_command_that_launches_the_same_setup(served, provider, tmp_path: Path, monkeypatch, profile) -> None:
    asked = {"engine": "vllm", "gpu": "A100", "agent": "claude --model x", "lora_slots": 2, "oauth": True, "session": "demo"}
    if profile:
        (tmp_path / "project").mkdir()
        monkeypatch.chdir(tmp_path / "project")
        default = '[defaults]\nprofile = "big"\n' if profile == "by default" else ""
        Path("lwsp.toml").write_text(
            default + '[profiles.big]\nmodel = "m"\n'
            + 'forward_env = ["MY_KEY"]\n[profiles.big.inference]\nengine_args = ["--seed", "3"]\n'
        )
    else:
        monkeypatch.chdir(tmp_path)
        asked["model"] = "m"
    launch = resolve(None, "big" if profile == "big" else None, asked)
    assert bool(launch.forward_env and launch.inference.engine_args) == bool(profile)
    handle = Session.load("demo")
    handle.metadata["launch"] = launch_flags(launch, Path("lwsp.toml"))
    handle.save()
    _edit(served)
    state = served[0]
    real = type(state).serving.fget
    monkeypatch.setattr(type(state), "serving", property(lambda self: real(self).model_copy(update={"loras": ["#1"]})))
    lines = CliRunner().invoke(app, ["stop", "demo"]).output.splitlines()
    command = shlex.split(next(line for line in lines if line.startswith("lwsp up")))
    assert "lwsp switch '#0' -s demo --lora '#1'" in lines

    monkeypatch.chdir("/")  # it works from any folder
    resumed = {}

    def capture(path, name, flags, **_):
        resumed["settings"] = resolve(path, name, flags)
        raise ValueError("stop here")

    monkeypatch.setattr("lwsp.cli.launch.resolve", capture)
    CliRunner().invoke(app, command[1:])
    settings = set(Profile.model_fields) | {"plugin_settings"}
    assert resumed["settings"].model_dump(include=settings) == launch.model_dump(include=settings)


def test_resume_command_repeats_each_plugin(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    launch = resolve(None, None, {"model": "m"})
    launch.plugins = ["a", "b"]
    assert [flag for flag in launch.as_flags() if flag in ("--plugin", "a", "b")] == ["--plugin", "a", "--plugin", "b"]
