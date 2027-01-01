"""Plugins: off by default, and one plugin never leaks into a session that didn't ask for it."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from typer.testing import CliRunner

from lwsp import plugins
from lwsp.cli import app
from lwsp.compute.bootstrap import build_bootstrap_script
from lwsp.compute.credentials import collect_forwarded_env
from lwsp.errors import LaunchError
from lwsp.plugins import Plugin, Server, load_plugins, plugin_secrets
from lwsp.settings import resolve
from tests.helpers import launch_config

HARBOR = {"harbor": {"env": "daytona"}}


@pytest.fixture
def toml(tmp_path: Path) -> Path:
    path = tmp_path / "lwsp.toml"
    path.write_text('[defaults]\nmodel = "demo"\n[plugins.harbor]\nenv = "daytona"\nmax_parallel = 3\n')
    return path


def test_a_plugin_is_off_until_it_is_turned_on(toml: Path, monkeypatch) -> None:
    monkeypatch.setenv("DAYTONA_API_KEY", "dtn-secret")
    off = resolve(toml, None, {})  # configured, but not turned on
    assert off.plugin_settings == {}
    assert "DAYTONA_API_KEY" not in collect_forwarded_env(off)
    assert "harbor" not in build_bootstrap_script(off)

    on = resolve(toml, None, {"plugins": ["harbor"]})
    assert on.plugin_settings == {"harbor": {"env": "daytona", "max_parallel": 3}}
    assert collect_forwarded_env(on)["DAYTONA_API_KEY"] == "dtn-secret"
    script = build_bootstrap_script(on)
    assert '"harbor":{"env":"daytona"' in script and "dtn-secret" not in script

    toml.write_text(toml.read_text().replace('model = "demo"', 'model = "demo"\nplugins = ["harbor"]'))
    assert resolve(toml, None, {}).plugin_settings


def test_bad_plugin_settings_are_refused_with_an_example(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Available: harbor"):
        load_plugins({"nope": {}})
    for settings in ({}, {"env": "docker"}, {"env": "modal", "max_paralel": 2}):
        with pytest.raises(ValueError, match=r"\[plugins.harbor\]\nenv = "):
            load_plugins({"harbor": settings})


def test_missing_key_stops_before_anything_is_rented(toml: Path, monkeypatch) -> None:
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    provider = Mock()
    monkeypatch.setattr("lwsp.compute.get_provider", lambda _: provider)
    result = CliRunner().invoke(app, ["up", "--config", str(toml), "--plugin", "harbor", "--no-attach", "--no-browser"])
    assert result.exit_code == 1 and "DAYTONA_API_KEY" in result.stdout and "Traceback" not in result.stdout
    provider.up.assert_not_called()


def test_harbor_sends_only_the_chosen_providers_key(monkeypatch) -> None:
    from modal.config import config

    monkeypatch.delenv("DAYTONA_API_URL")
    monkeypatch.setenv("DAYTONA_API_KEY", "d")
    monkeypatch.setattr(config, "get", lambda key, *a, **k: {"token_id": "ak", "token_secret": "as"}.get(key))
    assert plugin_secrets({"harbor": {"env": "modal"}}) == {"MODAL_TOKEN_ID": "ak", "MODAL_TOKEN_SECRET": "as"}
    assert plugin_secrets(HARBOR) == {"DAYTONA_API_KEY": "d"}
    monkeypatch.setattr(config, "get", lambda *a, **k: None)
    with pytest.raises(LaunchError, match="modal token new"):
        plugin_secrets({"harbor": {"env": "modal"}})


def test_harbor_writes_its_config_and_guidance(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("lwsp.plugins.harbor.httpx.get", Mock())
    (plugin,) = load_plugins({"harbor": {"env": "modal", "max_parallel": 2}})
    guide = plugin.setup(Server(model_id="Qwen/Demo", port=8123, work_dir=tmp_path, context_limit=16000))
    job = json.loads((tmp_path / "harbor.yaml").read_text())
    assert job["environment"] == {"type": "modal"} and job["n_concurrent_trials"] == 2
    (agent,) = job["agents"]
    assert agent["model_name"] == "openai/Qwen/Demo"
    assert agent["kwargs"]["api_base"] == "http://127.0.0.1:8123/v1"
    assert agent["kwargs"]["model_info"]["max_input_tokens"] == 16000
    assert f"-c {tmp_path / 'harbor.yaml'}" in guide and "harbor[modal]==" in guide and "{" not in guide.replace("${", "")


@pytest.mark.parametrize("reachable", [True, False])
def test_harbor_says_so_when_task_machines_are_out_of_reach(tmp_path: Path, monkeypatch, capsys, reachable) -> None:
    get = Mock(side_effect=None if reachable else httpx.ConnectError("reset"))
    monkeypatch.setattr("lwsp.plugins.harbor.httpx.get", get)
    (plugin,) = load_plugins(HARBOR)
    guide = plugin.setup(Server(model_id="Qwen/Demo", port=8123, work_dir=tmp_path))
    assert ("harbor[daytona]==" in guide) is reachable and ("not available" in guide) is not reachable
    assert ("can't run here" in capsys.readouterr().out) is not reachable
    assert (tmp_path / "harbor.yaml").exists() is reachable


def test_another_plugin_needs_no_changes_elsewhere(tmp_path: Path, monkeypatch) -> None:
    class Notes(Plugin):
        title: str = "Notes"

        def secrets(self) -> dict[str, str]:
            return {"NOTES_KEY": "n"}

        def setup(self, server: Server) -> str:
            (server.work_dir / "notes.txt").write_text(server.model_id)
            return f"\n## {self.title}\n"

    monkeypatch.setitem(sys.modules, "fake_notes", types.SimpleNamespace(Notes=Notes))
    monkeypatch.setitem(plugins.PLUGINS, "notes", "fake_notes:Notes")
    cfg = launch_config(plugin_settings={"notes": {"title": "My notes"}})
    assert collect_forwarded_env(cfg)["NOTES_KEY"] == "n"
    (plugin,) = load_plugins(cfg.plugin_settings)
    assert plugin.setup(Server("m", 8000, tmp_path)) == "\n## My notes\n"
