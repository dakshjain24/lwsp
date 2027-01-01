"""Which keys and sign-ins are sent to a machine, and which key opens a server."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from lwsp.cli import app
from lwsp.cli.options import open_client
from lwsp.compute.credentials import (
    AGENT_KEYS,
    MODEL_PROVIDER_KEYS,
    collect_forwarded_env,
    resolve_agent_oauth,
)
from lwsp.compute.session import resolve_api_key, server_key_path, write_server_key
from tests.helpers import launch_config, session


@pytest.fixture(autouse=True)
def _no_keys_of_this_computer(monkeypatch) -> None:
    switches = ("CLAUDE_FORCE_OAUTH", "CODEX_FORCE_AUTH_JSON", "CODEX_AUTH_JSON_PATH", "LWSP_API_KEY", "HF_TOKEN")
    for name in (*MODEL_PROVIDER_KEYS, *switches):
        monkeypatch.delenv(name, raising=False)


def test_claude_sign_in_replaces_its_key(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api")
    with pytest.raises(ValueError, match="CLAUDE_CODE_OAUTH_TOKEN"):
        resolve_agent_oauth(launch_config(agent="claude", oauth=True))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-tok-123")
    for oauth in (True, False):
        env = collect_forwarded_env(launch_config(agent="claude", oauth=oauth))
        assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-tok-123" and ("ANTHROPIC_API_KEY" in env) is not oauth
    monkeypatch.setenv("CLAUDE_FORCE_OAUTH", "1")
    assert "ANTHROPIC_API_KEY" not in collect_forwarded_env(launch_config(agent="claude"))


def test_codex_sign_in_replaces_its_key(tmp_path: Path, monkeypatch) -> None:
    auth = tmp_path / "auth.json"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-api")
    monkeypatch.setenv("CODEX_AUTH_JSON_PATH", str(auth))
    with pytest.raises(ValueError, match="does not exist"):
        resolve_agent_oauth(launch_config(agent="codex"))
    auth.write_text("{}")
    assert resolve_agent_oauth(launch_config(agent="codex")).codex_auth_json_path == auth
    assert "OPENAI_API_KEY" not in collect_forwarded_env(launch_config(agent="codex"))


def test_antigravity_sign_in_replaces_its_key(monkeypatch) -> None:
    monkeypatch.setenv("ANTIGRAVITY_API_KEY", "agy-key")
    assert collect_forwarded_env(launch_config(agent="agy"))["ANTIGRAVITY_API_KEY"] == "agy-key"
    assert "ANTIGRAVITY_API_KEY" not in collect_forwarded_env(launch_config(agent="agy", oauth=True))


def test_session_api_key_generated_or_taken_from_env(monkeypatch) -> None:

    monkeypatch.delenv("LWSP_API_KEY", raising=False)
    cfg = launch_config()
    first, second = (collect_forwarded_env(cfg)["LWSP_API_KEY"] for _ in range(2))
    assert first != second and len(first) >= 32
    monkeypatch.setenv("LWSP_API_KEY", "mine")
    assert collect_forwarded_env(cfg)["LWSP_API_KEY"] == "mine"
    # Even if a user puts LWSP_API_KEY in forward_env, whitespace-only values must not overwrite the generated key
    monkeypatch.setenv("LWSP_API_KEY", "   ")
    cfg_fwd = launch_config(forward_env=["LWSP_API_KEY"])
    generated = collect_forwarded_env(cfg_fwd)["LWSP_API_KEY"]
    assert generated.strip() and len(generated) >= 32
    monkeypatch.setenv("LWSP_API_KEY", "  trimmed  ")
    assert collect_forwarded_env(cfg_fwd)["LWSP_API_KEY"] == "trimmed"


def test_only_the_chosen_agents_keys_are_sent(monkeypatch) -> None:

    for name in (*MODEL_PROVIDER_KEYS, "HF_TOKEN", "MY_JUDGE_KEY"):
        monkeypatch.setenv(name, "x")

    def sent(**kwargs) -> set[str]:
        env = collect_forwarded_env(launch_config(**kwargs))
        return set(env) & (MODEL_PROVIDER_KEYS | {"HF_TOKEN", "MY_JUDGE_KEY"})

    for agent, keys in AGENT_KEYS.items():
        assert sent(agent=f"{agent} --flag") == keys | {"HF_TOKEN"}
    assert sent(agent="opencode") == MODEL_PROVIDER_KEYS | {"HF_TOKEN"}
    extra = ["OPENROUTER_API_KEY", "MY_JUDGE_KEY"]
    assert sent(agent="codex", forward_env=extra) == {"OPENAI_API_KEY", "HF_TOKEN", *extra}


def test_a_key_is_only_used_for_its_own_server(monkeypatch) -> None:
    saved = session("s1", url="https://a.test", metadata={"api_key": "session+key"})
    saved.save()
    assert saved.browser_url(saved.control_url) == "https://a.test/control#api_key=session%2Bkey"
    assert resolve_api_key("https://a.test/") == "session+key"
    assert resolve_api_key("https://a.test.evil.test") is None
    result = CliRunner().invoke(app, ["key", "s1"])
    assert result.exit_code == 0 and result.stdout.strip() == "session+key"

    # Two sessions at one address, for example after a restart: the newest key wins, unless a session is named
    local = "http://127.0.0.1:8000"
    old = session("a-old", url=local, created_at=100.0, metadata={"api_key": "old-key"})
    new = session("z-new", url=local, created_at=200.0, metadata={"api_key": "new-key"})
    old.save()
    new.save()
    assert resolve_api_key(local) == "new-key"
    assert open_client("a-old", None, None, None)._api_key == "old-key"
    old.delete_file()
    new.delete_file()

    write_server_key(8000, "local-key")
    assert server_key_path(8000).stat().st_mode & 0o777 == 0o600
    assert resolve_api_key(local) == "local-key" and resolve_api_key("http://other.test:8000") is None
    monkeypatch.setenv("LWSP_API_KEY", "env-key")
    assert resolve_api_key("https://a.test") == "session+key" and resolve_api_key(local) == "env-key"
    monkeypatch.delenv("LWSP_API_KEY")
    write_server_key(8000, None)
    assert resolve_api_key(local) is None
