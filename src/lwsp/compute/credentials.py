"""Which keys and sign-ins a session is given. Each agent gets its own, and no others."""

from __future__ import annotations

import os
import secrets
import shlex
from dataclasses import dataclass
from pathlib import Path

from lwsp.plugins import plugin_secrets
from lwsp.settings import LaunchConfig

AGENT_KEYS = {
    "claude": {"ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"},
    "codex": {"OPENAI_API_KEY"},
    "agy": {"ANTIGRAVITY_API_KEY", "GEMINI_API_KEY"},
}
MODEL_PROVIDER_KEYS = set().union(*AGENT_KEYS.values()) | {"OPENROUTER_API_KEY"}


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class AgentOAuth:
    """Resolved OAuth forwarding plan for the selected coding agent."""

    drop_env_keys: tuple[str, ...] = ()
    codex_auth_json_path: Path | None = None


def resolve_agent_oauth(config: LaunchConfig) -> AgentOAuth:
    """Resolve Harbor-compatible OAuth forwarding for Claude Code, Codex, and agy.

    - Claude Code (`claude`): opt in via `--oauth` or `CLAUDE_FORCE_OAUTH=1`; requires
      `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) and drops `ANTHROPIC_API_KEY`.
    - Codex (`codex`): opt in via `--oauth`, `CODEX_FORCE_AUTH_JSON=1`, or
      `CODEX_AUTH_JSON_PATH=<path>`; injects `auth.json` (`0600`) and drops `OPENAI_API_KEY`.
    - Antigravity (`agy`): interactive `agy login --no-browser` inside `tmux`; `--oauth`
      drops `ANTIGRAVITY_API_KEY` so `agy` always uses Google OAuth.
    """
    agent = shlex.split(config.agent)[0]

    if agent == "claude":
        force_oauth = config.oauth or _truthy_env("CLAUDE_FORCE_OAUTH")
        if force_oauth:
            if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "").strip():
                raise ValueError(
                    "Claude OAuth requested (--oauth / CLAUDE_FORCE_OAUTH) but "
                    "CLAUDE_CODE_OAUTH_TOKEN is not set. Run `claude setup-token` first."
                )
            return AgentOAuth(drop_env_keys=("ANTHROPIC_API_KEY",))
        return AgentOAuth()

    if agent == "codex":
        explicit_path = os.environ.get("CODEX_AUTH_JSON_PATH", "").strip()
        force_auth = config.oauth or bool(explicit_path) or _truthy_env("CODEX_FORCE_AUTH_JSON")
        if force_auth:
            auth_path = Path(explicit_path).expanduser() if explicit_path else (Path.home() / ".codex" / "auth.json")
            if not auth_path.is_file():
                raise ValueError(
                    f"Codex OAuth requested (--oauth / CODEX_FORCE_AUTH_JSON / CODEX_AUTH_JSON_PATH) "
                    f"but {auth_path} does not exist. Run `codex login` locally first."
                )
            return AgentOAuth(drop_env_keys=("OPENAI_API_KEY",), codex_auth_json_path=auth_path)
        return AgentOAuth()

    if agent == "agy" and config.oauth:
        return AgentOAuth(drop_env_keys=("ANTIGRAVITY_API_KEY",))

    return AgentOAuth()


def collect_forwarded_env(config: LaunchConfig, *, oauth: AgentOAuth | None = None) -> dict[str, str]:
    """The environment variables to send to a rented machine."""
    oauth = oauth or resolve_agent_oauth(config)
    agent = shlex.split(config.agent)[0]
    wanted = AGENT_KEYS.get(agent, MODEL_PROVIDER_KEYS)  # other agents may use any provider, so they get every key
    env = {
        name: value
        for name in sorted(wanted | {"HF_TOKEN", *config.forward_env})
        if name not in oauth.drop_env_keys and (value := os.environ.get(name))
    }
    # A rented machine's server can be reached from the internet, so it always needs a key.
    env["LWSP_API_KEY"] = os.environ.get("LWSP_API_KEY", "").strip() or secrets.token_urlsafe(32)
    return env | plugin_secrets(config.plugin_settings)
