"""Optional extras for a session, turned on with `lwsp up --plugin NAME`.

A session without a plugin gets none of its keys, files or guidance. To add one, subclass
`Plugin` in this folder and list it in `PLUGINS`.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError

from lwsp.errors import explain

PLUGINS = {"harbor": "lwsp.plugins.harbor:Harbor"}


@dataclass(frozen=True)
class Server:
    """The running server a plugin is set up for."""

    model_id: str
    port: int
    work_dir: Path
    context_limit: int | None = None


class Plugin(BaseModel):
    """Fields are the plugin's settings, read from `[plugins.NAME]` in lwsp.toml."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    example: ClassVar[str] = ""  # settings to suggest when they are missing or wrong

    def secrets(self) -> dict[str, str]:
        """Runs on the user's machine: the keys to send, and no others. Raise `LaunchError` if one is missing."""
        return {}

    def setup(self, server: Server) -> str:
        """Runs next to the server once it is ready: write any files, return a section for AGENTS.md."""
        return ""


def load_plugins(configured: dict[str, dict[str, Any]]) -> list[Plugin]:
    plugins = []
    for name, settings in configured.items():
        if name not in PLUGINS:
            raise ValueError(f"Unknown plugin {name!r}. Available: {', '.join(PLUGINS)}")
        module, _, attr = PLUGINS[name].partition(":")
        cls: type[Plugin] = getattr(import_module(module), attr)
        try:
            plugins.append(cls.model_validate(settings))
        except ValidationError as exc:
            raise ValueError(
                f"Plugin {name!r} has missing or wrong settings ({explain(exc)}). In lwsp.toml, for example:\n"
                f"[plugins.{name}]\n{cls.example}"
            ) from exc
    return plugins


def plugin_secrets(configured: dict[str, dict[str, Any]]) -> dict[str, str]:
    return {key: value for plugin in load_plugins(configured) for key, value in plugin.secrets().items()}
