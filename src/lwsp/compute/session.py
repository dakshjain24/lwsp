"""Saved sessions on this computer: where they run, and the keys that open them."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from lwsp.settings import LaunchConfig


def config_dir() -> Path:
    d = Path(os.environ.get("LWSP_CONFIG_DIR", "~/.config/lwsp")).expanduser().resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def server_key_path(port: int) -> Path:
    """Where a running Control Plane leaves its key for clients on the same machine."""
    return config_dir() / "server-keys" / str(port)


def write_server_key(port: int, api_key: str | None) -> None:
    """Store the key as 0600, or clear a stale one when the server runs without auth."""
    path = server_key_path(port)
    if not api_key:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{port}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.touch(mode=0o600, exist_ok=False)
        tmp.write_text(api_key)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def resolve_api_key(base_url: str) -> str | None:
    """Find the key for a Control Plane: saved session, then `LWSP_API_KEY`, then local key file.

    Saved keys are only returned for the exact server they belong to. When multiple saved
    sessions share the same URL (e.g. a stale local session on `:8000`), prefer the newest.
    """
    base = base_url.rstrip("/")
    for session in sorted(Session.list_sessions(), key=lambda s: s.created_at, reverse=True):
        if session.api_key and session.url == base:
            return session.api_key
    env_key = os.environ.get("LWSP_API_KEY", "").strip()
    if env_key:
        return env_key
    url = urlsplit(base)
    if url.hostname in ("127.0.0.1", "localhost", "::1") and url.port:
        try:
            return server_key_path(url.port).read_text().strip() or None
        except OSError:
            return None
    return None


def session_path(session_name: str) -> Path:
    d = config_dir() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{session_name}.json"


@dataclass
class Session:
    name: str
    provider: str
    machine_id: str
    model: str
    engine: str
    url: str  # of the control plane
    tmux_session: str = "lwsp-agent"
    work_dir: str = "/work"
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def started(cls, config: LaunchConfig, machine_id: str, url: str, **details: Any) -> Session:
        """Record a server that is now running, so later commands can find it."""
        session = cls(
            name=config.session, provider=config.compute.provider, machine_id=machine_id,
            model=config.model, engine=config.inference.engine, url=url.rstrip("/"), **details,
        )
        session.save()
        return session

    @property
    def control_url(self) -> str:
        return f"{self.url}/control"

    @property
    def chat_url(self) -> str:
        return f"{self.url}/chat"

    @property
    def openai_url(self) -> str:
        return f"{self.url}/v1"

    @property
    def api_key(self) -> str | None:
        return self.metadata.get("api_key") or None

    def browser_url(self, url: str) -> str:
        """Sign the browser in via URL fragment (never sent to proxies); JS stores & strips it."""
        return f"{url}#api_key={quote(self.api_key, safe='')}" if self.api_key else url

    def save(self) -> Path:
        p = session_path(self.name)
        tmp = p.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            tmp.touch(mode=0o600, exist_ok=False)
            tmp.write_text(json.dumps(asdict(self), indent=2))
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)
        return p

    @classmethod
    def load(cls, session_name: str) -> Session:
        p = session_path(session_name)
        if not p.exists():
            raise FileNotFoundError(f"No saved lwsp session named {session_name!r} at {p}")
        return cls(**json.loads(p.read_text()))

    @classmethod
    def list_sessions(cls) -> list[Session]:
        d = config_dir() / "sessions"
        if not d.exists():
            return []
        out: list[Session] = []
        for p in sorted(d.glob("*.json")):
            try:
                out.append(cls(**json.loads(p.read_text())))
            except Exception:
                pass
        return out

    def delete_file(self) -> None:
        session_path(self.name).unlink(missing_ok=True)
