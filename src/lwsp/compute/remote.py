"""The steps every rented machine needs: copy files in, run the setup script, save the session."""

from __future__ import annotations

import abc
import shlex
import tempfile
from pathlib import Path
from typing import Any

from lwsp.agent_state import prepare_seed_archive
from lwsp.compute.base import ComputeProvider
from lwsp.compute.bootstrap import (
    SEED_ARCHIVE,
    SETUP_TIMEOUT_S,
    TMUX_SESSION,
    build_bootstrap_script,
    log_tail_cmd,
)
from lwsp.compute.credentials import collect_forwarded_env, resolve_agent_oauth
from lwsp.compute.launching import emit_progress, forget_when_stopped, provisioning
from lwsp.compute.session import Session
from lwsp.errors import LaunchError
from lwsp.settings import LaunchConfig

_SCRIPT = "/tmp/lwsp_bootstrap.sh"
_CODEX_AUTH = "/tmp/.lwsp_codex_auth.json"
_INSTALL_CODEX_AUTH = (
    f'umask 077 && mkdir -p "$HOME/.codex" && mv {_CODEX_AUTH} "$HOME/.codex/auth.json" '
    '&& chmod 700 "$HOME/.codex" && chmod 600 "$HOME/.codex/auth.json"'
)


def gpu_count(config: LaunchConfig) -> int:
    """GPUs to rent. The mock engine gets none unless you ask for one."""
    compute = config.compute
    return compute.gpu_count or (0 if config.inference.engine == "mock" and not compute.gpu else 1)


def pack_saved_session(config: LaunchConfig) -> bytes | None:
    """The session given with `--from`, ready to upload. Checked here, before any machine is rented."""
    source = config.resume_from
    if source is None:
        return None
    if source.is_file() and source.suffix == ".safetensors":
        raise ValueError(
            "Use --with [TAG=]delta.safetensors to put a single delta on top of the base model; "
            "--from resumes a whole downloaded session, a folder or .tar.gz."
        )
    with tempfile.TemporaryDirectory(prefix="lwsp-seed-") as tmp:
        archive = Path(tmp) / "seed.tar.gz"
        prepare_seed_archive(source, archive, ref=config.resume_ref, include_agent_state=config.resume_chat)
        return archive.read_bytes()


class Machine(abc.ABC):
    """A rented machine, reduced to what a launch needs from it."""

    def __init__(self, machine_id: str, *, hf_home: str = "/cache/hf", keeps_cache: bool = True, details: dict[str, Any] | None = None):
        self.id = machine_id
        self.hf_home = hf_home
        self.keeps_cache = keeps_cache  # `hf_home` is on a volume that outlives the machine
        self.details = details or {}  # saved with the session

    @abc.abstractmethod
    def run(self, command: str, *, timeout: int) -> tuple[int, str]:
        """Run a shell command, reporting its output with `report_line`. Returns its exit code and output."""

    @abc.abstractmethod
    def upload(self, content: bytes, path: str) -> None:
        """Write a file that only its owner can read."""

    @abc.abstractmethod
    def url(self, port: int) -> str:
        """The public address of a port."""

    @abc.abstractmethod
    def delete(self) -> None:
        """Shut the machine down for good."""


class RemoteProvider(ComputeProvider):
    @abc.abstractmethod
    def create(self, config: LaunchConfig, env: dict[str, str]) -> Machine:
        """Rent a machine that has `env` set."""

    @abc.abstractmethod
    def find(self, machine_id: str) -> Machine:
        """A machine that was rented earlier."""

    def up(self, config: LaunchConfig) -> Session:
        oauth = resolve_agent_oauth(config)
        saved = pack_saved_session(config)
        env = collect_forwarded_env(config, oauth=oauth)
        machine = self.create(config, env)
        with provisioning(config.session, self.name, machine.id, machine.delete):
            if oauth.codex_auth_json_path is not None:
                emit_progress("Copying your Codex sign-in to the machine...")
                machine.upload(oauth.codex_auth_json_path.read_bytes(), _CODEX_AUTH)
                self._check(machine.run(_INSTALL_CODEX_AUTH, timeout=60), "Could not copy the Codex sign-in")
            if saved is not None:
                emit_progress(f"Uploading the saved session ({len(saved) // 1024} KB)...")
                machine.upload(saved, SEED_ARCHIVE)

            emit_progress(f"Machine {machine.id} is up; starting {config.inference.engine}...")
            script = build_bootstrap_script(
                config,
                hf_home=machine.hf_home,
                cache_dir=f"{machine.hf_home}/.lwsp-cache" if machine.keeps_cache else "",
                prebaked=not config.compute.image,
                resuming=saved is not None,
            )
            machine.upload(script.encode(), _SCRIPT)  # too long for a command line
            self._check(machine.run(f"exec bash -l {_SCRIPT} </dev/null", timeout=SETUP_TIMEOUT_S), "Setup failed")
            return Session.started(
                config, machine.id, machine.url(config.port), metadata={"api_key": env["LWSP_API_KEY"], **machine.details}
            )

    def _check(self, result: tuple[int, str], problem: str) -> None:
        code, output = result
        if code != 0:
            raise LaunchError(f"{problem} on {self.name} (exit code {code}):\n{output[-2000:]}")

    def stop(self, session: Session) -> None:
        with forget_when_stopped(session):
            self.find(session.machine_id).delete()

    def read_logs(self, session: Session, *, source: str = "all", lines: int = 100) -> str:
        return self.find(session.machine_id).run(log_tail_cmd(session.engine, source=source, lines=lines), timeout=30)[1]


def attach_command(session: Session) -> str:
    """Shell command that joins the agent's tmux session, or opens a new one if the agent has quit."""
    name = shlex.quote(session.tmux_session or TMUX_SESSION)
    return f"cd {shlex.quote(session.work_dir)} 2>/dev/null; tmux attach -t {name} || tmux new -s {name}"
