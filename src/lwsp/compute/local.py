"""Run on this machine: a workstation with a GPU, a server you are logged in to, or anything with the mock engine."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

from lwsp.agent_state import build_resume_agent_cmd, restore_seed_archive
from lwsp.compute.base import ComputeProvider
from lwsp.compute.bootstrap import engine_log, require_runtime
from lwsp.compute.credentials import resolve_agent_oauth
from lwsp.compute.launching import emit_progress, provisioning
from lwsp.compute.remote import pack_saved_session
from lwsp.compute.session import Session
from lwsp.settings import LaunchConfig


def _wait_until_ready(
    proc: subprocess.Popen, base_url: str, log_path: Path, engine_log: Path, *, hint_every_s: float = 10.0
) -> None:
    """Wait for the server, showing its progress.

    There is no time limit here: the first launch may download the model, which can take any amount of time.
    The server itself gives up, and exits, if the engine takes too long to start.
    """
    started = time.time()
    shown, last_hint, next_hint = 0, "", time.monotonic() + hint_every_s
    with httpx.Client(timeout=3.0) as client:
        while True:
            exited = proc.poll() is not None
            text = log_path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
            complete = text[: text.rfind("\n") + 1].splitlines()
            for line in complete[shown:]:
                if line.startswith("[lwsp]"):
                    emit_progress(line.removeprefix("[lwsp]").strip())
            shown = len(complete)
            # An engine log from an earlier launch would be misleading.
            engine_text = ""
            if engine_log.is_file() and engine_log.stat().st_mtime >= started - 1:
                engine_text = engine_log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
            if exited:
                tails = ["\n".join(t.strip().splitlines()[-25:]) for t in (text, engine_text) if t.strip()]
                raise RuntimeError(
                    f"The local server stopped while starting (code {proc.returncode}). "
                    f"Full log: {log_path}\n" + "\n--- engine log ---\n".join(tails)
                )
            try:
                if client.get(f"{base_url}/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if time.monotonic() >= next_hint:
                next_hint = time.monotonic() + hint_every_s
                hint = next((s.strip()[:140] for s in reversed((engine_text or text).splitlines()) if s.strip()), "")
                if hint and hint != last_hint and not hint.startswith("[lwsp]"):
                    emit_progress(hint)
                    last_hint = hint
            time.sleep(0.5)


class LocalProvider(ComputeProvider):
    name = "local"

    def up(self, config: LaunchConfig) -> Session:
        oauth = resolve_agent_oauth(config)
        saved = pack_saved_session(config)
        engine, gpu = config.inference.engine, config.compute.gpu
        require_runtime(engine)

        work_dir = Path.cwd() / ".lwsp-work" / config.session
        work_dir.mkdir(parents=True, exist_ok=True)
        log_path = work_dir / "control_plane.log"
        agent = config.agent
        if saved is not None:
            with tempfile.TemporaryDirectory(prefix="lwsp-seed-") as tmp:
                archive = Path(tmp) / "seed.tar.gz"
                archive.write_bytes(saved)
                restored = restore_seed_archive(archive, work_dir=work_dir, agent=agent, resume_chat=config.resume_chat)
            if restored["chat_restored"]:
                agent = build_resume_agent_cmd(agent)

        url = f"http://127.0.0.1:{config.port}"
        env = os.environ | {"LWSP_URL": url}
        env.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        if gpu:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        server = config.server(work_dir=str(work_dir)).model_dump_json()
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "lwsp.server.runner", "--config", server],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        tmux_session = f"lwsp-{config.session}"
        created_tmux = False

        def rollback() -> None:
            try:
                if created_tmux:
                    subprocess.run(["tmux", "kill-session", "-t", f"={tmux_session}"], check=False)
            finally:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                except ProcessLookupError:
                    process.wait()
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()

        with provisioning(config.session, self.name, str(process.pid), rollback):
            emit_progress(f"Starting {engine} and the control plane on port {config.port}...")
            _wait_until_ready(process, url, log_path, Path(engine_log(engine)))
            if shutil.which("tmux"):
                command = "".join(f"unset {key}; " for key in oauth.drop_env_keys)
                if oauth.codex_auth_json_path is not None:
                    command += f"export CODEX_HOME={shlex.quote(str(oauth.codex_auth_json_path.parent))}; "
                command += f"export LWSP_URL={shlex.quote(url)}; exec {agent}"
                gpu_env = ["-e", f"CUDA_VISIBLE_DEVICES={gpu}"] if gpu else []
                subprocess.run(
                    ["tmux", "new-session", "-d", "-s", tmux_session, "-c", str(work_dir), *gpu_env, command], check=True
                )
                created_tmux = True
            details = {"pid": process.pid, "log_path": str(log_path)}
            if api_key := os.environ.get("LWSP_API_KEY", "").strip():
                details["api_key"] = api_key
            return Session.started(
                config, str(process.pid), url, tmux_session=tmux_session, work_dir=str(work_dir), metadata=details
            )

    def attach(self, session: Session) -> None:
        if not shutil.which("tmux"):
            raise RuntimeError(f"tmux is not installed, so no agent was started. Open a shell in {session.work_dir}")
        subprocess.run(["tmux", "attach", "-t", session.tmux_session], check=False)

    @staticmethod
    def _is_our_server(pid: int, work_dir: str) -> bool:
        """Whether this process is still the server we started; the system reuses process IDs."""
        found = subprocess.run(["ps", "-ww", "-p", str(pid), "-o", "args="], capture_output=True, text=True, check=False)
        folder = f'"work_dir":{json.dumps(work_dir, ensure_ascii=False)}' if work_dir else ""
        return found.returncode == 0 and "lwsp.server.runner" in found.stdout and folder in found.stdout

    def stop(self, session: Session) -> None:
        pid = int(session.metadata.get("pid") or 0)
        if pid > 0 and self._is_our_server(pid, session.work_dir):
            try:
                group = os.getpgid(pid)
                os.killpg(group, signal.SIGTERM)
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    os.kill(pid, 0)  # raises once it has exited
                    time.sleep(0.1)
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if shutil.which("tmux"):
            subprocess.run(["tmux", "kill-session", "-t", session.tmux_session], capture_output=True, check=False)
        session.delete_file()

    def read_logs(self, session: Session, *, source: str = "all", lines: int = 100) -> str:
        logs = {
            "control": ("control plane", Path(session.metadata.get("log_path", ""))),
            "engine": (f"{session.engine} engine", Path(engine_log(session.engine))),
        }
        return "\n\n".join(
            "\n".join([f"=== {title} ===", *path.read_text(encoding="utf-8", errors="ignore").splitlines()[-lines:]])
            for name, (title, path) in logs.items()
            if source in ("all", name) and path.is_file()
        )
