"""Rent a GPU from Daytona. Each session downloads its model again."""

from __future__ import annotations

import shlex
import subprocess
from typing import Any

from lwsp.compute.bootstrap import (
    DEFAULT_CUDA_BASE_IMAGE,
    SYSTEM_PACKAGES,
    prebaked_agent_setup_cmd,
    prebaked_venv_setup_cmd,
)
from lwsp.compute.launching import emit_progress, report_line, request_machine
from lwsp.compute.remote import Machine, RemoteProvider, attach_command, gpu_count
from lwsp.compute.session import Session
from lwsp.errors import LaunchError
from lwsp.settings import LaunchConfig


def gpu_type(name: str) -> Any:
    """Daytona's own value for a GPU name. The SDK accepts any name and turns unknown ones into a placeholder."""
    from daytona import GpuType

    known = [gpu for gpu in GpuType if gpu.name != "UNKNOWN_DEFAULT_OPEN_API"]
    for gpu in known:
        if gpu.value == name.upper():
            return gpu
    raise ValueError(f"Daytona has no GPU called {name!r}. Choose one of: {', '.join(gpu.value for gpu in known)}")


class DaytonaMachine(Machine):
    def __init__(self, client: Any, sandbox: Any, *, ttl: int = 360, **kwargs: Any):
        # Daytona's volumes can't rename, append or link files, which Hugging Face downloads need
        super().__init__(str(sandbox.id), hf_home="/root/.cache/huggingface", keeps_cache=False, **kwargs)
        self.client, self.sandbox, self.ttl = client, sandbox, ttl

    def run(self, command: str, *, timeout: int) -> tuple[int, str]:
        result = self.sandbox.process.exec(f"bash -c {shlex.quote(command)}", timeout=timeout)
        output = str(result.result or "")
        for line in output.splitlines():
            report_line(line)
        return int(result.exit_code or 0), output

    def upload(self, content: bytes, path: str) -> None:
        self.sandbox.fs.upload_file(content, path)
        self.run(f"chmod 600 {shlex.quote(path)}", timeout=30)

    def url(self, port: int) -> str:
        # The plain link takes our `Authorization` header for a Daytona login and refuses it. A signed one lets it through.
        return self.sandbox.create_signed_preview_url(port, expires_in_seconds=self.ttl * 60).url.rstrip("/")

    def delete(self) -> None:
        self.client.delete(self.sandbox)


class DaytonaProvider(RemoteProvider):
    name = "daytona"

    def _client(self) -> Any:
        from daytona import Daytona

        return Daytona()

    def _image(self, config: LaunchConfig) -> Any:
        from daytona import Image

        if config.compute.image:
            return config.compute.image
        image = Image.base(DEFAULT_CUDA_BASE_IMAGE).run_commands(
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y "
            f"{' '.join(SYSTEM_PACKAGES)} && rm -rf /var/lib/apt/lists/* "
            "&& curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh"
        ).run_commands(prebaked_venv_setup_cmd(config.inference.engine))
        # A separate layer, so changing the agent doesn't rebuild the engine.
        agent_layer = prebaked_agent_setup_cmd(config.agent)
        return image.run_commands(agent_layer) if agent_layer else image

    def create(self, config: LaunchConfig, env: dict[str, str]) -> Machine:
        from daytona import CreateSandboxFromImageParams, Resources

        compute = config.compute
        if compute.ttl > 24 * 60:
            raise LaunchError("Daytona's addresses work for at most 24 hours, so use --ttl 1440 or less")
        client = self._client()
        gpus = gpu_count(config)
        params = CreateSandboxFromImageParams(
            image=self._image(config),
            env_vars=env,
            resources=Resources(
                gpu=gpus or None,
                gpu_type=gpu_type(compute.gpu) if compute.gpu else None,
                cpu=compute.cpu,
                memory=compute.memory,
                disk=compute.disk,
            ),
            ttl_minutes=compute.ttl,
            auto_stop_interval=0,  # otherwise a machine whose agent works quietly for 15 minutes is stopped
            ephemeral=gpus > 0,  # Daytona requires this for GPUs: stopping the machine deletes it
        )
        emit_progress(f"Requesting a Daytona {compute.gpu or 'GPU' if gpus else 'CPU machine'}...")
        sandbox = request_machine(lambda: client.create(params, timeout=900), client.delete)
        return DaytonaMachine(client, sandbox, ttl=compute.ttl)

    def find(self, machine_id: str) -> Machine:
        client = self._client()
        return DaytonaMachine(client, client.get(machine_id))

    def is_gone(self, session: Session) -> bool:
        self._client().get(session.machine_id)  # raises a NotFound error once deleted
        return False

    def attach(self, session: Session) -> None:
        try:
            token = self._client().get(session.machine_id).create_ssh_access().token
        except Exception:
            subprocess.run(["daytona", "ssh", session.machine_id], check=False)
            return
        subprocess.run(["ssh", "-t", f"{token}@ssh.app.daytona.io", attach_command(session)], check=False)
