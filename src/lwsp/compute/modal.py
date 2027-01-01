"""Rent a GPU from Modal. Models are kept on a Modal volume between sessions."""

from __future__ import annotations

import base64
import contextlib
import shlex
import subprocess
from collections import deque
from typing import Any

from lwsp.compute.bootstrap import (
    DEFAULT_CUDA_BASE_IMAGE,
    SYSTEM_PACKAGES,
    prebaked_agent_setup_cmd,
    prebaked_venv_setup_cmd,
)
from lwsp.compute.launching import emit_progress, is_verbose, report_line, request_machine
from lwsp.compute.remote import Machine, RemoteProvider, attach_command, gpu_count
from lwsp.compute.session import Session
from lwsp.settings import LaunchConfig

_CHUNK = 1 << 20  # Modal accepts at most 2 MiB of input at a time


class ModalMachine(Machine):
    def __init__(self, sandbox: Any, **kwargs: Any):
        super().__init__(sandbox.object_id, **kwargs)
        self.sandbox = sandbox

    def run(self, command: str, *, timeout: int, stdin: str = "") -> tuple[int, str]:
        process = self.sandbox.exec("bash", "-c", command, timeout=timeout)
        for start in range(0, len(stdin), _CHUNK):
            process.stdin.write(stdin[start : start + _CHUNK])
            process.stdin.drain()
        process.stdin.write_eof()
        process.stdin.drain()
        output: deque[str] = deque(maxlen=5000)
        for line in process.stdout:
            output.append(line)
            report_line(line)
        code = process.wait()
        return code, "".join(output) + process.stderr.read()

    def upload(self, content: bytes, path: str) -> None:
        command = f"umask 077 && base64 -d > {shlex.quote(path)}"
        code, output = self.run(command, timeout=300, stdin=base64.b64encode(content).decode("ascii"))
        if code != 0:
            raise RuntimeError(f"Could not write {path} on the machine: {output}")

    def url(self, port: int) -> str:
        return self.sandbox.tunnels()[port].url

    def delete(self) -> None:
        self.sandbox.terminate()


class ModalProvider(RemoteProvider):
    name = "modal"

    def _image(self, modal: Any, config: LaunchConfig) -> Any:
        if config.compute.image:
            return modal.Image.from_registry(config.compute.image)
        image = (
            modal.Image.from_registry(DEFAULT_CUDA_BASE_IMAGE, add_python="3.12")
            .apt_install(*SYSTEM_PACKAGES)
            .pip_install("uv")
            .run_commands(prebaked_venv_setup_cmd(config.inference.engine))
        )
        # A separate layer, so changing the agent doesn't rebuild the engine.
        agent_layer = prebaked_agent_setup_cmd(config.agent)
        return image.run_commands(agent_layer) if agent_layer else image

    def create(self, config: LaunchConfig, env: dict[str, str]) -> Machine:
        import modal

        compute = config.compute
        app = modal.App.lookup(f"lwsp-{config.session}", create_if_missing=True)
        volume = modal.Volume.from_name(compute.cache_volume, create_if_missing=True)
        gpus = gpu_count(config)
        gpu = f"{compute.gpu or 'L4'}:{gpus}" if gpus else None
        emit_progress(f"Requesting a Modal {gpu or 'CPU machine'} (building the image takes a few minutes the first time)...")
        with modal.enable_output() if is_verbose() else contextlib.nullcontext():
            sandbox = request_machine(
                lambda: modal.Sandbox.create(
                    "sleep",
                    "infinity",
                    app=app,
                    image=self._image(modal, config),
                    gpu=gpu,
                    cpu=compute.cpu,
                    memory=compute.memory * 1024 if compute.memory else None,
                    timeout=compute.ttl * 60,
                    encrypted_ports=[config.port],
                    volumes={"/cache/hf": volume},
                    secrets=[modal.Secret.from_dict(env)],
                ),
                lambda created: created.terminate(),
            )
        return ModalMachine(sandbox)

    def find(self, machine_id: str) -> Machine:
        import modal

        return ModalMachine(modal.Sandbox.from_id(machine_id))

    def is_gone(self, session: Session) -> bool:
        import modal

        return modal.Sandbox.from_id(session.machine_id).poll() is not None

    def attach(self, session: Session) -> None:
        # `modal shell --cmd` doesn't start a shell by itself, so ask for one.
        command = f"bash -lc {shlex.quote(attach_command(session))}"
        subprocess.run(["modal", "shell", session.machine_id, "--cmd", command], check=False)
