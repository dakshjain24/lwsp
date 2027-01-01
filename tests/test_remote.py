"""Renting machines from Modal and Daytona, with both SDKs replaced by fakes."""

from __future__ import annotations

import base64
import enum
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from daytona import Image
from typer.testing import CliRunner

from lwsp.cli import app
from lwsp.compute import Session, get_provider
from lwsp.compute import modal as modal_provider
from lwsp.compute.bootstrap import prebaked_agent_setup_cmd, prebaked_venv_setup_cmd
from lwsp.compute.launching import progress_context, provisioning
from lwsp.compute.session import config_dir
from lwsp.errors import LaunchError
from lwsp.store.format import encode_patch_to_file
from lwsp.store.store import DeltaStore
from lwsp.types import rows
from tests.helpers import launch_config, make_model, store_edit

SCRIPT, SEED, CODEX = "/tmp/lwsp_bootstrap.sh", "/tmp/lwsp_seed.tar.gz", "/tmp/.lwsp_codex_auth.json"


class FakeModal:
    """Records each command and what was written to it."""

    def __init__(self, monkeypatch, *, output: tuple[str, ...] = (), code: int = 0):
        self.sdk = Mock()
        self.commands: list[tuple[str, str]] = []
        sandbox = self.sandbox = self.sdk.Sandbox.create.return_value
        self.sdk.Sandbox.from_id.return_value = sandbox
        sandbox.object_id = "sb-1"
        sandbox.tunnels.return_value = {8000: Mock(url="https://demo.modal.host")}

        def execute(_bash, _c, command, timeout):
            process = Mock(stdout=iter(output))
            process.stderr.read.return_value = ""
            process.wait.return_value = code if SCRIPT in command and "bash -l" in command else 0
            process.stdin.write_eof.side_effect = lambda: self.commands.append(
                (command, "".join(call.args[0] for call in process.stdin.write.call_args_list))
            )
            assert timeout > 0
            return process

        sandbox.exec.side_effect = execute
        monkeypatch.setitem(sys.modules, "modal", self.sdk)

    def uploads(self) -> dict[str, bytes]:
        return {
            command.rsplit(" ", 1)[1]: base64.b64decode(text) for command, text in self.commands if "base64 -d" in command
        }


class FakeDaytona:
    def __init__(self, monkeypatch, *, output: str = "", code: int = 0):
        self.client = Mock()
        self.sandbox = self.client.create.return_value
        self.client.get.return_value = self.sandbox
        self.sandbox.id = "sandbox-id"
        self.sandbox.create_signed_preview_url.return_value.url = "https://demo.daytona.host"
        self.sandbox.process.exec.side_effect = lambda command, timeout: SimpleNamespace(
            exit_code=code if "bash -l" in command else 0, result=output
        )
        sdk = SimpleNamespace(
            CreateSandboxFromImageParams=SimpleNamespace, Resources=SimpleNamespace,
            Image=Image, Daytona=lambda: self.client,
            GpuType=enum.Enum("GpuType", {"H100": "H100", "UNKNOWN_DEFAULT_OPEN_API": "11184809"}),
        )
        monkeypatch.setitem(sys.modules, "daytona", sdk)

    def uploads(self) -> dict[str, bytes]:
        return {call.args[1]: call.args[0] for call in self.sandbox.fs.upload_file.call_args_list}


FAKES = {"modal": FakeModal, "daytona": FakeDaytona}


def records() -> list[Path]:
    return list((config_dir() / "provisioning").glob("*.json"))


def test_modal_settings_image_and_attach(monkeypatch) -> None:
    fake = FakeModal(monkeypatch)
    provider = get_provider("modal")
    provider.up(launch_config(cpu=8, memory=64, gpu="H100", gpu_count=2, ttl=30))
    asked = fake.sdk.Sandbox.create.call_args.kwargs
    assert asked["gpu"] == "H100:2" and asked["memory"] == 65536 and asked["cpu"] == 8 and asked["timeout"] == 1800
    # The server gets the same key that the saved session uses
    key = fake.sdk.Secret.from_dict.call_args.args[0]["LWSP_API_KEY"]
    saved = Session.load("lwsp-live")
    assert len(key) >= 32 and saved.api_key == key and saved.url == "https://demo.modal.host"

    fake.sdk.Image.from_registry.assert_called_once_with("nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.12")
    layers = fake.sdk.Image.from_registry.return_value.apt_install.return_value.pip_install.return_value.run_commands
    assert "sglang[all]" in layers.call_args.args[0] and "uv venv --python 3.12 /opt/lwsp-venv" in layers.call_args.args[0]
    assert "@anthropic-ai/claude-code" in layers.return_value.run_commands.call_args.args[0]  # a layer of its own

    script = fake.uploads()[SCRIPT].decode()
    assert "PREBAKED=1" in script and "CACHE_DIR=/cache/hf/.lwsp-cache" in script
    assert fake.commands[-1][0] == f"exec bash -l {SCRIPT} </dev/null"

    # `modal shell` splits the command itself and starts no shell
    attached = Mock()
    monkeypatch.setattr(modal_provider.subprocess, "run", attached)
    provider.attach(saved)
    command = attached.call_args.args[0]
    assert command[:4] == ["modal", "shell", "sb-1", "--cmd"]
    shell = shlex.split(command[4])
    assert shell[:2] == ["bash", "-lc"] and "tmux attach -t lwsp-agent || tmux new -s lwsp-agent" in shell[2]


def test_modal_uploads_large_files_in_parts(monkeypatch) -> None:
    fake = FakeModal(monkeypatch)
    machine = get_provider("modal").find("sb-1")
    content = bytes(range(256)) * 12_000
    machine.upload(content, "/tmp/big")
    assert fake.uploads()["/tmp/big"] == content
    process = Mock(stdout=iter(()))
    process.stderr.read.return_value = ""
    process.wait.return_value = 0
    fake.sandbox.exec.side_effect = None
    fake.sandbox.exec.return_value = process
    machine.upload(content, "/tmp/big")
    assert max(len(call.args[0]) for call in process.stdin.write.call_args_list) <= 2**20  # Modal's limit is 2 MiB


def test_modal_shows_progress_and_reads_logs(monkeypatch) -> None:
    fake = FakeModal(monkeypatch, output=("[lwsp] Installing lwsp (vllm)...\n", "plain noise line\n"))
    said: list[str] = []
    provider = get_provider("modal")
    with progress_context(said.append, verbose=False):
        session = provider.up(launch_config(engine="vllm", agent="bash"))
    assert any("Installing lwsp (vllm)..." in line for line in said) and not any("noise" in line for line in said)
    assert "plain noise line" in provider.read_logs(session, source="engine", lines=20)
    assert "tail -n 20 /tmp/lwsp_vllm.log" in fake.commands[-1][0]


def test_daytona_settings(monkeypatch) -> None:
    fake = FakeDaytona(monkeypatch)
    get_provider("daytona").up(
        launch_config(provider="daytona", engine="sglang", gpu="H100", gpu_count=1, cpu=12, memory=128, disk=200,
                      image="lmsysorg/sglang:qwen4", use_image_engine=True, ttl=120, agent="codex --yolo")
    )
    asked = fake.client.create.call_args.args[0]
    resources = vars(asked.resources)
    assert resources.pop("gpu_type").value == "H100"
    assert resources == {"gpu": 1, "cpu": 12, "memory": 128, "disk": 200}
    assert asked.image == "lmsysorg/sglang:qwen4" and asked.ttl_minutes == 120
    fake.sandbox.create_signed_preview_url.assert_called_once_with(8000, expires_in_seconds=120 * 60)
    # Daytona refuses GPUs otherwise, and stopping when idle would delete such a machine with its edits
    assert asked.ephemeral is True and asked.auto_stop_interval == 0
    script = fake.uploads()[SCRIPT].decode()
    assert "exec codex --yolo" in script and "USE_IMAGE_ENGINE=1" in script and "PREBAKED=''" in script


def test_mock_rents_no_gpu_and_every_machine_ends(monkeypatch) -> None:
    modal, daytona = FakeModal(monkeypatch), FakeDaytona(monkeypatch)
    for provider in ("modal", "daytona"):
        get_provider(provider).up(launch_config(provider=provider, engine="mock"))
    asked = modal.sdk.Sandbox.create.call_args.kwargs
    assert asked["gpu"] is None and asked["timeout"] == 360 * 60
    asked = daytona.client.create.call_args.args[0]
    assert asked.resources.gpu is None and asked.ephemeral is False and asked.ttl_minutes == 360


def test_daytona_image_and_model_folder(monkeypatch) -> None:
    fake = FakeDaytona(monkeypatch)
    get_provider("daytona").up(launch_config(provider="daytona", engine="vllm", agent="codex --yolo"))
    asked = fake.client.create.call_args.args[0]
    dockerfile = asked.image.dockerfile()
    assert "FROM nvidia/cuda:12.8.0-devel-ubuntu24.04" in dockerfile and "ninja-build" in dockerfile
    assert prebaked_venv_setup_cmd("vllm") in dockerfile and prebaked_agent_setup_cmd("codex --yolo") in dockerfile
    script = fake.uploads()[SCRIPT].decode()
    assert "HF_HOME=/root/.cache/huggingface" in script and "CACHE_DIR=''" in script


def test_daytona_attach_makes_a_new_ssh_token(monkeypatch) -> None:
    fake = FakeDaytona(monkeypatch)
    session = get_provider("daytona").up(launch_config(provider="daytona"))
    assert "token" not in str(session.metadata)
    fake.sandbox.create_ssh_access.return_value.token = "short-lived"
    attached = Mock()
    monkeypatch.setattr("lwsp.compute.daytona.subprocess.run", attached)
    get_provider("daytona").attach(session)
    assert attached.call_args.args[0][:3] == ["ssh", "-t", "short-lived@ssh.app.daytona.io"]


@pytest.mark.parametrize("name", FAKES)
def test_a_failed_setup_deletes_the_machine(monkeypatch, name: str) -> None:
    fake = FAKES[name](monkeypatch, output="agent failed", code=1)
    with pytest.raises(RuntimeError, match="agent failed"):
        get_provider(name).up(launch_config(provider=name))
    deleted = fake.sandbox.terminate if name == "modal" else fake.client.delete
    deleted.assert_called_once()
    assert not records() and not Session.list_sessions()


@pytest.mark.parametrize("error", [OSError("offline"), KeyboardInterrupt()])
def test_a_failed_cleanup_keeps_a_record_of_the_machine(error: BaseException) -> None:
    raised = KeyboardInterrupt if isinstance(error, KeyboardInterrupt) else TimeoutError
    with pytest.raises(raised) as failure, provisioning("s", "modal", "sb-id", Mock(side_effect=error)):
        raise TimeoutError("bootstrap")
    assert any("sb-id" in note for note in failure.value.__notes__)
    (record,) = records()
    assert '"machine_id": "sb-id"' in record.read_text()


@pytest.mark.parametrize("name", FAKES)
def test_codex_sign_in_is_copied_and_the_key_is_not(tmp_path: Path, monkeypatch, name: str) -> None:
    auth = tmp_path / "auth.json"
    auth.write_text('{"tokens": {"access_token": "tok-xyz"}}\n')
    monkeypatch.setenv("CODEX_AUTH_JSON_PATH", str(auth))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-api")
    fake = FAKES[name](monkeypatch)
    get_provider(name).up(launch_config(provider=name, agent="codex", oauth=True))
    assert fake.uploads()[CODEX] == auth.read_bytes()
    sent = fake.sdk.Secret.from_dict.call_args.args[0] if name == "modal" else fake.client.create.call_args.args[0].env_vars
    assert "OPENAI_API_KEY" not in sent and "tok-xyz" not in fake.uploads()[SCRIPT].decode()


@pytest.mark.parametrize("name", FAKES)
def test_a_saved_session_is_uploaded(tmp_path: Path, monkeypatch, name: str) -> None:
    make_model(tmp_path / "model")
    store = DeltaStore(tmp_path / "model", tmp_path / "saved" / "ckpts", model_id="Qwen/Fake-8B")
    patch = encode_patch_to_file({"lm_head.weight": rows([2], torch.ones((1, 16)))}, tmp_path / "p.safetensors")
    store_edit(store, patch_path=patch)
    store.tag("v1")
    fake = FAKES[name](monkeypatch)
    launch = launch_config("Qwen/Fake-8B", provider=name, resume_from=tmp_path / "saved", resume_ref="v1")
    get_provider(name).up(launch)
    assert fake.uploads()[SEED].startswith(b"\x1f\x8b") and f"SEED_ARCHIVE={SEED}" in fake.uploads()[SCRIPT].decode()

    delta = launch_config("Qwen/Fake-8B", provider=name, resume_from=patch)
    with pytest.raises(ValueError, match="Use --with"):  # before anything is rented
        get_provider(name).up(delta)


def test_scripts_parse_with_real_settings(monkeypatch) -> None:
    fake = FakeModal(monkeypatch)
    get_provider("modal").up(launch_config(agent="agy", plugins=[], engine_args=["--x='a b'"]))
    subprocess.run(["bash", "-n"], input=fake.uploads()[SCRIPT], check=True)


def test_tests_cannot_reach_real_accounts():
    import modal

    with pytest.raises(modal.exception.Error, match="(?i)token"):
        modal.App.lookup("anything", create_if_missing=True)


def test_a_refusal_from_the_provider_is_shown_without_a_traceback(monkeypatch) -> None:
    result = CliRunner().invoke(app, ["up", "demo", "--provider", "modal", "--agent", "bash", "--no-attach", "--no-browser"])
    assert result.exit_code == 1 and "Error: " in result.output and "token" in result.output.lower()
    assert isinstance(result.exception, SystemExit) and records() == []


def test_daytona_refuses_a_session_longer_than_its_addresses_last(monkeypatch) -> None:
    fake = FakeDaytona(monkeypatch)
    with pytest.raises(LaunchError, match="24 hours"):
        get_provider("daytona").up(launch_config(provider="daytona", ttl=1441))
    fake.client.create.assert_not_called()
