import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from lwsp.cli import app
from lwsp.compute import Session
from lwsp.settings import GROUPS, options, resolve

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LWSP_CONFIG_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("OPENAI_API_KEY", "never-print-this")
    monkeypatch.setattr(
        "lwsp.compute.get_provider", Mock(side_effect=AssertionError("unexpected provider call"))
    )


def preview(*args):
    result = runner.invoke(app, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output
    assert "never-print-this" not in result.output
    return json.loads(result.output)


def test_default_profile_and_overrides():
    Path("lwsp.toml").write_text("""
[defaults]
profile = "small"
browser = false
attach = false
[defaults.compute]
provider = "modal"
memory = 16
cpu = 1
[defaults.inference]
mem_fraction = 0.7
context_length = 4096
[profiles.small]
model = "test"
agent = "codex --yolo"
[profiles.small.compute]
cpu = 4
[profiles.small.inference]
context_length = 1024
""")
    data = preview("config")
    assert data == preview("up", "--dry-run")
    assert data["session"] == "small"
    assert data["compute"]["memory"] == 16 and data["compute"]["cpu"] == 4
    assert data["inference"]["context_length"] == 1024
    assert data["inference"]["mem_fraction"] == 0.7
    changed = preview(
        "config",
        "--cpu",
        "2",
        "--agent",
        "claude",
        "--browser",
        "--attach",
        "--mem-fraction",
        "0.8",
        "--context-length",
        "8192",
    )
    assert changed["compute"]["cpu"] == 2 and changed["agent"] == "claude"
    assert changed["inference"]["mem_fraction"] == 0.8
    assert changed["inference"]["context_length"] == 8192
    assert changed["browser"] and changed["attach"]


def test_alternate_path_init_and_flag_only():
    assert runner.invoke(app, ["init", "--config", "other.toml"]).exit_code == 0
    original = Path("other.toml").read_bytes()
    assert runner.invoke(app, ["init", "--config", "other.toml"]).exit_code != 0
    assert Path("other.toml").read_bytes() == original
    listing = runner.invoke(app, ["profiles", "--config", "other.toml"])
    assert "* demo" in listing.output and "remote" in listing.output
    data = preview("up", "--config", "other.toml", "--profile", "remote", "--dry-run")
    assert data["session"] == "remote" and data["compute"]["provider"] == "daytona"
    Path("other.toml").rename("lwsp.toml")
    flags = preview("up", "test-model", "--provider", "local", "--engine", "mock", "--dry-run")
    assert flags["session"] == "lwsp-live" and "profile" not in flags
    assert preview("config", "other", "--profile", "demo")["model"] == "other"


@pytest.mark.parametrize(
    "text",
    [
        "[defaults",
        '[defaults]\nprofile="missing"',
        '[defaults]\napi_key="never-print-this"',
        '[profiles.bad.compute]\nmemory="16"',
        '[defaults]\nmodel="test"\n[defaults.compute]\nprovider="local"\ndisk=20',
        '[defaults]\nmodel="test"\n[defaults.inference]\nmem_fraction=2',
        '[defaults]\nmodel="test"\n[defaults.compute]\nprovider="daytona"\ngpu="XYZ"',
    ],
)
def test_invalid_config_rejected_before_provisioning(text):
    Path("lwsp.toml").write_text(text)
    result = runner.invoke(app, ["up"])
    assert result.exit_code == 2
    assert "never-print-this" not in result.output


def test_launch_attach_and_stop_resolve_same_session(monkeypatch):
    Path("lwsp.toml").write_text("""
[defaults]
profile = "main"
attach = false
browser = false
[profiles.main]
model = "test"
[profiles.other]
model = "other"
session = "custom"
""")
    provider = Mock()
    monkeypatch.setattr("lwsp.compute.get_provider", lambda _: provider)

    def provision(cfg):
        h = Session.started(cfg, "fake", "")
        h.save()
        return h

    provider.up.side_effect = provision
    for args, name in [([], "main"), (["--profile", "other"], "custom")]:
        for cmd in ["up", "attach", "stop"]:
            result = runner.invoke(app, [cmd, *args])
            assert result.exit_code == 0, result.output
            used = getattr(provider, cmd).call_args.args[0]
            assert (used.session if cmd == "up" else used.name) == name
    assert provider.attach.call_count == 2


def test_launch_says_which_profile_it_used(tmp_path):
    path = tmp_path / "lwsp.toml"
    path.write_text('[defaults]\nprofile = "a"\n[profiles.a]\nmodel = "x"\n[profiles.b]\nmodel = "y"\n')
    assert resolve(path, None, {}).profile_note.startswith("Profile: a (the default")
    assert resolve(path, "b", {}).profile_note == "Profile: b"
    note = resolve(path, None, {"model": "z"}).profile_note
    assert note.startswith("Profile: none") and "--profile a" in note
    path.write_text('[defaults]\nmodel = "x"\n')
    assert resolve(path, None, {}).profile_note is None


@pytest.mark.parametrize(
    ("engine", "gpus_gb", "weights_gb", "tp", "expected"),
    [
        ("sglang", [22.5], 8, 1, 0.7),
        ("sglang", [24], 8, 1, 0.7),
        ("sglang", [22.5, 22.5], 16, 2, 0.7),
        ("sglang", [22.5], 16, 1, 0.8),  # needs the room
        ("sglang", [48], 8, 1, 0.8),
        ("sglang", [], 8, 1, 0.8),  # GPU size unknown
        ("vllm", [22.5], 8, 1, 0.8),
    ],
)
def test_small_gpus_keep_room_for_large_edits(tmp_path, monkeypatch, engine, gpus_gb, weights_gb, tp, expected):
    from lwsp.server import runner as server
    from lwsp.types import GPUDeviceStatus, GPUStatus

    with open(tmp_path / "model.safetensors", "wb") as f:
        f.truncate(weights_gb * 1024**3)  # sparse: takes no disk space
    devices = [GPUDeviceStatus(index=i, total_mb=gb * 1024) for i, gb in enumerate(gpus_gb)]
    monkeypatch.setattr(server.GPUGuard, "snapshot", lambda self: GPUStatus(devices=devices))
    assert server._default_mem_fraction(engine, str(tmp_path), tp) == expected


def test_every_setting_has_a_flag_and_a_key_that_agree(tmp_path):
    """Give each setting through lwsp.toml and through its flag. Both must give the same launch."""
    samples = {str: "x", int: 2, float: 0.5}
    special = {"provider": "daytona", "engine": "vllm", "gpu": "H100", "session": "other", "plugins": "harbor"}
    for option in options():
        value = not option.default if option.type is bool else special.get(option.name, samples[option.type])
        listed = [value] if option.many else value
        context = {"use_image_engine": ["--image", "x"], "plugins": []}.get(option.name, [])
        provider = [] if option.name == "provider" else ["--provider", (option.only or ("daytona",))[-1]]
        plugins = '[plugins.harbor]\nenv = "modal"\n'
        table = f"[defaults.{option.group}]" if option.group else "[defaults]"
        path = tmp_path / "lwsp.toml"
        model = "" if option.name == "model" else '[defaults]\nmodel = "m"\n'
        head = model if option.group else (model or "[defaults]\n")
        path.write_text(f"{head}{table if option.group else ''}\n{option.name} = {json.dumps(listed)}\n{plugins}")
        from_file = preview("config", "--config", path, *context, *provider)
        path.write_text(plugins)
        named = ["x"] if option.name == "model" else ["m"]
        flag = [option.flag if value else option.off_flag] if option.type is bool else [f"{option.flag}={value}"]
        from_flag = preview("config", *named, "--config", path, *context, *provider, *([] if option.name == "model" else flag))
        assert from_file == from_flag, option.key
        shown = from_flag[option.group] if option.group else from_flag
        assert shown[option.name] == listed, option.key


def test_a_launch_can_be_repeated_from_its_flags():
    flags = {"provider": "daytona", "gpu": "H100", "disk": 90, "engine": "vllm", "lora_slots": 2, "browser": False,
             "engine_args": ["--enforce-eager", "x"], "agent": "codex --yolo", "session": "s", "memory": 64}
    launch = resolve(None, None, {"model": "m", **flags})
    args = launch.as_flags()
    assert "--engine-arg=--enforce-eager" in args and "--no-browser" in args
    assert preview("config", "m", *args) == json.loads(launch.preview())


def test_help_shows_every_setting():
    for command, groups in (("up", GROUPS), ("config", GROUPS), ("serve", ["inference"])):
        shown = runner.invoke(app, [command, "--help"], env={"COLUMNS": "200"}).output
        for option in options(*groups):
            if option.name != "model":
                assert option.flag in shown, (command, option.flag)


def test_the_docs_list_every_setting_and_command():
    path = Path(__file__).parents[1] / "website" / "reference.py"
    spec = importlib.util.spec_from_file_location("reference", path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    for page in reference.PAGES:
        now, wanted = reference.updated(page)
        assert now == wanted, "Run `uv run python website/reference.py`"
