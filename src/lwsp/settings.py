"""Every setting of a session, each defined once.

The checks on `lwsp.toml`, the command line flags, their help text and the table in the docs all come from
the fields below. To add a setting, add a field.
"""

from __future__ import annotations

import shlex
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError, model_validator

from lwsp.errors import explain
from lwsp.plugins import load_plugins
from lwsp.types import DEFAULT_LORA_RANK, DEFAULT_MAX_LOSS, MAX_LORA_RANK

Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")]
PluginSettings = dict[str, dict[str, Any]]
DEFAULT_SESSION = "lwsp-live"
RENTED = ("modal", "daytona")


def setting(default: Any, help: str, *, short: str = "", flag: str = "", only: tuple[str, ...] = (), **checks: Any) -> Any:
    """A setting. `flag` is needed only if it isn't the field's name; `only` lists the providers that support it."""
    return Field(default, description=help, json_schema_extra={"short": short, "flag": flag, "only": list(only)}, **checks)


class Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1, hide_input_in_errors=True
    )


class Compute(Settings):
    """Where the session runs."""

    provider: Literal["modal", "daytona", "local"] = setting(
        "modal", "Where to run: a GPU rented from Modal or Daytona, or this machine", short="-p"
    )
    gpu: str | None = setting(
        None, "GPU type, such as L4 or H100 (Modal's default is L4). On local: CUDA device IDs, such as 0,1", short="-g"
    )
    gpu_count: PositiveInt | None = setting(None, "Number of GPUs", only=RENTED)
    cpu: PositiveInt | None = setting(None, "CPU cores", only=RENTED)
    memory: PositiveInt | None = setting(None, "RAM in GiB", only=RENTED)
    disk: PositiveInt | None = setting(None, "Disk in GiB", only=("daytona",))
    ttl: PositiveInt = setting(360, "Shut the machine down after this many minutes. Unsaved edits are lost", only=RENTED)
    image: str | None = setting(None, "Container image to use instead of the one lwsp builds", only=RENTED)
    use_image_engine: bool = setting(False, "Use the engine already installed in `image`", only=RENTED)
    cache_volume: str = setting("lwsp-hf-cache", "Volume that keeps downloaded models between sessions", only=("modal",))


class Inference(Settings):
    """How the model is served."""

    engine: Literal["sglang", "vllm", "mock"] = setting(
        "sglang", "Inference engine. mock needs no GPU and gives fake replies, for testing", short="-e"
    )
    dtype: str = setting("auto", "Number format to load the model in, such as bfloat16")
    context_length: PositiveInt | None = setting(
        None, "Longest request in tokens. Unset: the longest the model supports and the GPU can hold"
    )
    mem_fraction: float | None = setting(
        None, "Share of GPU memory the engine reserves. Unset: 0.8, or 0.7 for SGLang on GPUs up to 24 GB if the model fits",
        gt=0, le=1,
    )
    tp_size: PositiveInt | None = setting(None, "Number of GPUs to split the model over. Unset: all of them")
    max_loss: float = setting(
        DEFAULT_MAX_LOSS, "Refuse an edit when rounding would remove more than this share of it, from 0 to 1", ge=0, le=1
    )
    lora_slots: int = setting(0, "How many versions can be served as LoRAs next to the live one", ge=0)
    lora_rank: int = setting(DEFAULT_LORA_RANK, "Highest rank a served LoRA may have", ge=1, le=MAX_LORA_RANK)
    engine_args: list[str] = setting(
        [], "Extra argument for the engine itself, such as --engine-arg=--enable-metrics", flag="engine-arg"
    )


class Profile(Settings):
    """The settings of one session."""

    model: str | None = setting(None, "Hugging Face model ID or local folder, such as Qwen/Qwen3-8B")
    agent: str = setting("claude", "Command that starts the coding agent, such as codex or 'claude --model opus'", short="-a")
    session: Name | None = setting(None, "Name of the session. Unset: the profile's name", short="-s")
    port: int = setting(8000, "Port of the control plane", ge=1, le=65535)
    browser: bool = setting(True, "Open the control page in your browser")
    attach: bool = setting(True, "Connect your terminal to the agent")
    oauth: bool = setting(False, "Sign the agent in with your account instead of an API key")
    plugins: list[Name] = setting([], "Plugin to turn on, such as harbor", flag="plugin")
    forward_env: list[str] = setting(
        [], "Extra environment variable to send to the machine. The agent's own keys and HF_TOKEN are always sent"
    )
    compute: Compute = Field(default_factory=Compute)
    inference: Inference = Field(default_factory=Inference)


GROUPS: dict[str, type[Settings]] = {"": Profile, "compute": Compute, "inference": Inference}


class Imports(Settings):
    """Trained checkpoints to put on top of the base model at launch, from `--with`."""

    checkpoints: list[tuple[str, str]] = []  # (tag, source)
    rank: PositiveInt | None = None
    atol: float = Field(0.0, ge=0)
    max_loss: float = Field(1.0, ge=0, le=1)


class ServerConfig(Settings):
    """What the server needs to know. The launcher passes it to the machine as JSON."""

    model: str
    work_dir: str
    host: str = "127.0.0.1"
    port: int = 8000
    engine_port: int = 30000
    require_api_key: bool = False
    inference: Inference = Field(default_factory=Inference)
    plugin_settings: PluginSettings = {}
    imports: Imports = Field(default_factory=Imports)


class LaunchConfig(Profile):
    """One launch: the settings after combining `lwsp.toml` with the flags, and what applies to this launch only."""

    model: str
    session: Name = DEFAULT_SESSION
    plugin_settings: PluginSettings = {}
    resume_from: Path | None = None
    resume_ref: str | None = None
    resume_chat: bool = True
    imports: Imports = Field(default_factory=Imports)
    profile: str | None = None
    profile_note: str | None = None  # which profile was used and why, if there are any

    @model_validator(mode="after")
    def _check(self) -> LaunchConfig:
        compute = self.compute
        for option in options("compute"):
            if option.only and compute.provider not in option.only and getattr(compute, option.name) != option.default:
                raise ValueError(f"{option.flag} is unavailable on {compute.provider}")
        if compute.use_image_engine and not compute.image:
            raise ValueError("--use-image-engine requires --image")
        if compute.provider == "local" and compute.gpu and not all(
            part.isdigit() or part.startswith(("GPU-", "MIG-")) for part in compute.gpu.split(",")
        ):
            raise ValueError("On local, --gpu expects CUDA device IDs, such as 0 or 0,1")
        if compute.provider == "modal" and compute.gpu_count and ":" in (compute.gpu or ""):
            raise ValueError("Give the number of GPUs with --gpu-count or in --gpu, not both")
        if not shlex.split(self.agent):
            raise ValueError("The agent command cannot be empty")
        return self

    def server(self, *, work_dir: str, **options: Any) -> ServerConfig:
        return ServerConfig(
            model=self.model, work_dir=work_dir, port=self.port, inference=self.inference,
            plugin_settings=self.plugin_settings, imports=self.imports, **options,
        )

    def preview(self) -> str:
        """The settings as JSON, without what applies to this launch only."""
        shown = {"profile", "plugin_settings", *Profile.model_fields}
        return self.model_dump_json(include=shown, exclude_none=True, indent=2)

    def as_flags(self) -> list[str]:
        """The flags that give the same settings again. Plugin settings still come from `lwsp.toml`."""
        flags = []
        for option in options():
            value = getattr(getattr(self, option.group) if option.group else self, option.name)
            if option.name == "model" or value == option.default and option.name not in ("provider", "engine", "agent"):
                continue
            if isinstance(value, bool):
                flags.append(option.flag if value else option.off_flag)
                continue
            for item in map(str, value if isinstance(value, list) else [value]):
                flags += [f"{option.flag}={item}"] if item.startswith("-") else [option.flag, item]
        return flags


@dataclass(frozen=True)
class Option:
    """A setting as the command line and the docs see it."""

    group: str  # "", "compute" or "inference": its table in lwsp.toml
    name: str
    type: type  # bool, int, float or str
    many: bool  # a list in lwsp.toml, a repeated flag on the command line
    choices: tuple[str, ...]
    default: Any
    help: str
    flag: str
    short: str
    only: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.group}.{self.name}" if self.group else self.name

    @property
    def off_flag(self) -> str:
        return self.flag.replace("--", "--no-", 1)


def _value_type(annotation: Any) -> tuple[type, bool, tuple[str, ...]]:
    """Reduce an annotation such as `PositiveInt | None` to `(type, is a list, choices)`."""
    if annotation in (bool, int, float, str):
        return annotation, False, ()
    args = [a for a in get_args(annotation) if a is not type(None)]
    if all(isinstance(a, str) for a in args):
        return str, False, tuple(args)
    kind, _, choices = _value_type(args[0])
    return kind, getattr(annotation, "__origin__", None) is list, choices


def options(*groups: str) -> Iterator[Option]:
    """Every setting, or those in the given groups."""
    for group in groups or GROUPS:
        for name, field in GROUPS[group].model_fields.items():
            if name in GROUPS:
                continue
            kind, many, choices = _value_type(field.annotation)
            extra: dict[str, Any] = field.json_schema_extra  # type: ignore[assignment]
            yield Option(
                group=group, name=name, type=kind, many=many, choices=choices, default=field.default,
                help=field.description or "", flag="--" + (extra["flag"] or name.replace("_", "-")),
                short=extra["short"], only=tuple(extra["only"]),
            )


class Defaults(Profile):
    profile: Name | None = None


class ConfigFile(Settings):
    """`lwsp.toml`."""

    defaults: Defaults = Field(default_factory=Defaults)
    profiles: dict[Name, Profile] = {}
    plugins: dict[Name, dict[str, Any]] = {}  # each plugin's settings; `plugins = [...]` in a profile turns them on

    @model_validator(mode="after")
    def _check(self) -> ConfigFile:
        self.select(self.defaults.profile)
        return self

    def select(self, name: str | None) -> Profile:
        if name is None:
            return Profile()
        if name not in self.profiles:
            raise ValueError(f"Unknown profile {name!r}. Run 'lwsp profiles' to list them.")
        return self.profiles[name]


def load_config(path: Path | None = None) -> ConfigFile:
    source = path or Path("lwsp.toml")
    if path is None and not source.exists():
        return ConfigFile()
    try:
        with source.open("rb") as file:
            return ConfigFile.model_validate(tomllib.load(file))
    except ValidationError as exc:
        raise ValueError(f"{source}: {explain(exc)}") from exc
    except (OSError, ValueError) as exc:
        raise ValueError(f"{source}: {exc}") from exc


def default_session(path: Path | None, profile: str | None) -> str:
    config = load_config(path)
    name = profile or config.defaults.profile
    return config.select(name).session or config.defaults.session or name or DEFAULT_SESSION


def resolve(
    path: Path | None, profile: str | None, flags: dict[str, Any], *, only: tuple[str, ...] = tuple(GROUPS), **launch: Any
) -> LaunchConfig:
    """Combine the settings: flags first, then the profile, then `[defaults]`. Nothing is started.

    `only` names the groups of settings to read from the file.
    """
    config = load_config(path)
    # Naming a model starts from [defaults] alone, so another model's hardware isn't rented by accident.
    name = profile or (None if flags.get("model") else config.defaults.profile)
    data: dict[str, Any] = {"compute": {}, "inference": {}}
    for layer in (config.defaults, config.select(name)):
        for key, value in layer.model_dump(exclude_unset=True, exclude={"profile"}).items():
            if key in GROUPS:
                data[key].update(value if key in only else {})
            else:
                data[key] = value
    for option in options():
        if (value := flags.get(option.name)) is not None:
            (data[option.group] if option.group else data)[option.name] = value
    if not data.get("model"):
        raise ValueError("Provide a model or set one in lwsp.toml. Run 'lwsp init' to start.")
    data.setdefault("session", name or DEFAULT_SESSION)
    if data["compute"].get("provider", "modal") == "modal":
        data["compute"].setdefault("gpu", "L4")

    if profile:
        note = f"Profile: {name}"
    elif name:
        note = f"Profile: {name} (the default; choose another with --profile)"
    elif config.defaults.profile:
        note = (
            "Profile: none, because you named a model. Only [defaults] apply. "
            f"Add --profile {config.defaults.profile} to use its settings with this model."
        )
    else:
        note = None
    plugins = {plugin: config.plugins.get(plugin, {}) for plugin in data.get("plugins", ())}
    load_plugins(plugins)  # refuse unknown names and bad settings now
    try:
        resolved = LaunchConfig(**data, plugin_settings=plugins, profile=name, profile_note=note, **launch)
    except ValidationError as exc:
        raise ValueError(explain(exc)) from exc
    if resolved.compute.provider == "daytona" and resolved.compute.gpu:
        from lwsp.compute.daytona import gpu_type

        gpu_type(resolved.compute.gpu)
    return resolved
