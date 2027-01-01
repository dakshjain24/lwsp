"""What the commands share: the app itself, common flags, flags made from the settings, and finding a session."""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from rich.console import Console

from lwsp import __version__
from lwsp.client import Client
from lwsp.compute import Session
from lwsp.errors import explain
from lwsp.settings import Imports, Option, default_session, options

console = Console()
app = typer.Typer(
    name="lwsp",
    help="Live Weight Space Programming: give a coding agent a live model whose weights it can edit.",
    no_args_is_help=True,
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"lwsp {__version__}")
        raise typer.Exit()


@app.callback()
def _app(
    version: Annotated[
        bool, typer.Option("--version", "-V", callback=_print_version, is_eager=True, help="Show the version and exit.")
    ] = False,
) -> None:
    pass


@contextmanager
def usage_errors(*kinds: type[Exception]) -> Iterator[None]:
    """Show errors of these kinds, by default ValueError and OSError, as a short message and not a traceback."""
    try:
        yield
    except ValidationError as exc:
        raise typer.BadParameter(explain(exc)) from exc
    except Exception as exc:
        if not isinstance(exc, kinds or (ValueError, OSError)):
            raise
        raise typer.BadParameter(str(exc)) from exc


# ---- Flags that are not settings ----

ConfigPath = Annotated[Path | None, typer.Option("--config", help="Settings file \\[default: ./lwsp.toml]")]
ProfileName = Annotated[str | None, typer.Option("--profile", help="Profile to use from the settings file")]
SessionArg = Annotated[
    str | None, typer.Argument(metavar="[SESSION]", help="Session name \\[default: the default profile's session]", show_default=False)
]
SessionName = Annotated[
    str | None, typer.Option("--session", "-s", help="Session name \\[default: $LWSP_URL, or the default profile's session]")
]
ServerUrl = Annotated[str | None, typer.Option("--url", help="Address of a control plane, instead of a session")]

_IMPORTS = "Start from a trained checkpoint (this launch only)"
WithSpecs = Annotated[
    list[str] | None,
    typer.Option(
        "--with", metavar="[TAG=]SOURCE", rich_help_panel=_IMPORTS,
        help="Put a LoRA, a fine-tuned model or a delta file on top of the base model. Repeat for more; the last is served",
    ),
]
WithRank = Annotated[int | None, typer.Option("--with-rank", rich_help_panel=_IMPORTS, help="Reduce fine-tuned models to this rank")]
WithAtol = Annotated[
    float, typer.Option("--with-atol", rich_help_panel=_IMPORTS, help="Skip tensors of fine-tuned models that changed by no more than this")
]
WithMaxLoss = Annotated[
    float, typer.Option("--with-max-loss", rich_help_panel=_IMPORTS, help="Refuse them when rounding would remove more than this share, from 0 to 1")
]


def parse_imports(specs: list[str] | None, rank: int | None, atol: float, max_loss: float) -> Imports:
    from lwsp.store.source import parse_with_spec

    checkpoints = [parse_with_spec(spec) for spec in specs or ()]
    tags = [tag for tag, _ in checkpoints]
    for tag in tags:
        if tags.count(tag) > 1:
            raise ValueError(f"Duplicate --with tag {tag!r}")
    return Imports(checkpoints=checkpoints, rank=rank, atol=atol, max_loss=max_loss)


# ---- Flags made from the settings ----

_PANELS = {"": "Session", "compute": "Compute", "inference": "Inference"}


def _flag(option: Option) -> Any:
    names = [f"{option.flag}/{option.off_flag}" if option.type is bool else option.flag]
    if option.short:
        names.append(option.short)
    help = option.help
    if option.only:
        help += f" ({' and '.join(name.capitalize() for name in option.only)} only)"
    if option.many:
        help += ". Repeat for more"
    if option.default not in (None, []):
        shown = {True: "on", False: "off"}[option.default] if option.type is bool else option.default
        help += f" \\[default: {shown}]"
    kind = list[option.type] if option.many else option.type  # type: ignore[name-defined]
    metavar = "|".join(option.choices) or None
    return Annotated[kind | None, typer.Option(*names, help=help, metavar=metavar, rich_help_panel=_PANELS[option.group])]


def with_settings(*groups: str, skip: tuple[str, ...] = ("model",)) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Give a command a flag for every setting in `groups`. It receives them as `**settings`, None if not given."""

    def add(command: Callable[..., None]) -> Callable[..., None]:
        signature = inspect.signature(command, eval_str=True)
        own = [p for p in signature.parameters.values() if p.kind is not inspect.Parameter.VAR_KEYWORD]
        made = [
            inspect.Parameter(option.name, inspect.Parameter.KEYWORD_ONLY, default=None, annotation=_flag(option))
            for option in options(*groups)
            if option.name not in skip
        ]
        command.__signature__ = signature.replace(parameters=[*own, *made])  # type: ignore[attr-defined]
        command.__annotations__ = {p.name: p.annotation for p in [*own, *made]}
        return command

    return add


def given(settings: dict[str, Any]) -> dict[str, Any]:
    """The flags that were used. A repeatable flag that wasn't arrives as an empty list."""
    return {name: value for name, value in settings.items() if value not in (None, [])}


# ---- Finding a session ----


def session_name(session: str | None, config: Path | None, profile: str | None) -> str:
    with usage_errors():
        return session or default_session(config, profile)


def load_session(name: str) -> Session:
    with usage_errors(FileNotFoundError):
        return Session.load(name)


def open_client(session: str | None, url: str | None, config: Path | None, profile: str | None) -> Client:
    """A client for `--url`, the named session, `LWSP_URL`, or the default profile's session, in that order."""
    if url:
        return Client(url)
    if session is None:
        if os.environ.get("LWSP_URL", "").strip():
            return Client()
        try:
            session = default_session(config, profile)
            Session.load(session)
        except (FileNotFoundError, ValueError):
            return Client()  # the address a local server uses by default
    saved = load_session(session)
    return Client(saved.url, api_key=saved.api_key)
