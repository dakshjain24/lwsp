"""Commands that prepare and start a session."""

from __future__ import annotations

import importlib.util
import os
import shlex
import time
import webbrowser
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.panel import Panel

from lwsp import compute
from lwsp.cli.options import (
    ConfigPath,
    ProfileName,
    WithAtol,
    WithMaxLoss,
    WithRank,
    WithSpecs,
    app,
    console,
    given,
    parse_imports,
    usage_errors,
    with_settings,
)
from lwsp.client import Client
from lwsp.compute import ComputeProvider, Session
from lwsp.compute.launching import cleanup_on_close, progress_context
from lwsp.errors import LaunchError
from lwsp.plugins import plugin_secrets
from lwsp.settings import Imports, LaunchConfig, load_config, resolve
from lwsp.types import short_context_warning

_RESUME = "Resume a saved session (this launch only)"


@app.command()
def init(config: ConfigPath = None) -> None:
    """Write a starter lwsp.toml. Never replaces a file."""
    path = config or Path("lwsp.toml")
    starter = Path(__file__).parent.with_name("starter.toml").read_text(encoding="utf-8")
    with usage_errors(OSError), path.open("x", encoding="utf-8") as file:
        file.write(starter)
    typer.echo(f"Created {path}. Preview it with `lwsp config`, then launch with `lwsp up`.")


@app.command()
def profiles(config: ConfigPath = None) -> None:
    """List the profiles in lwsp.toml. The default has a star."""
    with usage_errors():
        settings = load_config(config)
    if not settings.profiles:
        typer.echo("No profiles configured. Run `lwsp init` to get started.")
    for name, entry in settings.profiles.items():
        mark = "*" if name == settings.defaults.profile else " "
        own = "provider" in entry.compute.model_fields_set
        provider = (entry if own else settings.defaults).compute.provider
        typer.echo(f"{mark} {name}  {provider}  {entry.model or settings.defaults.model or '(name a model)'}")


ModelArg = Annotated[
    str | None, typer.Argument(help="Hugging Face model ID or local folder \\[default: the one in lwsp.toml]", show_default=False)
]


@app.command("config")
@with_settings()
def show_config(model: ModelArg = None, config: ConfigPath = None, profile: ProfileName = None, **settings: Any) -> None:
    """Print the settings `lwsp up` would use, without starting anything. Takes the same flags."""
    with usage_errors():
        typer.echo(resolve(config, profile, {**given(settings), "model": model}).preview())


@app.command()
@with_settings()
def up(
    model: ModelArg = None,
    config: ConfigPath = None,
    profile: ProfileName = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print the settings without starting anything")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show all output while the machine is set up")] = False,
    resume_from: Annotated[
        Path | None, typer.Option("--from", rich_help_panel=_RESUME, help="Folder or .tar.gz from `lwsp stop` or `lwsp pull --repo`")
    ] = None,
    resume_ref: Annotated[
        str | None, typer.Option("--from-ref", rich_help_panel=_RESUME, help="Version to serve first \\[default: the one served last]")
    ] = None,
    resume_chat: Annotated[
        bool, typer.Option("--resume-chat/--no-resume-chat", rich_help_panel=_RESUME, help="Continue the agent's saved chat")
    ] = True,
    with_specs: WithSpecs = None,
    with_rank: WithRank = None,
    with_atol: WithAtol = 0.0,
    with_max_loss: WithMaxLoss = 1.0,
    **settings: Any,
) -> None:
    """Start a session: a GPU, the live model, and a coding agent that can edit it."""
    with usage_errors():
        launch = resolve(
            config,
            profile,
            {**given(settings), "model": model},
            resume_from=resume_from.expanduser().resolve(strict=True) if resume_from else None,
            resume_ref=resume_ref,
            resume_chat=resume_chat,
        )
        if dry_run:
            typer.echo(launch.preview())
            return
        imports = parse_imports(with_specs, with_rank, with_atol, with_max_loss)
        launch.imports, uploads = _plan_imports(imports, launch)

    if launch.profile_note:
        console.print(launch.profile_note, markup=False)
    needs_sign_in = _agy_needs_sign_in(launch)
    if needs_sign_in and not launch.attach:
        console.print(
            "[bold yellow]Warning:[/bold yellow] Antigravity CLI ('agy') needs you to sign in (`agy login --no-browser`) in "
            f"its terminal, but --no-attach is set. Run `lwsp attach {launch.session}` once it is ready, or the machine will "
            "wait for you while it costs money."
        )
    provider = compute.get_provider(launch.compute.provider)
    session = _start(provider, launch, verbose=verbose)
    session.metadata["launch"] = launch_flags(launch, config or Path("lwsp.toml"))
    session.save()
    if uploads.checkpoints:
        _upload_imports(provider, session, uploads, last=imports.checkpoints[-1][0])

    _print_summary(session)
    if launch.inference.context_length is None and (short := short_context_warning(_context_length(session))):
        console.print(f"[bold yellow]Warning:[/bold yellow] {short}")
    if launch.browser:
        webbrowser.open(session.browser_url(session.control_url))
    if needs_sign_in:
        console.print(
            f"[bold yellow]Action required:[/bold yellow] 'agy' is waiting for you to sign in. "
            f"Run `lwsp attach {session.name}` to do it, or `lwsp stop {session.name}` to release the GPU."
            if not launch.attach
            else "[yellow]Note:[/yellow] Complete the `agy login --no-browser` prompt to start Antigravity CLI."
        )
    if launch.attach:
        console.print(f"[dim]Connecting to the agent (tmux session '{session.tmux_session}')...[/dim]")
        provider.attach(session)


def launch_flags(launch: LaunchConfig, file: Path) -> list[str]:
    """The flags that launch the same setup again, from any folder."""
    source = ["--config", str(file.resolve())] if file.exists() else []
    return [*source, *(["--profile", launch.profile] if launch.profile else []), *launch.as_flags()]


def _plan_imports(imports: Imports, launch: LaunchConfig) -> tuple[Imports, Imports]:
    """Split `--with` into what the machine can fetch itself, and files to upload once it is running.

    With PyTorch here, files are read first, so a broken one is reported before a GPU is rented.
    """
    if not imports.checkpoints:
        return imports, Imports()
    from lwsp.store.source import classify_checkpoint_source

    can_read = importlib.util.find_spec("torch") is not None
    if can_read:
        from lwsp.store.format import decode_patch_file
        from lwsp.store.peft import lora_base_model_warning, read_lora

    fetched, uploads = [], []
    for tag, source in imports.checkpoints:
        kind = classify_checkpoint_source(source)
        if kind == "hf_hub":
            fetched.append((tag, source))
            continue
        path = Path(source).expanduser().resolve()
        if launch.compute.provider == "local":
            fetched.append((tag, str(path)))
            continue
        if kind == "hf_model":
            raise ValueError(
                f"{source!r} is a full model, which is too big to upload. Push it to the Hugging Face Hub, "
                "or pass a LoRA or a delta file."
            )
        if not can_read:
            pass
        elif kind == "lora":
            read_lora(path)
            if warning := lora_base_model_warning(path, launch.model):
                console.print(f"[bold yellow]Warning:[/bold yellow] {warning}", markup=False)
        elif not decode_patch_file(path):
            raise ValueError(f"Delta file contains no tensors: {path}")
        uploads.append((tag, str(path)))
    return imports.model_copy(update={"checkpoints": fetched}), imports.model_copy(update={"checkpoints": uploads})


def _agy_needs_sign_in(launch: LaunchConfig) -> bool:
    if shlex.split(launch.agent)[0] != "agy" or launch.compute.provider == "local":
        return False
    return launch.oauth or not os.environ.get("ANTIGRAVITY_API_KEY", "").strip()


def _start(provider: ComputeProvider, launch: LaunchConfig, *, verbose: bool) -> Session:
    gpu = launch.compute.gpu or "GPU"
    intro = f"Starting {launch.model} with {launch.inference.engine} on {launch.compute.provider} ({gpu})..."
    started = time.monotonic()
    if verbose:
        console.print(f"[bold cyan][+0s][/bold cyan] {intro}")
    with nullcontext() if verbose else console.status(f"[bold cyan]{intro}") as spinner:
        update: Callable[[str], None] = spinner.update if spinner else lambda _: None

        def report(message: str) -> None:
            at = f"[+{time.monotonic() - started:.0f}s]"
            console.print(f"{at} {message}", style="dim", markup=False)
            update(f"[bold cyan]{at} {message}")

        try:
            plugin_secrets(launch.plugin_settings)  # a missing key should stop here, before anything is rented
            with cleanup_on_close(), progress_context(report, verbose=verbose):
                return provider.up(launch)
        except Exception as exc:
            from_provider = type(exc).__module__.partition(".")[0] in ("modal", "daytona")  # no login, no credit, no GPU...
            if not from_provider and not isinstance(exc, LaunchError):
                raise
            console.print(f"Error: {exc}", style="bold red", markup=False)
            raise typer.Exit(1) from exc


def _upload_imports(provider: ComputeProvider, session: Session, uploads: Imports, *, last: str) -> None:
    """Save these on the running server. It already serves `last`, the last one named, unless that is one of them."""
    try:
        with Client(session.url, api_key=session.api_key) as client:
            for tag, source in uploads.checkpoints:
                rec = client.import_checkpoint(source, tag=tag, max_loss=uploads.max_loss)
                console.print(f"[green]Mounted {Path(source).name} -> {rec.ref} (tag={tag})[/green]")
            if last in dict(uploads.checkpoints):
                client.serve(last)
    except Exception as exc:
        console.print(f"Error: failed to mount --with checkpoint: {exc}", style="bold red", markup=False)
        what = f"{session.provider} session '{session.name}'"
        try:
            with console.status(f"[bold yellow]Stopping {what}..."):
                provider.stop(session)
            console.print(f"[yellow]Stopped {what}, so it doesn't keep costing money.[/yellow]")
        except Exception as stop_exc:
            console.print(
                f"Warning: could not stop {what} ({stop_exc}). Stop it with `lwsp stop {session.name}`.",
                style="bold red", markup=False,
            )
        raise typer.Exit(1) from exc


def _print_summary(session: Session) -> None:
    def link(url: str) -> str:
        return f"[link={session.browser_url(url)}]{url}[/link]"

    rows = [
        ("Model", session.model),
        ("Control plane", link(session.control_url)),
        ("Chat", link(session.chat_url)),
        ("OpenAI API", session.openai_url),
        ("Agent", f"`lwsp attach {session.name}`"),
    ]
    if session.api_key:
        rows.append(("API key", f"`lwsp key {session.name}`"))
    if session.provider != "local":
        rows += [
            ("Stop", f"`lwsp stop {session.name}` saves the edits first; a time limit doesn't"),
            ("Save as you go", f"`lwsp pull -s {session.name} --repo --overwrite`"),
        ]
    title = f"[bold green]Session ready:[/bold green] {session.name} ({session.provider} · {session.engine})"
    body = "\n".join(f"[bold]{name + ':':<16}[/bold]{value}" for name, value in rows)
    console.print(Panel.fit(f"{title}\n{body}", title="lwsp", border_style="cyan"))


def _context_length(session: Session) -> int | None:
    """The longest request a running session accepts, or None if it doesn't say."""
    try:
        with Client(session.url, timeout=5.0, api_key=session.api_key) as client:
            return client.status().context_length
    except (RuntimeError, ValueError):
        return None
