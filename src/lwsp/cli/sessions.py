"""Commands for sessions that are already running."""

from __future__ import annotations

import contextlib
import shlex
import time
from typing import Annotated, Any

import httpx
import typer
from rich.table import Table

from lwsp import compute
from lwsp.cli.options import (
    ConfigPath,
    ProfileName,
    ServerUrl,
    SessionArg,
    app,
    console,
    load_session,
    open_client,
    session_name,
)
from lwsp.client import Client
from lwsp.compute import ComputeProvider, Session
from lwsp.compute.launching import unfinished_launches
from lwsp.compute.session import config_dir, resolve_api_key


@app.command()
def attach(session: SessionArg = None, config: ConfigPath = None, profile: ProfileName = None) -> None:
    """Connect your terminal to the agent again."""
    saved = load_session(session_name(session, config, profile))
    compute.get_provider(saved.provider).attach(saved)


@app.command()
def key(session: SessionArg = None, config: ConfigPath = None, profile: ProfileName = None) -> None:
    """Print a session's API key, e.g. `export LWSP_API_KEY="$(lwsp key my-session)"`."""
    saved = load_session(session_name(session, config, profile))
    api_key = saved.api_key or resolve_api_key(saved.url)
    if not api_key:
        raise typer.BadParameter(f"Session {saved.name!r} has no API key")
    typer.echo(api_key)


def _state(session: Session) -> str:
    try:
        with Client(session.url, timeout=3.0, api_key=session.api_key) as client:
            status = client.status()
    except (RuntimeError, ValueError) as exc:
        return "unauthorized (check LWSP_API_KEY)" if getattr(exc, "status_code", None) == 401 else "unreachable"
    return f"{'FROZEN' if status.frozen else status.engine_state.upper()} · {status.active_ref}"


@app.command()
def status(
    session: Annotated[str | None, typer.Argument(metavar="[SESSION]", help="Session name \\[default: all of them]", show_default=False)] = None,
) -> None:
    """Show running sessions, and which version each one serves."""
    saved = [load_session(session)] if session else Session.list_sessions()
    if not saved:
        console.print("[yellow]No active lwsp sessions found.[/yellow]")
        return
    table = Table(title="lwsp sessions")
    table.add_column("Session", style="bold cyan")
    for title in ("Provider", "Engine", "Model", "State", "Control plane"):
        table.add_column(title)
    for s in saved:
        table.add_row(s.name, s.provider, s.engine, s.model, _state(s), s.control_url)
    console.print(table)


# ---- Logs ----


def _print_event(event: dict[str, Any]) -> None:
    at = time.strftime("%H:%M:%S", time.localtime(float(event.get("ts", 0))))
    typer.echo(f"[{at}] {event.get('kind', '')}: {event.get('message', '')}")


def _new_lines(before: list[str], now: list[str]) -> list[str]:
    """The lines added since `before`, when both are the end of the same growing log."""
    for size in range(min(len(before), len(now)), 0, -1):
        if before[-size:] == now[:size]:
            return now[size:]
    return now


def _follow_events(client: Client, last_seq: int) -> None:
    for event in client.events():
        if int(event.get("seq", 0)) > last_seq:
            _print_event(event)


def _follow_log(client: Client, source: str, lines: int, seen: list[str]) -> None:
    while True:
        time.sleep(1.5)
        now = client.logs(source=source, lines=lines)["sources"].get(source, "").splitlines()
        for line in _new_lines(seen, now):
            typer.echo(line)
        seen = now or seen


@app.command()
def logs(
    session: SessionArg = None,
    source: Annotated[str, typer.Option("--source", metavar="all|engine|control|events", help="Which log to show")] = "all",
    lines: Annotated[int, typer.Option("--lines", "-n", min=1, max=5000, help="How many recent lines to show")] = 100,
    follow: Annotated[bool, typer.Option("--follow", "-f", help="Keep showing new lines until Ctrl+C. With `all`, new events")] = False,
    url: ServerUrl = None,
    config: ConfigPath = None,
    profile: ProfileName = None,
) -> None:
    """Show what the control plane and the engine have logged."""
    if source not in ("all", "engine", "control", "events"):
        raise typer.BadParameter("--source must be one of: all, engine, control, events")
    try:
        with open_client(session, url, config, profile) as client:
            found = client.logs(source=source, lines=lines)
            texts = found["sources"]
            for name, title in (("control", "control plane"), ("engine", f"{found['engine']} engine")):
                if texts.get(name):
                    console.print(f"[bold cyan]=== {title} ===[/bold cyan]")
                    typer.echo(texts[name])
            events = texts.get("events") or []
            if events:
                console.print("[bold cyan]=== events ===[/bold cyan]")
            for event in events:
                _print_event(event)
            if follow:
                with contextlib.suppress(KeyboardInterrupt):
                    if source in ("all", "events"):
                        _follow_events(client, last_seq=max((int(e.get("seq", 0)) for e in events), default=0))
                    else:
                        _follow_log(client, source, lines, texts.get(source, "").splitlines())
            elif not any(texts.values()):
                console.print("[dim]Nothing has been logged yet.[/dim]")
            return
    except (httpx.HTTPError, RuntimeError, OSError) as exc:
        failure = exc
    problem = f"Could not get the logs from the control plane: {failure}"
    if url is not None or source == "events":
        raise typer.BadParameter(problem) from failure
    try:
        saved = Session.load(session_name(session, config, profile))
    except FileNotFoundError:
        raise typer.BadParameter(problem) from failure
    console.print(f"[yellow]The control plane doesn't answer, so reading the logs directly from {saved.provider}...[/yellow]")
    text = compute.get_provider(saved.provider).read_logs(saved, source=source, lines=lines)
    typer.echo(text) if text.strip() else console.print("[dim]Nothing has been logged yet.[/dim]")


# ---- Stopping ----


def _save_edits(provider: ComputeProvider, session: Session, what: str) -> bool:
    """Download the session's edits. False means they could not be saved, so the machine should keep running."""
    if session.provider == "local" or not session.url:
        return True  # local edits already live on this machine's disk
    try:
        with Client(session.url, api_key=session.api_key) as client:
            edits = sum(rec.id != 0 for rec in client.checkpoints())
            if not edits:
                console.print(f"[dim]No edits to save in {what}.[/dim]")
                return True
            serving = client.status().serving
            folder = config_dir() / "saved"
            folder.mkdir(mode=0o700, exist_ok=True)
            with console.status(f"[bold yellow]Saving {edits} edit(s) from {what}..."):
                saved = client.download_repo(folder / f"{session.name}-{time.strftime('%Y%m%d-%H%M%S')}")
    except Exception as exc:
        try:
            gone = provider.is_gone(session)
        except Exception as lookup:
            gone = "NotFound" in type(lookup).__name__
        if gone:
            console.print(f"[yellow]The {what} had already ended, so its edits could not be saved.[/yellow]")
            return True
        console.print(f"[red]Could not save the edits in {what}, so it is still running and still billing:[/red] {exc}")
        console.print(
            f"Try again, or run `lwsp stop {session.name} --no-save` to stop it and lose any unsaved edits.", markup=False
        )
        return False
    console.print(f"[green]Saved {edits} edit(s) to[/green] {saved}", soft_wrap=True)
    flags = session.metadata.get("launch") or ["--provider", session.provider, "--engine", session.engine]
    _print_command("Resume with:", ["lwsp", "up", session.model, "--from", str(saved), *flags])
    if serving.loras:
        loras = [arg for ref in serving.loras for arg in ("--lora", ref)]
        _print_command("Then serve its LoRAs again with:", ["lwsp", "switch", serving.live, "-s", session.name, *loras])
    return True


def _print_command(intro: str, command: list[str]) -> None:
    console.print(f"{intro}\n{shlex.join(command)}", markup=False, highlight=False, soft_wrap=True)


@app.command()
def stop(
    session: SessionArg = None,
    all_sessions: Annotated[bool, typer.Option("--all", help="Stop every session, on every provider")] = False,
    save: Annotated[bool, typer.Option("--save/--no-save", help="Download the edits and the agent's chat first")] = True,
    config: ConfigPath = None,
    profile: ProfileName = None,
) -> None:
    """Save a session's edits, then shut its machine down so it stops costing money."""
    if all_sessions:
        if session is not None or profile is not None:
            raise typer.BadParameter("Cannot combine --all with a session name or --profile")
        targets = [(None, saved) for saved in Session.list_sessions()] + unfinished_launches()
        if not targets:
            console.print("[yellow]No active lwsp sessions found.[/yellow]")
            return
    else:
        name = session_name(session, config, profile)
        targets = list(unfinished_launches(name))
        try:
            targets.insert(0, (None, Session.load(name)))
        except FileNotFoundError as exc:
            if not targets:
                raise typer.BadParameter(str(exc)) from exc

    failed = False
    for record, target in targets:
        what = f"{target.provider} session '{target.name}'" + (" (unfinished launch)" if record else "")
        try:
            provider = compute.get_provider(target.provider)
            if save and not record and not _save_edits(provider, target, what):
                failed = True
                continue
            with console.status(f"[bold yellow]Stopping {what}..."):
                provider.stop(target)
            if record:
                record.unlink(missing_ok=True)
            console.print(f"[green]Stopped {what}.[/green]")
        except Exception as exc:
            failed = True
            console.print(f"[red]Failed to stop {what}:[/red] {exc}")
    if failed:
        raise typer.Exit(code=1)
