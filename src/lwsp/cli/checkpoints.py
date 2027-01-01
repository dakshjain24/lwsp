"""Commands for the versions saved in a session."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn
from rich.table import Table

from lwsp.cli.options import (
    ConfigPath,
    ProfileName,
    ServerUrl,
    SessionName,
    app,
    console,
    open_client,
    usage_errors,
)
from lwsp.compute import bootstrap
from lwsp.store.manifest import load_repo_manifest


def _print_checkpoints(title: str, live: int, checkpoints: list[dict[str, Any]]) -> None:
    table = Table(title=title)
    table.add_column("Live", justify="center", style="bold green")
    table.add_column("Ref", style="bold cyan")
    table.add_column("Parent", style="dim")
    table.add_column("Tags", style="magenta")
    table.add_column("Tensors", justify="right")
    table.add_column("Note")
    for rec in sorted(checkpoints, key=lambda rec: rec["id"], reverse=True):
        table.add_row(
            "●" if rec["id"] == live else "",
            rec["ref"],
            rec.get("parent") or "—",
            ", ".join(rec.get("tags") or ()),
            str(len(rec.get("touched_tensors") or ())),
            rec.get("note") or "",
        )
    console.print(table)


@app.command()
def checkpoints(
    folder: Annotated[Path | None, typer.Argument(help="A downloaded session to read, instead of a running one", show_default=False)] = None,
    session: SessionName = None,
    url: ServerUrl = None,
    config: ConfigPath = None,
    profile: ProfileName = None,
) -> None:
    """List the saved versions, with their tags and notes."""
    if folder is not None:
        with usage_errors():
            _, manifest = load_repo_manifest(folder)
        saved = list(manifest.get("checkpoints", {}).values())
        _print_checkpoints(f"Checkpoints of {manifest.get('model_id') or folder}", int(manifest.get("active_id", 0)), saved)
        return
    with open_client(session, url, config, profile) as client:
        saved, live = client.checkpoints(), client.status().active_ckpt_id
    _print_checkpoints("Checkpoints", live, [rec.model_dump() for rec in saved])


@app.command()
def switch(
    ref: Annotated[str, typer.Argument(help="Version to make live, such as '#2', best_v1 or base")],
    loras: Annotated[
        list[str] | None, typer.Option("--lora", help="Version to serve as a LoRA next to it. Repeat for more; needs --lora-slots at launch")
    ] = None,
    session: SessionName = None,
    url: ServerUrl = None,
    config: ConfigPath = None,
    profile: ProfileName = None,
) -> None:
    """Choose which saved versions are served, like `lwsp.serve` in Python."""
    with open_client(session, url, config, profile) as client:
        now = client.serve(ref, loras or ())
    beside = f" with {', '.join(now.loras)} as LoRA" if now.loras else ""
    console.print(f"[green]Serving {now.live}{beside}[/green]")


@app.command()
def tag(
    name: Annotated[str, typer.Argument(help="Tag, such as best_v1")],
    ref: Annotated[str, typer.Argument(help="Version to tag")] = "current",
    session: SessionName = None,
    url: ServerUrl = None,
    config: ConfigPath = None,
    profile: ProfileName = None,
) -> None:
    """Name a version, or move an existing name to it."""
    with open_client(session, url, config, profile) as client:
        rec = client.tag(name, ref=ref)
    console.print(f"[green]Tagged {rec.ref} as '{name}'[/green]")


@app.command()
def prune(
    keep: Annotated[list[str] | None, typer.Option("--keep", help="Another version to keep. Repeat for more")] = None,
    session: SessionName = None,
    url: ServerUrl = None,
    config: ConfigPath = None,
    profile: ProfileName = None,
) -> None:
    """Delete the versions that have no tag and aren't being served."""
    with open_client(session, url, config, profile) as client:
        pruned = client.prune(keep_refs=keep)
    if pruned:
        console.print(f"[green]Deleted {len(pruned)} checkpoint(s):[/green] {', '.join(f'#{cid}' for cid in pruned)}")
    else:
        console.print("[dim]Every checkpoint is tagged or being served, so none were deleted.[/dim]")


@app.command()
def pull(
    ref: Annotated[str, typer.Option("--ref", help="Version to download")] = "current",
    repo: Annotated[bool, typer.Option("--repo", help="Download the whole session: every version, your chats and the agent's history")] = False,
    full: Annotated[bool, typer.Option("--full", help="Download a complete Hugging Face model")] = False,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="File or folder to write")] = None,
    agent_state: Annotated[bool, typer.Option("--agent-state/--no-agent-state", help="With --repo, include the agent's chat history")] = True,
    archive: Annotated[bool, typer.Option("--archive", help="With --repo or --full, keep the archive instead of unpacking it")] = False,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace a folder that already has files in it")] = False,
    session: SessionName = None,
    url: ServerUrl = None,
    config: ConfigPath = None,
    profile: ProfileName = None,
) -> None:
    """Download one version as a small delta file, the whole session, or a complete model."""
    if repo and full:
        raise typer.BadParameter("Choose at most one of --repo or --full")
    name = ref.lstrip("#").replace("/", "_")
    if repo:
        what, default = "the session", "lwsp-repo" + (".tar.gz" if archive else "")
    elif full:
        what, default = f"the full model ({ref})", f"lwsp-model-{name}" + (".tar" if archive else "")
    else:
        what, default = f"the delta ({ref})", f"lwsp_delta_{name}.safetensors"
    output = output or Path(default)
    if (repo or full) and not archive and not overwrite and output.is_dir() and any(output.iterdir()):
        raise typer.BadParameter(f"{output} is not empty. Choose another folder, or add --overwrite to replace it")

    columns = (TextColumn("[bold cyan]{task.description}"), BarColumn(), DownloadColumn(), TransferSpeedColumn())
    with Progress(*columns, console=console) as progress, open_client(session, url, config, profile) as client:
        task = progress.add_task(f"Downloading {what}", total=None)

        def advance(received: int) -> None:
            progress.advance(task, received)

        unpack = {"extract": not archive, "overwrite": overwrite, "progress_cb": advance}
        with usage_errors(OSError, RuntimeError, ValueError):
            if repo:
                saved = client.download_repo(output, include_agent=agent_state, **unpack)
            elif full:
                saved = client.download_model(output, ref=ref, **unpack)
            else:
                saved = client.download_delta(output, ref=ref, progress_cb=advance)
    console.print(f"[green]Saved to[/green] {saved}", soft_wrap=True)


@app.command()
def materialize(
    source: Annotated[Path, typer.Argument(help="Downloaded delta file or session folder")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Folder for the Hugging Face model")],
    ref: Annotated[str, typer.Option("--ref", help="Version to build, when SOURCE is a session")] = "current",
    model: Annotated[str | None, typer.Option("--model", "-m", help="Base model ID or folder \\[default: the one named in SOURCE]")] = None,
    standalone: Annotated[bool, typer.Option("--standalone", help="Copy unchanged files instead of linking to the base model")] = False,
) -> None:
    """Build a complete Hugging Face model on this machine from a download. Needs PyTorch, but no server or GPU."""
    bootstrap.require_runtime()
    from safetensors import SafetensorError

    from lwsp.store.base_model import resolve_model_dir
    from lwsp.store.export import materialize_delta_file, materialize_repo
    from lwsp.store.format import read_patch_metadata

    with usage_errors(OSError, KeyError, ValueError, SafetensorError):  # the last is how a full disk shows up
        if source.is_dir():
            built, cid, base = materialize_repo(source, output, ref=ref, model_dir=model, standalone=standalone)
            what = f"#{cid} of {model or base}"
        elif source.is_file():
            base = model or read_patch_metadata(source).get("base_model")
            if not base:
                raise ValueError("This file doesn't name its base model, so pass --model")
            built = materialize_delta_file(resolve_model_dir(base), source, output, standalone=standalone)
            what = f"{source.name} on {base}"
        else:
            raise FileNotFoundError(f"Source does not exist: {source}")
    console.print(f"[green]Built {what} in[/green] {built}", soft_wrap=True)
