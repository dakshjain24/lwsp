"""`lwsp serve`: only the server, on this machine, without an agent."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer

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
from lwsp.compute import bootstrap
from lwsp.errors import LaunchError
from lwsp.settings import resolve


@app.command()
@with_settings("", "inference", skip=("model", "agent", "session", "browser", "attach", "oauth", "forward_env"))
def serve(
    model: Annotated[str | None, typer.Argument(help="Hugging Face model ID or local folder")] = None,
    config: ConfigPath = None,
    profile: ProfileName = None,
    host: Annotated[str, typer.Option("--host", help="Address to listen on. Use 0.0.0.0 to accept other machines, and set a key")] = "127.0.0.1",
    engine_port: Annotated[int, typer.Option("--engine-port", help="Port the engine uses behind the control plane")] = 30000,
    work_dir: Annotated[Path | None, typer.Option("--work-dir", help="Folder for checkpoints and logs \\[default: ./.lwsp-work/NAME]")] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", envvar="LWSP_API_KEY", help="Key that requests must carry")] = None,
    with_specs: WithSpecs = None,
    with_rank: WithRank = None,
    with_atol: WithAtol = 0.0,
    with_max_loss: WithMaxLoss = 1.0,
    **settings: Any,
) -> None:
    """Run the control plane and engine on this machine, without an agent. Stops with Ctrl+C."""
    with usage_errors():
        flags = {**given(settings), "model": model, "provider": "local"}
        imports = parse_imports(with_specs, with_rank, with_atol, with_max_loss)
        launch = resolve(config, profile, flags, only=("", "inference"), imports=imports)
    try:
        bootstrap.require_runtime(launch.inference.engine)
    except LaunchError as exc:
        console.print(f"Error: {exc}", style="bold red", markup=False)
        raise typer.Exit(1) from exc
    from lwsp.server.runner import run_server

    folder = work_dir or Path(".lwsp-work") / launch.session
    run_server(launch.server(work_dir=str(folder.resolve()), host=host, engine_port=engine_port), api_key=api_key)
