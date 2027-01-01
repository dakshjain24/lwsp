"""Test the live model as an agent on multi-turn tasks with Harbor (https://github.com/harbor-framework/harbor)."""

from __future__ import annotations

import json
import os
import shlex
from typing import ClassVar, Literal

import httpx
from pydantic import Field

from lwsp.errors import LaunchError
from lwsp.plugins import Plugin, Server

HARBOR_VERSION = "0.31.0"  # pinned so scores don't change because Harbor did


class Harbor(Plugin):
    example: ClassVar[str] = 'env = "modal"  # or "daytona": where tasks run, and which account pays'

    env: Literal["modal", "daytona"]
    max_parallel: int = Field(default=5, ge=1)

    def secrets(self) -> dict[str, str]:
        if self.env == "daytona":
            keys = {k: os.environ.get(k, "").strip() for k in ("DAYTONA_API_KEY", "DAYTONA_API_URL", "DAYTONA_TARGET")}
            if not keys["DAYTONA_API_KEY"]:
                raise LaunchError("The harbor plugin runs tasks on Daytona, so set DAYTONA_API_KEY. No GPU was requested.")
        else:
            from modal.config import config

            keys = {"MODAL_TOKEN_ID": config.get("token_id"), "MODAL_TOKEN_SECRET": config.get("token_secret")}
            if not all(keys.values()):
                raise LaunchError(
                    "The harbor plugin runs tasks on Modal, so sign in with `modal token new` or set "
                    "MODAL_TOKEN_ID and MODAL_TOKEN_SECRET. No GPU was requested."
                )
        return {k: v for k, v in keys.items() if v}

    def setup(self, server: Server) -> str:
        if not _reachable(TASK_MACHINES[self.env]):
            print(f"[lwsp] Harbor can't run here: this machine can't connect to {TASK_MACHINES[self.env]}", flush=True)
            return BLOCKED.format(url=TASK_MACHINES[self.env], port=server.port)
        path = server.work_dir / "harbor.yaml"
        kwargs: dict[str, object] = {"api_base": f"http://127.0.0.1:{server.port}/v1"}
        if server.context_limit:
            # Otherwise Harbor assumes a million tokens and overruns the model.
            kwargs["model_info"] = {
                "max_input_tokens": server.context_limit,
                "max_output_tokens": min(8192, server.context_limit // 4),
                "input_cost_per_token": 0,
                "output_cost_per_token": 0,
            }
        job = {
            "jobs_dir": str(server.work_dir / "harbor-jobs"),
            "n_concurrent_trials": self.max_parallel,
            "environment": {"type": self.env},
            # Terminus calls the model from here. Agents that run inside the task machine can't reach 127.0.0.1.
            "agents": [{"name": "terminus-2", "model_name": f"openai/{server.model_id}", "kwargs": kwargs}],
        }
        path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")  # JSON is valid YAML
        return GUIDE.format(
            env=self.env, version=HARBOR_VERSION, config=shlex.quote(str(path)), jobs=job["jobs_dir"]
        )


def _reachable(url: str) -> bool:
    try:
        httpx.get(url, timeout=10.0)
    except httpx.TransportError:
        return False
    return True


# What Harbor connects to when it runs commands on a task machine. Daytona's lower account tiers block both.
TASK_MACHINES = {"modal": "https://api.modal.com", "daytona": "https://proxy.app.daytona.io"}
BLOCKED = """
## Harbor: not available in this session

This machine can't connect to {url}, so Harbor would fail here. Tell the user they can run Harbor on their own computer against this model instead: see "Run Harbor on your computer" in the plugins docs. Test the model yourself through `http://127.0.0.1:{port}/v1`.
"""

GUIDE = """
## Harbor: test the model as an agent

Harbor gives the live model multi-turn tasks and scores the result. Each task runs on its own `{env}` machine, **paid for by the user**.

```bash
OPENAI_API_KEY="${{LWSP_API_KEY:-none}}" env -u PYTHONPATH uvx --python 3.12 --from 'harbor[{env}]=={version}' \\
  harbor run --yes -c {config} --job-name base -d terminal-bench/terminal-bench-2 -i terminal-bench/fix-git
```

- **Always pass `-c {config}`.** It sets the provider, model address and limits. Don't add `--env`, `--agent` or `--model`: only `{env}` has a key here, and other agents run inside the task machine, where they can't reach this server.
- **Choose tasks** with `-d` and `-i` (full names; repeat `-i` for more), or `-p PATH` for local ones. Use 5-10 while editing, and more only for a final check.
- **Sanity-probe `/v1` first.** Send 2–3 short prompts to verify the edited model isn't empty or looping before starting Harbor: a broken model uses up each task's full time on machines the user pays for.
- **Allow enough time.** Each task has its own limit, often 15 minutes on Terminal-Bench, and weak or broken models tend to use all of it. If your shell has a shorter limit, run Harbor in the background with its output in a log file. Then keep checking until every task has a `result.json`, and don't end your turn before that.
- **Compare with the original.** Run the same tasks while `lwsp.serve("base")` is live and again for each edit, with a `--job-name` that says which (`base`, `ckpt-3`).
- **Don't change weights while Harbor runs.** Wait for it to finish, or one task will be answered by two different models. To enforce pinning on any harness call, point `api_base` at `http://127.0.0.1:<port>/ref/<id_or_tag>/v1` (e.g. `/ref/3/v1` or `/ref/best_v1/v1`), which returns `409` once that version isn't served.
- **Use the `{env}` key only through Harbor.** It belongs to the user's account, which may run other things. Don't list, stop or change anything there yourself.
- **Check scores, not the exit code.** Harbor exits 0 even when tasks never started. Read `{jobs}/JOB_NAME/*/result.json`. With no `verifier_result`, the task was not tested: say so, and don't blame the edit. `AgentTimeoutError` with a score of 0 is a real failure, because broken models often ramble until time runs out.
"""
