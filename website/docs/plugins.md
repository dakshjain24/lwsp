---
title: Plugins
---

# Plugins

A plugin adds something optional to a session, such as a test harness. Plugins are off by default. A session without a plugin gets none of its keys, files or guidance.

Settings go in `lwsp.toml`, under `[plugins.NAME]`. They do nothing until you turn the plugin on:

```bash
lwsp up --plugin harbor
```

To keep a plugin on, add it to `[defaults]` or a profile with `plugins = ["harbor"]`. Passing `--plugin` replaces that list.

## Harbor

[Harbor](https://github.com/harbor-framework/harbor) gives the live model multi-turn tasks and scores the result. Each task runs on its own CPU machine, so tasks don't slow the model down or put your edits at risk.

```toml
[plugins.harbor]
env = "modal"      # or "daytona": where tasks run, and which account pays
max_parallel = 5   # tasks at once
```

`env` is separate from `provider`, so the model can run on your own machine while tasks run on Modal.

`lwsp up` checks that you have a key for `env` before it requests a GPU, and sends only that key. Modal uses your `modal token new` login or `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. Daytona uses `DAYTONA_API_KEY`. On the machine, `lwsp up` writes `harbor.yaml` with the provider, model address and limits, and adds the command to `AGENTS.md`.

:::warning
The coding agent can read this key and use it outside Harbor. Assume it can do whatever the key allows on that account: start machines you pay for, and see, change or stop your other work there. `AGENTS.md` tells the agent not to, and `max_parallel` sets a default, but neither is enforced.

Use a key from a separate workspace or account with nothing else in it, set a spending limit if you can, and revoke the key when you no longer need it.
:::

Tasks can be slow. Terminal-Bench tasks often allow 15 minutes each, and a weak or broken model tends to use all of it while the GPU keeps running. Start with a few short tasks.

Tasks are run by Harbor's Terminus 2 agent, which calls the model from the GPU machine. Agents that run inside the task machine, such as Codex, can't reach the model at `127.0.0.1`.

**If the model runs on Daytona, this plugin needs Daytona Tier 3 or higher**, wherever the tasks run. Lower tiers [only allow connections to a fixed list of services](https://www.daytona.io/docs/en/network-limits/), which leaves out both Modal and Daytona's own task machines. `lwsp` tests this when the machine starts and tells the agent if Harbor can't run. On a lower tier, run Harbor on your computer instead.

### Run Harbor on your computer

You can also run Harbor on the computer you launched `lwsp` from, and point it at the session's OpenAI endpoint. This needs no plugin and no provider key on the GPU machine, and works on any Daytona tier. The coding agent can't start these tests itself, and your computer has to stay awake.

```bash
export OPENAI_API_KEY="$(lwsp key my-session)"
export DAYTONA_API_KEY=...    # or use --env modal and harbor[modal]

uvx --python 3.12 --from 'harbor[daytona]==0.31.0' harbor run --yes \
  --env daytona --agent terminus-2 --model openai/Qwen/Qwen3-14B \
  --ak api_base=https://ADDRESS/ref/best_v1/v1 \
  --ak 'model_info={"max_input_tokens": 40000, "max_output_tokens": 8192}' \
  -d terminal-bench/terminal-bench-2 -i terminal-bench/fix-git
```

- `lwsp status` shows the address. The `/ref/best_v1/v1` part makes requests fail if that version stops being served, so one score can't mix two versions.
- Set `max_input_tokens` to the session's context length. Without it, Harbor assumes a million tokens and overruns the model.

## Write a plugin

A plugin is one class. Its fields are its settings:

```python
# src/lwsp/plugins/notes.py
from lwsp.plugins import Plugin, Server


class Notes(Plugin):
    title: str = "Notes"

    def secrets(self) -> dict[str, str]:
        """Runs on your machine. Raise lwsp.errors.LaunchError if a key is missing."""
        return {}

    def setup(self, server: Server) -> str:
        """Runs next to the model once it is ready. Returns a section for AGENTS.md."""
        (server.work_dir / "notes.txt").write_text(server.model_id)
        return f"\n## {self.title}\n\nKeep notes in notes.txt.\n"
```

Then add it to `PLUGINS` in `src/lwsp/plugins/__init__.py`. Plugins ship with lwsp, so the same code is available on the GPU machine.
