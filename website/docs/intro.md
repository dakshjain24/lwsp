---
slug: /
title: Getting started
---

# Getting started

**Live Weight Space Programming** (`lwsp`) gives a coding agent a GPU, a running model and a small Python library for changing that model's weights. The edited model answers on a normal OpenAI API, so you can test it as a real agent.

## Install

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/dakshjain24/lwsp
cd lwsp
uv sync
source .venv/bin/activate    # so that `lwsp` works without `uv run`
```

Then sign in to a GPU provider, and set a key for your agent and, for gated models, `HF_TOKEN`:

```bash
modal setup                       # or: export DAYTONA_API_KEY=...
export ANTHROPIC_API_KEY=...      # or OPENAI_API_KEY for Codex
```

To use your Claude or Codex subscription instead of a key, see [Keys and sign-ins](./compute.md#keys-and-sign-ins).

## Start a session

```bash
lwsp up Qwen/Qwen3-4B-Instruct-2507 --engine vllm --gpu L4 --agent claude
```

1. A GPU machine starts. The first launch also builds an image and downloads the model, which takes several minutes. Later ones reuse both.
2. The model and the [control plane](./control-plane.md) start.
3. The control page opens in your browser, and your terminal connects to the agent.

The agent finds a guide to `lwsp` in its folder, so you can simply ask, for example: *"Find an edit that makes this model stop apologising, and check that it still answers normal questions."*

To leave without stopping anything, press `Ctrl+b`, then `d`. `lwsp attach` brings you back.

## Finish

```bash
lwsp stop
```

This saves every edit and the agent's chat to your computer, stops the machine, and prints the command that resumes from there.

:::warning
Machines cost money until you stop them. `lwsp status` lists the ones still running.
:::

## Use a settings file

Typing flags gets old. `lwsp init` writes a starter `lwsp.toml`, and then `lwsp up` is enough. See [Configuration](./configuration.md).

## Try it without a GPU

The `mock` engine gives fake replies, but the control plane, versions and Python library are real. You need a model folder on your computer; any small one will do:

```bash
uv pip install -e '.[torch,gpu]'
lwsp up Qwen/Qwen3-0.6B --provider local --engine mock --agent bash
```

## Next

- [How it works](./architecture.md)
- [Python SDK](./sdk.md): edit, serve and compare versions
- [Commands](./cli.md): everything you can do from your computer
