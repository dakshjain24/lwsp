<p align="center">
  <img src="website/static/img/banner.png" alt="lwsp, Live Weight Space Programming: edit a live model's weights, then test it as a real agent" width="100%">
</p>

<p align="center">
  <a href="https://dakshjain24.github.io/lwsp/">Get started</a> ·
  <a href="https://dakshjain24.github.io/lwsp/architecture">How it works</a> ·
  <a href="https://dakshjain24.github.io/lwsp/sdk">Python SDK</a> ·
  <a href="https://dakshjain24.github.io/lwsp/configuration">Configuration</a> ·
  <a href="https://dakshjain24.github.io/lwsp/cli">Commands</a>
</p>

**Live Weight Space Programming** (`lwsp`) gives a coding agent a GPU, a running model and a small Python library for changing that model's weights. An edit goes live without restarting the engine, and the edited model answers on a normal OpenAI API, so you can test it the way it will be used: as an agent, over many turns.

```python
import lwsp

for alpha in (0.5, 1.0, 1.5):
    rec = lwsp.edit({"model.layers.18.mlp.down_proj.weight": lwsp.low_rank(alpha * U, V)}, from_ref="base")
    lwsp.serve(rec.ref)               # the running model now has this edit
    print(alpha, run_my_agent_eval())

lwsp.serve("base")                    # back to the original weights, exactly
```

## Quickstart

You need [uv](https://docs.astral.sh/uv/), a [Modal](https://modal.com) account (`uvx modal setup`) and a key for your agent, such as `ANTHROPIC_API_KEY`.

```bash
git clone https://github.com/dakshjain24/lwsp && cd lwsp && uv sync

uv run lwsp up Qwen/Qwen3-4B-Instruct-2507 --engine vllm --gpu L4 --agent claude
```

This rents the GPU, starts the model, opens the control page in your browser and connects your terminal to the agent. When you're done, `uv run lwsp stop` saves your edits and shuts the machine down.

No GPU account? [Try it on your own machine](https://dakshjain24.github.io/lwsp/#try-it-without-a-gpu).

## How it works

<img src="website/static/img/architecture.png" alt="The agent and control plane run on the GPU machine, next to the inference engine, PyTorch and the saved versions" width="100%">

- **Edits are versions, with history.** Build on any earlier version, or branch from it, much like commits in Git. Switch, compare, tag or go back at any time without rounding errors building up.
- **Saving and serving are separate.** `edit` saves, and `serve` says exactly what is live. With `--lora-slots`, several versions can answer at once, each at its own address.
- **PyTorch when you need it.** `lwsp.load_hf()` puts the engine to sleep and loads the same version in PyTorch for activations, hooks or gradients. The engine wakes on the next request.
- **You stay in control.** Watch every version in the browser, chat with any of them, and freeze the model while you test it.

## Why a Python library and not MCP tools?

Finding a good edit is a program: collect activations, compute a direction, sweep its strength, score each version, keep the best. As separate tool calls, that is dozens of round trips, and tensors can't pass through them. As Python, it is one script, with tensors going straight from PyTorch into `lwsp.edit`.

So `lwsp` handles only what a script can't easily do alone: keeping the model live, swapping its weights and remembering every version. The rest is ordinary PyTorch, and any agent that can run Python can use it.

## Works with

| | |
|---|---|
| **Compute** | [Modal, Daytona, or your own machine](https://dakshjain24.github.io/lwsp/compute) |
| **Inference** | [SGLang and vLLM](https://dakshjain24.github.io/lwsp/inference), bf16 and FP8 models, one or more GPUs |
| **Agents** | Claude Code, Codex, OpenCode, Antigravity, or any command |
| **Testing** | Any OpenAI client, or [Harbor](https://dakshjain24.github.io/lwsp/plugins) for multi-turn tasks |

## Contributing

```bash
uv run --group dev pytest
uv run --group dev ruff check
```

For the docs site, run `npm install && npm start` in `website`. If you change a setting or command, update its reference with `uv run python website/reference.py`.

[MIT License](LICENSE)
