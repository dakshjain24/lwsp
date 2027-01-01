---
title: Compute
---

# Compute

`--provider` chooses where a session runs. Everything else works the same way.

| | `modal` | `daytona` | `local` |
|---|---|---|---|
| Runs on | A rented GPU | A rented GPU | This machine |
| Sign in | `modal setup` | `DAYTONA_API_KEY` | Not needed |
| Models kept between sessions | On a Modal volume | No, downloaded each time | In your Hugging Face cache |
| Address | HTTPS | HTTPS | `127.0.0.1` only |
| Protected by a key | Always | Always | If you set `LWSP_API_KEY` |

```bash
lwsp up Qwen/Qwen3-8B --provider modal --gpu A100
lwsp up Qwen/Qwen3-8B --provider daytona --gpu H100 --cpu 8 --memory 64 --disk 100
lwsp up Qwen/Qwen3-32B --provider modal --gpu H100 --gpu-count 2
```

All settings are listed under [Compute](./configuration.md#compute).

## Rented machines

The first launch builds an image with PyTorch, the engine and your agent. Later launches reuse it, and on Modal the downloaded model too.

To bring your own image, pass `--image`. Add `--use-image-engine` if SGLang or vLLM is already installed in it, for example with `lmsysorg/sglang`.

`--ttl` stops the machine after that many minutes, 6 hours by default, as a safety net. It doesn't save your edits. `lwsp stop` does. Daytona allows at most 24 hours.

On Daytona, `--disk` must have room for the whole model, and CPU and memory are billed next to the GPU. If you don't set them you get a large machine, so ask for what you need, such as `--cpu 4 --memory 32 --disk 60` for a small model.

Some Daytona machines have an NVIDIA driver that is too old for current engines. `lwsp up` checks this before it downloads the model, and stops the machine if so. On December 25, 2026, single RTX 4090s had this problem at times and pairs didn't.

## Your own machine

You need Linux, an NVIDIA driver and `tmux`. From a clone of the repository:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e '.[torch,gpu]' 'vllm==0.36.0' ninja
lwsp up Qwen/Qwen3-4B-Instruct-2507 --provider local --engine vllm --gpu 0 --agent claude
```

For SGLang, use a separate environment and install `'sglang[all]>=1.0.0' torch-memory-saver flashinfer-cubin ninja` instead. `--gpu 0,1` picks GPUs; leave it out to use all of them.

:::warning
The agent isn't isolated here. It runs as you and can reach your files. Use a rented machine or a container if that matters.
:::

To run only the model and control plane, without an agent:

```bash
lwsp serve Qwen/Qwen3-4B-Instruct-2507 --engine vllm
```

## Keys and sign-ins

`lwsp up` sends a rented machine `HF_TOKEN` and the keys of the agent you chose, and no others:

| Agent | Sent if set |
|---|---|
| `claude` | `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN` |
| `codex` | `OPENAI_API_KEY` |
| `agy` | `ANTIGRAVITY_API_KEY`, `GEMINI_API_KEY` |
| Anything else | All of the above, and `OPENROUTER_API_KEY` |

Send others by name with `--forward-env MY_KEY`, or `forward_env = ["MY_KEY"]` in `lwsp.toml`.

**To use your own account instead of an API key, add `--oauth`:**

- **Claude Code:** run `claude setup-token` and put the result in `CLAUDE_CODE_OAUTH_TOKEN`.
- **Codex:** run `codex login`. `lwsp` copies `~/.codex/auth.json` to the machine, never into an image.
- **Antigravity:** the agent's terminal shows a sign-in link.

The matching API key is then left out, so the agent can't fall back to it. `CLAUDE_FORCE_OAUTH=1`, `CODEX_FORCE_AUTH_JSON=1` and `CODEX_AUTH_JSON_PATH` work too.

## If a launch is interrupted

Pressing `Ctrl+C` or closing the terminal during `lwsp up` stops the machine it was starting. If that can't finish, for example because your connection dropped, `lwsp stop NAME` and `lwsp stop --all` also find launches that never completed.

If the process is killed while a machine is still being requested, one can be left behind. Check your provider's dashboard.
