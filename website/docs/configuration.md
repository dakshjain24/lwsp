---
title: Configuration
---

# Configuration

Every setting has one name. In `lwsp.toml` it is a key, and on the command line it is a flag.

```bash
lwsp init      # write a starter lwsp.toml
lwsp config    # print the settings a launch would use, without starting anything
lwsp up        # launch with them
```

```toml
[defaults]                  # used by every launch
profile = "small"           # the profile `lwsp up` uses when you don't name one
agent = "claude"

[profiles.small]
model = "Qwen/Qwen3-4B-Instruct-2507"

[profiles.small.compute]    # where it runs
provider = "modal"
gpu = "L4"

[profiles.small.inference]  # how the model is served
engine = "vllm"
lora_slots = 2
```

## Which value wins

1. A flag
2. The profile
3. `[defaults]`
4. The built-in default

Settings are combined one by one, so a profile that sets only `gpu` keeps the rest of `[defaults.compute]`.

**If you name a model, the default profile is skipped**, so you don't rent hardware meant for another model by accident. `lwsp up` tells you when this happens. To use a profile with a different model, pass both: `lwsp up MODEL --profile small`.

A session is named after its profile unless you set `session`. Commands such as `lwsp attach` and `lwsp stop` find it the same way, so inside a project you rarely need to type the name.

`lwsp serve` reads the same file but ignores the compute settings, because it always runs on the machine you're on.

## Settings

{/* settings: generated */}

### Session

In `[defaults]` or `[profiles.NAME]`.

| `lwsp.toml` | Flag | Default | What it does |
|---|---|---|---|
| `model` | first argument |  | Hugging Face model ID or local folder, such as Qwen/Qwen3-8B |
| `agent` | `--agent`, `-a` | `claude` | Command that starts the coding agent, such as codex or 'claude --model opus' |
| `session` | `--session`, `-s` |  | Name of the session. Unset: the profile's name |
| `port` | `--port` | `8000` | Port of the control plane |
| `browser` | `--browser`, `--no-browser` | `true` | Open the control page in your browser |
| `attach` | `--attach`, `--no-attach` | `true` | Connect your terminal to the agent |
| `oauth` | `--oauth`, `--no-oauth` | `false` | Sign the agent in with your account instead of an API key |
| `plugins` | `--plugin` |  | Plugin to turn on, such as harbor. A list; repeat the flag for more |
| `forward_env` | `--forward-env` |  | Extra environment variable to send to the machine. The agent's own keys and HF_TOKEN are always sent. A list; repeat the flag for more |

### Compute

In `[defaults.compute]` or `[profiles.NAME.compute]`.

| `lwsp.toml` | Flag | Default | What it does |
|---|---|---|---|
| `provider` | `--provider`, `-p` | `modal` | Where to run: a GPU rented from Modal or Daytona, or this machine. One of `modal`, `daytona`, `local` |
| `gpu` | `--gpu`, `-g` |  | GPU type, such as L4 or H100 (Modal's default is L4). On local: CUDA device IDs, such as 0,1 |
| `gpu_count` | `--gpu-count` |  | Number of GPUs (Modal and Daytona only) |
| `cpu` | `--cpu` |  | CPU cores (Modal and Daytona only) |
| `memory` | `--memory` |  | RAM in GiB (Modal and Daytona only) |
| `disk` | `--disk` |  | Disk in GiB (Daytona only) |
| `ttl` | `--ttl` | `360` | Shut the machine down after this many minutes. Unsaved edits are lost (Modal and Daytona only) |
| `image` | `--image` |  | Container image to use instead of the one lwsp builds (Modal and Daytona only) |
| `use_image_engine` | `--use-image-engine`, `--no-use-image-engine` | `false` | Use the engine already installed in `image` (Modal and Daytona only) |
| `cache_volume` | `--cache-volume` | `lwsp-hf-cache` | Volume that keeps downloaded models between sessions (Modal only) |

### Inference

In `[defaults.inference]` or `[profiles.NAME.inference]`.

| `lwsp.toml` | Flag | Default | What it does |
|---|---|---|---|
| `engine` | `--engine`, `-e` | `sglang` | Inference engine. mock needs no GPU and gives fake replies, for testing. One of `sglang`, `vllm`, `mock` |
| `dtype` | `--dtype` | `auto` | Number format to load the model in, such as bfloat16 |
| `context_length` | `--context-length` |  | Longest request in tokens. Unset: the longest the model supports and the GPU can hold |
| `mem_fraction` | `--mem-fraction` |  | Share of GPU memory the engine reserves. Unset: 0.8, or 0.7 for SGLang on GPUs up to 24 GB if the model fits |
| `tp_size` | `--tp-size` |  | Number of GPUs to split the model over. Unset: all of them |
| `max_loss` | `--max-loss` | `0.5` | Refuse an edit when rounding would remove more than this share of it, from 0 to 1 |
| `lora_slots` | `--lora-slots` | `0` | How many versions can be served as LoRAs next to the live one |
| `lora_rank` | `--lora-rank` | `16` | Highest rank a served LoRA may have |
| `engine_args` | `--engine-arg` |  | Extra argument for the engine itself, such as --engine-arg=--enable-metrics. A list; repeat the flag for more |

{/* settings: end */}

## Plugins

`plugins` turns a plugin on. Its own settings go in `[plugins.NAME]`. See [Plugins](./plugins.md).

## Environment variables

Keep keys in the environment, never in `lwsp.toml`. [Keys and sign-ins](./compute.md#keys-and-sign-ins) lists the ones that are sent to a rented machine.

| Variable | What it does |
|---|---|
| `LWSP_API_KEY` | Key for the control plane. Unset: rented machines get a random one |
| `LWSP_URL` | Server used by the Python SDK, and by commands when no session is named. Already set for the agent |
| `LWSP_CONFIG_DIR` | Where sessions and saved edits are kept. Default: `~/.config/lwsp` |
| `LWSP_NO_CHURN_WARN` | Set to `1` to hide the hint about sleeping too often |
