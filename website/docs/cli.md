---
title: Commands
---

# Commands

Two rules cover most of them:

- Commands about a **session** take its name first: `lwsp stop my-session`.
- Commands about **versions** take the version first and the session as `-s`: `lwsp switch best_v1 -s my-session`.

Leave the name out to use your default profile's session. These flags work on every command about a session or its versions:

| | |
|---|---|
| `--profile` | Use another profile's session |
| `--config` | Read another settings file |
| `--url` | Talk to any control plane by its address, without a saved session (`logs` and version commands) |

A version is `base`, a number such as `'#2'` (quoted, because `#` starts a shell comment), a tag, or `current` for the live one.

## Common tasks

```bash
# See what is running, reconnect, read logs
lwsp status
lwsp attach
lwsp logs --follow

# Look at versions and choose what is served
lwsp checkpoints
lwsp switch best_v1
lwsp switch base --lora best_v1    # both at once; needs --lora-slots at launch

# Bring results home
lwsp pull --ref best_v1            # one version, as a small file
lwsp pull --repo -o my-run         # every version, and the agent's chat
lwsp materialize my-run --ref best_v1 -o my-model

# Finish: saves the edits first, then stops the machine
lwsp stop
```

## Saving and resuming

Edits live on the rented machine. `lwsp stop` downloads them, with the agent's chat, to `~/.config/lwsp/saved/` and prints the command that resumes from there. If the download fails, the machine keeps running so you can try again. `--no-save` stops it anyway.

:::warning
A machine that reaches its time limit (`--ttl`) takes unsaved edits with it. For long runs, keep a copy up to date:

```bash
while sleep 600; do lwsp pull --repo -o my-run --overwrite; done
```
:::

`lwsp up MODEL --from my-run` starts again from a saved session, on any provider. `--with my-lora` starts from a trained LoRA, a fine-tuned model or a delta file instead.

## All commands

{/* commands: generated */}

### `lwsp init`

Write a starter lwsp.toml. Never replaces a file.

| | |
|---|---|
| `--config` | Settings file [default: ./lwsp.toml] |

### `lwsp profiles`

List the profiles in lwsp.toml. The default has a star.

### `lwsp config`

Print the settings `lwsp up` would use, without starting anything. Takes the same flags.

Also takes the flags for every setting in [Configuration](./configuration.md#settings).

| | |
|---|---|
| `--config` | Settings file [default: ./lwsp.toml] |
| `--profile` | Profile to use from the settings file |

### `lwsp up`

Start a session: a GPU, the live model, and a coding agent that can edit it.

Also takes the flags for every setting in [Configuration](./configuration.md#settings).

| | |
|---|---|
| `--config` | Settings file [default: ./lwsp.toml] |
| `--profile` | Profile to use from the settings file |
| `--dry-run` | Print the settings without starting anything |
| `--verbose`, `-v` | Show all output while the machine is set up |
| `--from` | Folder or .tar.gz from `lwsp stop` or `lwsp pull --repo` |
| `--from-ref` | Version to serve first [default: the one served last] |
| `--resume-chat`, `--no-resume-chat` | Continue the agent's saved chat |
| `--with` | Put a LoRA, a fine-tuned model or a delta file on top of the base model. Repeat for more; the last is served |
| `--with-rank` | Reduce fine-tuned models to this rank |
| `--with-atol` | Skip tensors of fine-tuned models that changed by no more than this [default: 0.0] |
| `--with-max-loss` | Refuse them when rounding would remove more than this share, from 0 to 1 [default: 1.0] |

### `lwsp attach`

Connect your terminal to the agent again.

### `lwsp key`

Print a session's API key, e.g. `export LWSP_API_KEY="$(lwsp key my-session)"`.

### `lwsp status`

Show running sessions, and which version each one serves.

### `lwsp logs`

Show what the control plane and the engine have logged.

| | |
|---|---|
| `--source` | Which log to show [default: all] |
| `--lines`, `-n` | How many recent lines to show [default: 100] |
| `--follow`, `-f` | Keep showing new lines until Ctrl+C. With `all`, new events |

### `lwsp stop`

Save a session's edits, then shut its machine down so it stops costing money.

| | |
|---|---|
| `--all` | Stop every session, on every provider |
| `--save`, `--no-save` | Download the edits and the agent's chat first |

### `lwsp checkpoints`

List the saved versions, with their tags and notes.

| | |
|---|---|
| `FOLDER` | A downloaded session to read, instead of a running one |

### `lwsp switch`

Choose which saved versions are served, like `lwsp.serve` in Python.

| | |
|---|---|
| `REF` | Version to make live, such as '#2', best_v1 or base |
| `--lora` | Version to serve as a LoRA next to it. Repeat for more; needs --lora-slots at launch |

### `lwsp tag`

Name a version, or move an existing name to it.

| | |
|---|---|
| `NAME` | Tag, such as best_v1 |
| `REF` | Version to tag [default: current] |

### `lwsp prune`

Delete the versions that have no tag and aren't being served.

| | |
|---|---|
| `--keep` | Another version to keep. Repeat for more |

### `lwsp pull`

Download one version as a small delta file, the whole session, or a complete model.

| | |
|---|---|
| `--ref` | Version to download [default: current] |
| `--repo` | Download the whole session: every version, your chats and the agent's history |
| `--full` | Download a complete Hugging Face model |
| `--output`, `-o` | File or folder to write |
| `--agent-state`, `--no-agent-state` | With --repo, include the agent's chat history |
| `--archive` | With --repo or --full, keep the archive instead of unpacking it |
| `--overwrite` | Replace a folder that already has files in it |

### `lwsp materialize`

Build a complete Hugging Face model on this machine from a download. Needs PyTorch, but no server or GPU.

| | |
|---|---|
| `SOURCE` | Downloaded delta file or session folder |
| `--output`, `-o` | Folder for the Hugging Face model |
| `--ref` | Version to build, when SOURCE is a session [default: current] |
| `--model`, `-m` | Base model ID or folder [default: the one named in SOURCE] |
| `--standalone` | Copy unchanged files instead of linking to the base model |

### `lwsp serve`

Run the control plane and engine on this machine, without an agent. Stops with Ctrl+C.

Also takes the flags for `port`, `plugins` and the inference settings in [Configuration](./configuration.md#settings).

| | |
|---|---|
| `--config` | Settings file [default: ./lwsp.toml] |
| `--profile` | Profile to use from the settings file |
| `--host` | Address to listen on. Use 0.0.0.0 to accept other machines, and set a key [default: 127.0.0.1] |
| `--engine-port` | Port the engine uses behind the control plane [default: 30000] |
| `--work-dir` | Folder for checkpoints and logs [default: ./.lwsp-work/NAME] |
| `--api-key` | Key that requests must carry |
| `--with` | Put a LoRA, a fine-tuned model or a delta file on top of the base model. Repeat for more; the last is served |
| `--with-rank` | Reduce fine-tuned models to this rank |
| `--with-atol` | Skip tensors of fine-tuned models that changed by no more than this [default: 0.0] |
| `--with-max-loss` | Refuse them when rounding would remove more than this share, from 0 to 1 [default: 1.0] |

{/* commands: end */}
