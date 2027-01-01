---
title: Control plane
---

# Control plane

One address serves everything: the control page, the chat page, the OpenAI API and the API behind `import lwsp`. `lwsp up` prints it and opens the control page.

## Control page (`/control`)

- **Versions:** the history as a tree, newest first, with each version's tags, note and number of changed tensors. **Serve** makes a version live, and you can tag or download it. With `--lora-slots`, **+ LoRA** serves it next to the live version instead.
- **Freeze Model:** nothing changes while you test. If the agent tries to switch versions or put the engine to sleep, it waits until you unfreeze. It can still save edits.
- **GPU and logs:** memory use, and every save, switch and sleep as it happens.

## Chat page (`/chat`)

- Pick any version being served, or choose **Compare all** to get replies from every one side by side.
- Each reply is labelled with the version that wrote it.
- Conversations are saved to `/work/human_probes.jsonl` on the machine. You can tell the agent: *"Look at my last chat and fix what went wrong on turn 2."*

The agent keeps working while you chat. Freeze the model first if you want it to hold still.

## OpenAI API

Point any OpenAI client at one of these:

| Address | Answers as |
|---|---|
| `/v1` | The live version, whatever it is at the time |
| `/ref/best_v1/v1`, `/ref/3/v1` | Exactly that version, or `409` if it isn't being served |

This works from your laptop too: `lwsp status` shows the address of a rented machine, and [Keys](#keys) shows how to get its key. An agent also needs [tool calling](./inference.md#tool-calling) turned on.

**Use a `/ref/` address for evaluations**, so that a switch halfway through can't mix two versions in one score. If you can't change the address, send the header `X-LWSP-Require-Snapshot: #3`. Every reply says which version gave it in `X-LWSP-Snapshot`.

## Keys

Sessions on rented machines always need a key. `lwsp` uses `LWSP_API_KEY` if you set it and makes a random one if not. Its own commands, pages and Python library use the key by themselves. For other clients, print it:

```bash
export OPENAI_BASE_URL="https://.../ref/best_v1/v1"
export OPENAI_API_KEY="$(lwsp key)"
```

The key can be sent as `Authorization: Bearer KEY`, `X-API-Key: KEY` or `?api_key=KEY`.

`lwsp serve` and `--provider local` accept connections from the same machine only, so a key is optional there. If you use `lwsp serve --host 0.0.0.0`, set one.
