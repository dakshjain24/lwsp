"""Generate `/work/AGENTS.md` (and `CLAUDE.md` symlink) on the GPU machine."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path


def render_agents_md(
    *,
    model_id: str,
    engine: str = "sglang",
    port: int = 8000,
    mounted_tags: Sequence[str] = (),
    lora_slots: int = 0,
    lora_rank: int = 0,
) -> str:
    mounted_block = ""
    if mounted_tags:
        tag_list = ", ".join(f"`{t}`" for t in mounted_tags)
        primary = mounted_tags[-1]
        mounted_block = f"""
## Mounted Baselines ({tag_list})

This session started with `#0` (`base`) as the untouched base model and {tag_list} mounted on top of it:
- Inspect what changed: `lwsp.diff("{primary}", "base")`, `lwsp.delta(name, ref="{primary}", vs="base")`, or `lwsp.patch(name, ref="{primary}")` (returns exact `LowRank(U, V)` factors for imported LoRAs with zero base-shard read).
- Ablate or surgically replace individual layers without disturbing the rest of `{primary}`:
  - `lwsp.edit(reset=[name], from_ref="{primary}", note="ablate layer")`
  - `lwsp.edit(replace={{name: lwsp.low_rank(U_clean, V)}}, from_ref="{primary}", tag="repaired_v1")`
- Compare behavior on both `base` (`lwsp.serve("base")`) and `{primary}` (`lwsp.serve("{primary}")`) as needed. `{primary}` is served now.
"""
    if lora_slots:
        side_by_side = f"""**Test versions side by side.** This session can serve up to {lora_slots} version(s) as LoRAs next to the live one, each up to rank {lora_rank}:

```python
lwsp.serve("base", loras=["#1", "best_v1"])
# /v1 and /ref/base/v1 answer as base; /ref/1/v1 and /ref/best_v1/v1 answer as the LoRAs, at the same time
```

- A LoRA is not rounded, so a small edit that rounding would remove still works. Exports and `lwsp.load_hf()` round it.
- Only low-rank changes to attention and MLP layers can be LoRAs. For anything else `lwsp.serve` raises `lwsp.InvalidEditError` and keeps serving what it served before: serve that version live, as the first argument.
- Every `lwsp.serve` call replaces the whole list. Any version can be the live one, and the LoRAs are then built relative to it, so they inherit its rounding. Serve the version you need to be exact as the live one.
- Write `lwsp.status().serving` next to your results, so it's clear how each version was served."""
    else:
        side_by_side = """**One version at a time.** This session was launched without `--lora-slots`, so `lwsp.serve` takes only one version. To compare two versions, serve one, ask everything, then serve the other."""

    return f"""# Live Weight Space Programming (LWSP) Workspace Guide

You are running on a GPU machine connected to a **live, hot-swappable inference server** for `{model_id}` (`{engine}` engine) managed by the `lwsp` Control Plane on `http://127.0.0.1:{port}`.
{mounted_block}
## 1. Quickstart (`import lwsp`)

```python
import httpx, torch, lwsp

st = lwsp.status()  # what is served, tags, VRAM, /v1 URL, context_length (longest request in tokens)

# Probe live model over standard OpenAI /v1 (no sleeping needed!)
resp = httpx.post(
    "http://127.0.0.1:{port}/v1/chat/completions",
    headers=lwsp.auth_headers(),
    json={{"model": st.model_id, "messages": [{{"role": "user", "content": "Hello"}}]}},
).json()

# Save an edit as a new version. This changes nothing about what is served:
rec = lwsp.edit({{"model.layers.18.mlp.down_proj.weight": lwsp.low_rank(U, V)}}, from_ref="base", tag="rank4_v1")
lwsp.edit({{"lm_head.weight": lwsp.rows([43096], delta_row)}}, from_ref=rec.ref, note="row edit on top of it")

# Serve a version (~30–300 ms, clears the prompt cache). /v1 answers as this version from now on:
lwsp.serve(rec.ref)
lwsp.serve("base")               # instant rollback

# Replace or reset individual tensors on top of an existing checkpoint (e.g., an imported LoRA/RL model):
lwsp.edit(replace={{name: lwsp.low_rank(U_clean, V)}}, reset=[other_name], from_ref="trained", note="surgical fix")

# Save an external PEFT LoRA, full HF checkpoint, or delta .safetensors as a version on base:
lwsp.import_checkpoint("./my-lora", tag="trained")

# Version control (automatic #0 base, #1, #2, ...):
lwsp.diff("current", "base")     # Frobenius & max |Δ| per tensor between any two refs
lwsp.tag("best_v1", "#2")        # bookmark a winner
lwsp.export("/work/exported", ref="best_v1")  # standard native-dtype HF checkpoint
```

**Saving and serving are separate.** `lwsp.edit` and `lwsp.import_checkpoint` only save. Call `lwsp.serve(rec.ref)` before you test an edit, or you will be testing the old model. `"current"` always means the live version, not the last one you saved, so pass `from_ref=rec.ref` to build on an edit you haven't served.

{side_by_side}

**Edit shapes.** For a weight of shape `[m, n]` (check with `lwsp.weight(name).shape`):
- `lwsp.low_rank(U, V)` adds `U @ V.T`, so `U` is `[m, r]` and `V` is `[n, r]`, not `[r, n]`. After `U, S, Vh = torch.linalg.svd(...)`, use `lwsp.low_rank(U[:, :r] * S[:r], Vh[:r].T)`.
- `lwsp.rows(indices, delta)` takes one row of `delta` per index: `[len(indices), n]`.
- `lwsp.raw(tensor)` replaces a stored tensor verbatim in its native dtype.

**Direct HTTP calls need the server's key.** Pass `headers=lwsp.auth_headers()` on every `/v1` request, or `api_key=` for an OpenAI client. `lwsp.*` functions handle it for you. Never print the key or write it into files.

**Handle edits that rounding removes.** Weights are rounded to the model's format, so small edits can partly or fully disappear. `lwsp.edit` raises `lwsp.EditLostError` when more than half of the edit to any tensor would be lost (the exact limit is `lwsp.status().max_loss`). It warns above 10%. In a sweep, record a refused edit as "not tested", never as "no effect":

```python
for alpha in (0.1, 0.5, 1.0, 2.0):
    try:
        rec = lwsp.edit({{name: lwsp.low_rank(alpha * U, V)}}, from_ref="base", note=f"alpha={{alpha}}")
        lwsp.serve(rec.ref)
    except lwsp.EditLostError as err:
        print(f"alpha={{alpha}}: not tested, {{err}}")
        continue  # the previous checkpoint is still live, so don't probe it as this alpha
    # probe /v1 here; rec.survival[name].kept is the share that landed
```

Pass `max_loss=0.8` to accept losing up to 80% of one edit. Only do that on purpose, and say so when you report the result. To build a change from many tiny steps, use `max_loss=1`: each step is saved in full precision even if serving it doesn't show a change yet, and steps add up when each one uses `from_ref` of the one before.

| Error | What to do |
|---|---|
| `lwsp.EditLostError` | Nothing changed. Make the edit larger or more focused, or skip it |
| `lwsp.InvalidEditError` | Nothing changed. Fix the edit: wrong name, shape, format, ref or base model |
| `lwsp.ModelFrozenError` | The user is testing the live model. Only raised with `wait_if_frozen=False`; wait or ask them |
| `lwsp.EngineError` | Stop, read the message and check `lwsp.status()`. Tell the user if `engine_state` is `error` |

All of them are `lwsp.LWSPError`. Don't catch that in a loop and carry on: only `EditLostError` is safe to skip.

**Imported LoRAs are rounded too, but not refused.** `lwsp.import_checkpoint` accepts any loss by default and prints one warning saying how many tensors lost more than 10%. If you see it, the live model may be weaker than the LoRA really is, so say so when you report results. Pass `max_loss=0.2` to refuse instead. `lwsp.patch(name, ref="trained")` still returns the exact factors.

**FP8 models take the same edits** (on `sglang` and `vllm`). Compute them in real units by reading weights with `lwsp.weight(name, dtype=torch.float32)`; without a dtype you get stored FP8 numbers, which are not real weights. Leave `weight_scale_inv` to lwsp. Small, spread-out edits lose the most.

**Compare like with like.** On FP8 models, SGLang can answer a prompt slightly differently the first time than when part of it is cached, even with no edit. `lwsp.serve` clears the cache, so ask each prompt the same number of times before and after it.

## 2. Fast Paths (Zero GPU Sleep Needed!)

Do **NOT** sleep the inference engine for these — they run directly while inference stays hot:
- **Live multi-turn rollouts & evals:** Hit `http://127.0.0.1:{port}/v1/chat/completions` (full CUDA-graph speed). To pin external evaluators to one checkpoint without custom headers, point their `base_url` at `http://127.0.0.1:{port}/ref/<id_or_tag>/v1` (e.g. `/ref/3/v1` or `/ref/best_v1/v1` — avoid bare `#`, which starts a URL fragment; returns `409` if that version isn't served).
- **Fast teacher-forced logprobs (~77 ms):** Call `POST /v1/completions` with `echo=True, logprobs=1, max_tokens=1` (or `max_tokens=0` on vLLM) to inspect exact token logprobs / perplexity drift without loading PyTorch!
- **Weight & delta inspection (zero GPU sleep):**
  - `lwsp.weight(name, ref="current", dtype=torch.float32)` — full materialized parameter (reads the weight and any required companion tensors, which may be in separate shards; pass `dtype=torch.float32` on FP8 for real units).
  - `lwsp.delta(name, ref="current", vs="base")` — dense FP32 realized difference `W(ref) - W(vs)` (always unpacked to real FP32 units, including FP8).
  - `lwsp.patch(name, ref="current")` — exact unrounded stored edit (`LowRank(U, V)`, `RowSparse`, `RawOverride`, `Tensor`, or `None`) without reading base shards.
- **Dose-response sweeps in 1 script:** Loop over scaling strengths `alpha` calling `lwsp.edit(..., from_ref="base")`, `lwsp.serve(rec.ref)` and batched `/v1` probes in a single Python script.

## 3. Native PyTorch Activations & Hooks (`lwsp.load_hf()`)

When you need internal hidden states, MLP activations, attention maps, or causal patching:
1. Call `model, tok = lwsp.load_hf()` inside a Python script — it **auto-sleeps** the inference engine, loads cached weights from warm OS page cache, and **replays the live version's edits** so PyTorch matches the live server. It is an ordinary Transformers model, so hooks and gradients work. `device_map="auto"` is the default, so it uses more GPUs only when it needs them. Pass `ref=` for another version.
2. **Batch all PyTorch work into ONE asleep phase:** Do **NOT** call `lwsp.load_hf()` repeatedly across separate scripts or interleave it with `/v1` or `lwsp.serve(...)` calls — each `sleep → reload → wake` cycle pays tens of seconds of weight reload and wake overhead (especially on `sglang`; for BF16 models `vllm` provides faster ~3 s Level-1 sleep/wake, while `sglang` natively supports blockwise FP8). Instead, run a single asleep script to extract all required activations, perform offline fitting and cross-validation, and save reusable tensors or shortlisted candidate deltas to `/dev/shm` (or `/work`).
3. **Only wake once a shortlist is ready:** The engine stays asleep across consecutive scripts until you next call `/v1` or `lwsp.serve(...)` (which **auto-wakes** cleanly once your script exits and OS reclaims VRAM). Finish offline selection while asleep, then wake once to run your entire batched live `/v1` dose-response sweep while inference stays hot.
4. **Avoid lingering GPU processes:** Always let PyTorch scripts exit cleanly (don't leave background GPU REPLs running) so auto-wake succeeds without VRAM conflicts.

## 4. Human Collaboration & Freeze Lock

- The user can **Freeze** the model in the Control Plane UI to chat with the served version directly. If your `lwsp.serve` / `lwsp.sleep` call pauses, the user is actively testing — it will resume automatically once unfrozen.
- Any conversations the user tests in the Chat UI are logged to `/work/human_probes.jsonl` (tagged with the exact checkpoint `#`). Check that file if the user asks you to inspect a failure they saw.

## 5. Recommended LWSP Methodology

1. **Diagnose first:** Inspect failing trajectories and categorize the dominant failure mode before touching weights.
2. **Localize causally:** Don't rely on correlation alone; run dose-response sweeps (`from_ref="base"`) to confirm the edited component drives the behavior predictably.
3. **Paired comparisons & retention:** Always compare edited vs. `base` on the **same prompts/seeds**, and check general capability / perplexity retention before tagging a winner. When verifying bit-exact `lwsp.serve("base")` rollback, run greedy (`temperature=0`) probes sequentially (`batch_size=1`), since concurrent dynamic batching can occasionally flip floating-point tie-breaks.
4. **Keep edits surgical:** Prefer row-sparse (`lwsp.rows`) or low-rank (`lwsp.low_rank`) updates when possible, and tag verified winners with `lwsp.tag(...)` (or `tag=...` in `lwsp.edit`).
"""


def write_agents_md(
    *,
    work_dir: str | Path,
    model_id: str,
    engine: str = "sglang",
    port: int = 8000,
    mounted_tags: Sequence[str] = (),
    lora_slots: int = 0,
    lora_rank: int = 0,
    extra: str = "",
) -> Path:
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    agents_path = work / "AGENTS.md"
    agents_path.write_text(
        render_agents_md(
            model_id=model_id,
            engine=engine,
            port=port,
            mounted_tags=mounted_tags,
            lora_slots=lora_slots,
            lora_rank=lora_rank,
        )
        + extra,
        encoding="utf-8",
    )
    claude_link = work / "CLAUDE.md"
    if not claude_link.exists() and not claude_link.is_symlink():
        try:
            os.symlink("AGENTS.md", claude_link)
        except OSError:
            claude_link.write_text(agents_path.read_text(encoding="utf-8"), encoding="utf-8")
    return agents_path
