---
title: Python SDK
---

# Python SDK

On the GPU machine, `import lwsp` just works. From elsewhere, set `LWSP_URL` and `LWSP_API_KEY`, or use `lwsp.Client(url, api_key=...)`, which has the same methods. When you call `/v1` yourself, pass `headers=lwsp.auth_headers()`.

## Edit weights (`lwsp.edit`)

Pass standard PyTorch tensors or NumPy arrays directly. `lwsp.edit` saves them as an immutable checkpoint `#N` and prints what is still being served. It doesn't change the live model: [`lwsp.serve`](#serve-versions-lwspserve) does.

`from_ref` is the version to build on. Its default, `"current"`, means the live version, not the last one you saved, so pass `from_ref=rec.ref` to build on an edit you haven't served.

```python
import torch, lwsp

# 1. Dense additive delta (W_base + delta_W)
lwsp.edit({"model.layers.18.mlp.down_proj.weight": delta_W}, note="dense mlp")

# 2. Row-sparse (lm_head.weight[rows] += delta_row — ~160 KB instead of 1.2–2.5 GB)
lwsp.edit({"lm_head.weight": lwsp.rows([43096], delta_row)}, note="boost token")

# 3. Low-rank factored update (W_base + U @ V.T), with optional atomic tag
lwsp.edit(
    {"model.layers.18.mlp.down_proj.weight": lwsp.low_rank(U, V)},
    from_ref="base",
    tag="rank4_v1",
    note="rank-4 sweep",
)

# 4. Raw override using tensors in their native dtypes (FP8 also accepts edits 1–3)
lwsp.edit(
    {
        "model.layers.18.mlp.down_proj.weight": lwsp.raw(w_fp8),
        "model.layers.18.mlp.down_proj.weight_scale_inv": lwsp.raw(s_fp8),
    },
    note="fp8 raw layer edit",
)

# 5. Surgical per-tensor replace & reset on top of an existing checkpoint (e.g., an imported LoRA/RL model)
lwsp.edit(
    replace={"model.layers.27.mlp.down_proj.weight": lwsp.low_rank(U_clean, V)},
    reset=["model.layers.28.mlp.down_proj.weight"],
    from_ref="trained",
    tag="repaired_v1",
)
```

For additive FP8 edits, supply only the weight change. LWSP manages the block scales. To switch from an additive edit to a raw replacement, supply both the weight and its scale in the same call. To use the original scale instead, start a new branch with `from_ref="base"`.

## Serve versions (`lwsp.serve`)

`lwsp.serve` states exactly what the engine serves, and replaces whatever it served before:

```python
lwsp.serve("best_v1")                        # best_v1 is now live: /v1 answers as it
lwsp.serve("base", loras=["best_v1", "#4"])  # three versions at once (needs --lora-slots 2 at launch)
lwsp.status().serving                        # live='#0' loras=['#2', '#4']
```

| Address | Answers as |
|---|---|
| `/v1`, `/ref/base/v1` | the live version |
| `/ref/best_v1/v1`, `/ref/4/v1` | that version, as a LoRA on top of the live one |
| any other `/ref/...` | `409`, with the versions that are being served |

- **The live version is written into the engine's weights, so it is rounded** to the model's number format. **LoRAs aren't**, so an edit too small to survive that still works. Write `lwsp.status().serving` next to your results, because the same version can score slightly differently each way.
- **Only low-rank changes to attention and MLP layers can be LoRAs**, up to the `--lora-rank` of the session. Word tables, `lm_head`, norms, single experts and `lwsp.raw` can't. `lwsp.serve` never falls back to something else: it raises `InvalidEditError`, and what was served stays up.
- **Any version can be the live one.** The LoRAs are then built from the difference to it, and changes both versions share cancel out. They also inherit its rounding, so `loras=["base"]` on top of a live edit is close to the original but not exact. Make the version you need to be exact the live one.
- **`lwsp.serve` waits for running requests to finish**, and new ones wait until it is done.
- **Sleeping and waking** brings back exactly what was served.

From your computer, `lwsp switch base --lora best_v1` does the same.

## Import trained models (`lwsp.import_checkpoint`)

Save a trained PEFT LoRA, a full fine-tuned/RL Hugging Face model, or a standalone delta `.safetensors` as a version on `#0` (`base`), so you can serve, diff, dissect, and repair it against the untouched base model:

```python
# Auto-detects PEFT LoRA, full HF checkpoint (streamed server-side diff), or delta .safetensors
lwsp.import_checkpoint("./my-lora", tag="trained")
lwsp.serve("trained")                         # or lwsp.serve("base", loras=["trained"])
lwsp.import_checkpoint("./qwen3-4b-rl", tag="rl", rank=32, atol=1e-5)
```

At launch time, pass `--with [TAG=]SOURCE` (repeatable) to `lwsp up` or `lwsp serve`:

```bash
lwsp up Qwen/Qwen3-4B-Instruct-2507 --with trained=./my-lora
lwsp up Qwen/Qwen3-4B-Instruct-2507 --with sft=./sft-lora --with rl=org/qwen3-4b-rl --with-rank 32
```

`--with` makes the last one named live.

**Serving a LoRA as the live version can lose part of it.** It is merged into the model's weights and rounded to their format, usually bf16. LoRAs tend to make tiny changes to almost every weight, and changes smaller than bf16 can store are rounded away. On one rank-8 LoRA for Qwen3-4B, 248 of 252 tensors lost more than 10%.

- By default an import accepts any loss and prints one warning with the number of tensors affected and the worst one. `rec.survival` has the numbers for each tensor.
- Set a limit to refuse instead, with `EditLostError`: `lwsp.import_checkpoint("./my-lora", max_loss=0.2)`, or `--with-max-loss 0.2` on `lwsp up` and `lwsp serve`. At launch, a refused import stops the machine.
- The session's own `max_loss` applies to `lwsp.edit` only, not to imports.
- The original LoRA factors stay in the checkpoint at full precision, and `lwsp.patch(name, ref="trained")` returns them.
- To avoid the loss, serve it as a LoRA: `lwsp.serve("base", loras=["trained"])`.

## Read weights while the model runs

These read from disk, so the live model keeps running:
- `lwsp.weight(name, ref="current")` — full materialized parameter (pass `dtype=torch.float32` on FP8 for real units).
- `lwsp.delta(name, ref="current", vs="base")` — dense FP32 realized difference `W(ref) - W(vs)` (always unpacked to real FP32 units, including FP8).
- `lwsp.patch(name, ref="current")` — exact unrounded stored edit (`LowRank(U, V)`, `RowSparse`, `RawOverride`, `Tensor`, or `None`) without reading base shards.

```python
w_lm = lwsp.weight("lm_head.weight")                                               # full parameter of the live version
w_base = lwsp.weight("model.layers.18.mlp.down_proj.weight", ref="base", dtype="float32")
dw = lwsp.delta("model.layers.27.mlp.down_proj.weight", ref="trained", vs="base")  # dense FP32 W(trained) - W(base)
lr = lwsp.patch("model.layers.27.mlp.down_proj.weight", ref="trained")             # exact LowRank(U, V)
```

## Sweep an edit's strength

```python
import httpx, lwsp

for alpha in [0.5, 1.0, 1.5, 2.0, 2.5]:
    try:
        rec = lwsp.edit(
            {"model.layers.18.mlp.down_proj.weight": lwsp.low_rank(alpha * U, V)},
            from_ref="base",
            note=f"alpha={alpha}",
        )
        lwsp.serve(rec.ref)
    except lwsp.EditLostError as err:
        print(alpha, "not tested:", err)
        continue  # the previous checkpoint is still live
    r = httpx.post(
        "http://127.0.0.1:8000/v1/completions",
        headers=lwsp.auth_headers(),
        json={"model": lwsp.status().model_id, "prompt": "...", "max_tokens": 32, "temperature": 0.0},
    ).json()
    print(rec.ref, alpha, r["choices"][0]["text"])
```

## Errors

Every error from the server is a `lwsp.LWSPError` (a `RuntimeError`), and its message says what to do next:

| Error | Meaning | Model changed? |
|---|---|---|
| `EditLostError` | Rounding would remove more of the edit than `max_loss` allows. `err.survival` has the numbers | No |
| `InvalidEditError` | Wrong name, shape, format, ref or base model (also a `ValueError`) | No |
| `ModelFrozenError` | The model is frozen and you passed `wait_if_frozen=False` | No |
| `EngineError` | The engine or server failed, or didn't answer | See the message and `lwsp.status()` |

`max_loss` is the largest share of an edit that rounding may remove, checked for each tensor. The default is `0.5`. Edits that lose more than 10% but stay under the limit are saved with one warning, however many tensors they touch.

```python
lwsp.edit(edit, max_loss=0.8)                               # one edit
lwsp.import_checkpoint("./my-lora", max_loss=0.2)           # one import (the default accepts any loss)
```

Set it for every edit in a session with `--max-loss`, or in `lwsp.toml`:

```toml
[defaults.inference]
max_loss = 0.8
```

`lwsp.status().max_loss` shows the limit in use. Raw replacements (`lwsp.raw`) are stored exactly, so they aren't checked.

`max_loss=1` accepts any loss. Use it for a small edit you will serve as a LoRA. Checkpoints keep the running total in full precision, so many tiny edits, each made from the last with `from_ref`, can also add up to one that survives rounding.

## Manage versions

```python
lwsp.status()                            # Active ckpt #, tags, freeze/sleep state, GPU VRAM & churn stats
lwsp.checkpoints()                       # List all immutable checkpoints (ref, parent, tags, touched_tensors, note)
lwsp.diff(a="current", b="base")         # Per-tensor kind, frob_norm, rel_frob_norm, max_abs
lwsp.tag("best_v1")                      # Tag the live version (creates or moves tag)
lwsp.tag("alpha_1_5", ref="#4")          # Tag a specific earlier checkpoint
lwsp.serve("base")                       # Serve any tag or #N (~50–300 ms) without deleting newer history
lwsp.prune()                             # Delete untagged checkpoints that aren't served (keeps #0)
lwsp.prune(keep_refs=["#3"])             # Preserve specific additional checkpoints
lwsp.export("/work/out")                 # Instant zero-copy HF dir (symlinks + rewritten touched shards)
lwsp.export("/work/hub", standalone=True)# Self-contained HF dir (no symlinks) for HF Hub upload
```

## Download versions

```python
lwsp.download_delta("best.safetensors", ref="best_v1")   # one version
lwsp.download_repo("my-run")                             # every version, and the agent's chat
lwsp.download_model("my-model", ref="best_v1")           # a complete Hugging Face model
```

Pass `overwrite=True` to replace a folder that isn't empty. `lwsp pull` does the same from the command line.

## Use PyTorch (`lwsp.load_hf`)

```python
model, tok = lwsp.load_hf()              # the live version
model, tok = lwsp.load_hf(ref="best_v1") # or any other
```

This puts the engine to sleep, loads the model and applies the version, so hooks, activations and gradients see the same weights as the live model. Let your script exit to free the GPU. The next request or `lwsp.serve` wakes the engine.

Each round trip costs seconds to minutes, so do all your PyTorch work in one script. Save tensors you want to keep to `/dev/shm`. To look at a few weights, use `lwsp.weight` instead, which needs no sleep. `lwsp.status()` counts sleeps and the time they took.
