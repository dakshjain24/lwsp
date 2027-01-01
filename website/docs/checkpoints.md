---
title: Versions
---

# Versions

Versions work much like commits in Git. Every `lwsp.edit` and `lwsp.import_checkpoint` saves a new one, `#1`, `#2` and so on, on top of an earlier one. `#0`, also called `base`, is the original model. Versions never change.

```python
a = lwsp.edit({...}, from_ref="base")            # #1
b = lwsp.edit({...}, from_ref=a.ref)             # #2, everything in #1 plus this edit
c = lwsp.edit({...}, from_ref=a.ref, tag="alt")  # #3, a second branch from #1
lwsp.diff("#3", "#2")                            # what differs between two versions
lwsp.serve("alt")                                # make #3 live
```

```text
#3  alt
│ #2
├─╯
#1
│
#0  base
```

- **Edits build on the live version** unless you pass `from_ref`.
- **Go back by serving an earlier version.** Nothing is undone or lost, and `base` is always the exact original.
- **Tags are names you can move**, like branches. `lwsp prune` deletes versions that have no tag and aren't being served.
- **There is no command to combine two branches.**

The control page draws this history as a tree, with a dashed line where versions were deleted. `lwsp checkpoints` lists it in the terminal, with each version's parent.

## How they are stored

They are kept in `/work/.lwsp/ckpts/`:

- `index.json` lists each version's parent, tags, note and statistics, and which one is live.
- `0001.safetensors` and so on hold the changes. A version with no edits needs only its entry in `index.json`.

**Each file holds the total change from the original model**, including what the version got from its parents. A Git commit is a full snapshot in the same way. So any version can be served, exported or shared with just its own file, and deleting one never breaks another. Additive edits accumulate in FP32. Raw replacements keep the supplied tensor values.

## Checked against the base model

A delta only makes sense on the weights it was made from. Each checkpoint therefore stores a SHA-256 of every original tensor in an edited parameter’s group (`base_sha256`), plus the Hugging Face commit when it is known (`base_revision`). lwsp compares them whenever it loads a checkpoint, including `lwsp up --from`, uploads and `lwsp materialize`, and refuses to continue if they differ.

- The model's location doesn't matter: the same weights in another folder or cache pass.
- For block-scaled FP8, new versions fingerprint both the weight and its scale, even if a raw edit replaces only one of them. Unrelated parameters are skipped.
- The same model in another dtype counts as different weights.
- Checkpoints saved before this check existed still load, with a warning when they come from outside the running session.

## File format (`lwsp-delta/v1`)

| Edit Kind | Safetensors Keys | Math | Typical Size (8B / 30B) |
| :--- | :--- | :--- | :---: |
| **Dense (FP)** | `<param_name>` (`float32`) | `(base.float() + delta).to(native)` | `201 MB` / `356 MB` |
| **Row-Sparse (FP)** | `<param_name>::rows` (`int64[k]`), `<param_name>::delta` (`float32[k, d]`) | `base[rows] += delta` in FP32 | `160 KB` / `205 KB` |
| **Low-Rank (FP)** | `<param_name>::U` (`float32[m, r]`), `<param_name>::V` (`float32[n, r]`) | `base + U @ V.T` in FP32 | `1.0 MB` / `1.4 MB` per layer |
| **Raw Override (`lwsp.raw(...)`)** | `<param_name>::raw` (native dtype, e.g. `float8_e4m3fn`) | Verbatim replacement | Native tensor size |

## Why full precision?

Models are usually stored as bf16, which keeps only about two or three significant digits. Adding small edits to it one after another loses more each time. `lwsp` adds them up in 32-bit instead and rounds the cumulative change when it builds the weight for measurement, reading, export or serving. That is why going back to `base` gives exactly the original weights.

FP8 models work the same way: `lwsp` unpacks the layer, applies the change and packs it again.

`lwsp.export` and `lwsp pull --full` write a normal Hugging Face model in the original format.

## Did the edit survive rounding?

The served weight is rounded to the model's own format, so part of a small edit can disappear. Every checkpoint reports this in `rec.survival[name]`, compared with its parent:

- `kept`: how much of the requested change landed (`1.0` = all of it, `0.0` = rounded away).
- `rounding_error`: the size of the rounding noise relative to the edit.

`lwsp.edit` refuses an edit with `EditLostError` when any tensor would lose more than `max_loss` (50% by default), and warns above 10%. See [Errors](./sdk.md#errors). The change statistics (`frob_norm`, `n_changed_params`, `max_abs`) also describe the weights after rounding, not the request.

## Editing FP8 models

Dense, row and low-rank edits work on FP8 layers stored as `F8_E4M3` with a per-block `weight_scale_inv`, the layout Qwen's FP8 models use for their layers. If an edit exceeds a block’s range, the scale grows and the whole block is repacked. This can change neighboring values. In blocks that keep their scale, untouched values keep their exact bytes.

- Live FP8 edits work on both engines.
- Compute edits in real units: `lwsp.weight(name, dtype=torch.float32)`.
- `kept` on one real layer (Qwen3-8B, layer 18 `down_proj`, norm about 186):

| Edit | bf16 | FP8 |
| :--- | :---: | :---: |
| Rank-1 across the layer, norm 1 | 99% | 31% |
| Rank-1 across the layer, norm 5 | 100% | 85% |
| Rank-1 across the layer, norm 15.8 | 100% | 99% |
| Remove one random direction | 100% | 68% |
| One row, norm 1 | 100% | 100% |

INT8, GPTQ, AWQ, MXFP4 and other quantized formats accept only `lwsp.raw(...)` replacements, and bitsandbytes-style 4-bit models cannot be opened.

## Take versions with you

```bash
lwsp pull --ref best_v1 -o best.safetensors    # one version
lwsp pull --repo -o my-run                     # all of them, and the agent's chat
lwsp pull --full --ref best_v1 -o my-model     # a complete model
```

If you already have the base model on your computer, skip the big download and build the complete model there:

```bash
lwsp materialize best.safetensors -o my-model
lwsp materialize my-run --ref best_v1 -o my-model
```

The weights are the same, bit for bit. Unchanged files are links to your Hugging Face cache; add `--standalone` to copy them, for example before uploading.
