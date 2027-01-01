---
title: Inference
---

# Inference

`--engine` chooses what serves the model.

| | `sglang` (default) | `vllm` |
|---|---|---|
| Tested with | SGLang 1.0.1 | vLLM 0.36.0 |
| Swap one 100 MB layer | 57 ms | 163 ms, measured inside the engine |
| Sleep and wake, for PyTorch | 12.3 s | 3.1 s |
| bf16 and FP8 models | Yes | Yes |
| Several GPUs | Yes | Yes |
| Other quantized formats | Whole-tensor replacement only | Untested |

Measured with Qwen3-8B on one L4 (24 GB). Speeds depend on the model and GPU.

**Choose vLLM if you switch often between the live model and PyTorch**, or if the model fills more than half of a small GPU. Otherwise either works.

All settings are listed under [Inference](./configuration.md#inference). Anything else the engine accepts can be passed through, for example `--engine-arg=--max-num-seqs=32`.

## Tool calling

Agents need the engine to turn the model's text into OpenAI tool calls. This is off by default, because the right parser depends on both the model and the engine. Set it in `lwsp.toml`:

```toml
[defaults.inference]
# vLLM needs both
engine_args = ["--enable-auto-tool-choice", "--tool-call-parser=hermes"]
```

or at launch:

```bash
lwsp up Qwen/Qwen3-4B-Instruct-2507 --engine sglang --engine-arg=--tool-call-parser=qwen
```

| Model | vLLM parser | SGLang parser |
|---|---|---|
| Qwen3 | `hermes` | `qwen` |
| Qwen3-Coder | `qwen3_xml` | `qwen3_coder` |
| Llama 3.1 | `llama3_json`, plus a chat template | `llama3` |

For other models, see the lists for [vLLM](https://docs.vllm.ai/en/latest/features/tool_calling.html) and [SGLang](https://github.com/sgl-project/sglang/blob/v1.0.1/docs/docs/advanced_features/tool_parser.mdx). These names come from the engines' own documentation.

## Serving several versions

`lwsp up MODEL --lora-slots 3 --lora-rank 16` lets `lwsp.serve` answer as up to three more versions next to the live one. Without it, no memory is reserved.

Measured on December 25, 2026, with Qwen3-4B (bf16) on one L4, three slots and rank 32:

| | vLLM 0.35 | SGLang 1.0 |
|---|---|---|
| Load three LoRAs | 0.9 s | 1.1 s |
| Make one of them live instead (252 tensors) | 21 s | 22 s |
| Make a one-tensor edit live | 0.3 s or less | 0.2 s |
| Tokens per second, 32 requests at once: one version | 800 | 768 |
| two versions | 753 | 741 |
| four versions | 727 | 738 |

With the original and three different edits served together, all 192 mixed requests got the right version's answer, also after sleeping, waking and switching the live version. Qwen3-4B-FP8 did the same.

- **Every slot reserves GPU memory** for a LoRA of the highest rank on every layer, roughly 130 MB for Qwen3-4B at rank 32 (calculated, not measured). Ask only for what you need. vLLM rounds the rank up to one it supports: 1, 8, 16, 32, 64, 128, 256, 320 or 512.
- **LoRAs are unloaded before the engine sleeps** and loaded again when it wakes.
- **FP8 models work on both engines.** A live edit is rounded to FP8 and a LoRA isn't, so the same small edit can behave a little differently each way.
- **Edits to a model's experts can be served live but not as LoRAs.** Tested on SGLang with OLMoE-1B-7B.

## GPU memory

`--mem-fraction` is the share of each GPU the engine reserves for the model and its requests. The default is 0.8. SGLang on a GPU of up to 24 GB gets 0.7 when the model fills no more than half of it, because at 0.8 there isn't enough room left to swap a large tensor such as the word table. If an edit is refused for lack of GPU memory, the live model is unchanged: free some memory, or restart with a lower share.

A model that fills more than half of a small GPU, such as Qwen3-8B on a 24 GB card, keeps 0.8 with SGLang and may run out of memory during edits or health checks. Use vLLM or a larger GPU for those.

## Several GPUs

The model is split over every visible GPU unless you set `--tp-size`. Edits reach all of them. Two GPUs are tested on both engines; more should work but haven't been tried.

## How vLLM edits work

vLLM can repack weights after loading, or join several tensors into one module. `lwsp` therefore uses vLLM's own layerwise reload (`VLLM_RELOAD_MODE=layerwise`), which gives a module its checkpoint layout back, loads it, and redoes the processing. This has three effects:

- **Joined tensors travel together.** Editing `q_proj` also sends the current `k_proj` and `v_proj`, because vLLM fills in missing ones without an error. `lwsp` asks vLLM which tensors share a module, so there is no list to maintain.
- **Editing one expert resends its layer's experts.** On OLMoE-1B-7B, one expert edit took about 1.3 s through `lwsp.edit`.
- **Ignored tensors are errors.** If vLLM does not load a tensor, the edit is refused and the live model stays as it was.
