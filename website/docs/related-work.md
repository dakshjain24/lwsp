---
title: Related work
---

# Related work

Editing the weights of a running model, versioning those edits and testing edited models over several turns have all been done before. These are the projects closest to `lwsp`, from reading their public code and docs in December 2026. We didn't run them, and this area changes quickly, so check for yourself.

| Project | What it does | Live since | Engine | API on the edited model |
| :--- | :--- | :--- | :--- | :--- |
| [Oumi Weights Lab](https://github.com/oumi-ai/weights-lab) | Keeps a model loaded while an agent edits, measures and undoes; many interpretability tools | 2026-11-04 | Transformers | None |
| [wsp-kit](https://github.com/AuremHQ/weight-space-programming) (Aurem) | Applies edits that pass a gate to a running model, with rollback; models up to 3B | 2026-11-06 | Transformers | Custom `/generate` |
| [weight-space-index](https://github.com/krexito/weight-space-index) (krexito) | Indexes and traces a model; swaps saved patches at runtime | 2026-11-19 (vLLM search script), 2026-11-21 (server) | vLLM in the script, Transformers in the server | `/v1/chat/completions`, one request at a time, no streaming or tool calls |
| [wspx](https://github.com/RITIK-12/wspx) | Agent edits a model served on vLLM, with commit, branch, merge and bisect | 2026-11-26 | vLLM | None public; a private `/generate` for its own tools |

Dates are first commits.

**wspx is the closest.** It has live edits and version history, including branch, merge and bisect, and edits more quantized formats. The `lwsp` store supports additive edits to FP16, bf16, FP32, FP64 and [block-scaled FP8](./checkpoints.md#editing-fp8-models). For other tensor formats it can read, it supports whole-tensor replacements.

Two studies tested edited models as agents, with evaluation loops of their own:

- [Sato, computational biology](https://arxiv.org/abs/2611.20566): up to 24 turns with a Python tool, on vLLM.
- [jstarks LWSP models](https://huggingface.co/jstarks/Qwen3.5-9B-Weight-Space-Programming): 20 Terminal-Bench tasks of up to 5 turns.

## What lwsp focuses on

- **Testing edits as an agent.** The edited model sits behind a standard OpenAI API, with streaming and, [once you choose a parser](./inference.md#tool-calling), tool calls, so an existing agent or harness can use it unchanged. Requests can be pinned to one version.
- **A small library.** The agent writes ordinary Python and PyTorch instead of learning a set of tools.
- **Parts you can swap.** Compute, inference engine, coding agent and plugins are independent choices.
