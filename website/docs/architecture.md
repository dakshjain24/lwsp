---
title: How it works
---

# How it works

![The agent and control plane run on the GPU machine, next to the inference engine, PyTorch and the saved versions](/img/architecture.png)

Everything about the model happens on one GPU machine. The agent runs there too, so tensors never have to travel.

## The idea

An edit to a model's weights is quick to make and slow to test. Exporting a changed model and restarting the engine can take minutes, so it is tempting to score one reply per prompt and stop there. That misses failures that only show up when the model works as an agent: calling a tool, reading the result, recovering from an error.

`lwsp` keeps the engine loaded and updates the changed weights together with any companion tensors the engine needs. Testing an edit properly then costs about as much as testing it badly.

## The parts

**The control plane** is a small server on port 8000 and the only thing exposed. It passes requests to the engine, saves versions, and makes sure weights never change in the middle of a reply.

**The engine** is SGLang or vLLM. It stays loaded between edits, and its prompt cache is cleared after each one.

**Versions** store cumulative FP32 edits and raw tensor replacements relative to the original model. Restoring a version needs the base model and that version’s changes. It never requires replaying earlier edits. See [Versions](./checkpoints.md).

**PyTorch** shares the GPU with the engine. `lwsp.load_hf()` puts the engine to sleep, loads the model and applies the same version. When your script exits, the next request wakes the engine.

**The agent** is any command that runs in a terminal. It gets a guide in `AGENTS.md` and calls `import lwsp`.

## How a weight reaches the engine

A logical parameter is the weight you edit. It can occupy one stored tensor, like a bf16 weight, or several, like an FP8 weight and its block scales. The parameter index maps each stored tensor back to its group. A codec validates edits and turns the cumulative change into the tensors used for reads, export and serving.

Before a live switch, the deployment planner checks whether the engine can accept each group. An engine can request unpacked floating-point weights or require additional tensors from the same module. If the plan is unsupported, the switch stops before any weights are sent.

The control plane records a switch in `.lwsp/deployment.json` before changing the engine. If the switch fails, it tries to restore the previous weights and adapters. If recovery fails, inference stays blocked until restart. On startup, the server restores the saved live version before clearing a leftover journal.

## Why Python and not MCP tools

Coding agents already write good Python and PyTorch. A tool server would put a narrow interface in front of that:

- **Loops stay loops.** Sweeping twenty strengths over two hundred prompts is one script, not thousands of tool calls.
- **Tensors stay in memory.** A direction computed from activations goes straight into `lwsp.edit`. It can't pass through a text-based tool call.
- **New ideas need no new tools.** SVD, probes, gradients, your own scoring: use any library.
- **Any agent works**, with nothing to configure.

So the library stays small. It covers what a script can't easily do alone: keep the model live, swap weights and remember versions.

## Working habits that pay off

- **Batch your PyTorch work.** Each sleep, load and wake cycle takes seconds to minutes. Collect everything you need in one script, save it to `/dev/shm`, then sweep with the engine awake.
- **Fit offline when you can.** For a simple linear change, fitting in PyTorch alone may be faster. Use the live model to check the result.
- **Test long behaviour live.** Long reasoning and multi-turn tasks are where a fast engine helps most.
- **Pin what you measure.** Point evaluations at `/ref/best_v1/v1`. They then fail with `409`, instead of quietly testing another version, if the weights change.

## Extending it

| To add | Implement | In |
|---|---|---|
| A place to run | `ComputeProvider`, or `RemoteProvider` for rented machines | `src/lwsp/compute` |
| An engine | `InferenceEngine`, including its swap capabilities and grouping rules | `src/lwsp/inference` |
| A weight encoding | `TensorCodec` and parameter discovery, registered in `CODECS` and `DISCOVERERS` | `src/lwsp/store/codecs.py` |
| A setting | One field. The flag, `lwsp.toml` key and docs follow from it | `src/lwsp/settings.py` |
| An optional extra | [`Plugin`](./plugins.md#write-a-plugin) | `src/lwsp/plugins` |
