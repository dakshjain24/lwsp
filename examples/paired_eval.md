# Test an edit against a regression suite

An edit can fix a support routing rule and break ordinary multiple-choice questions because both use the same answer tokens. Compare the same questions before and after each edit. Count individual wrong-to-right and right-to-wrong transitions, even when the total score stays flat.

## Run the example

Use a dedicated lwsp session. This example reads the active checkpoint and never changes it. Set `LWSP_URL` to the control plane root, without `/v1`. The default is `http://127.0.0.1:8000`. Run from the repository root with the SDK installed.

```bash
python examples/paired_eval.py score examples/routing.jsonl base.json --checkpoint 0
# Make an edit and serve it, for example with `lwsp switch`.
python examples/paired_eval.py score examples/routing.jsonl edited.json --checkpoint 1
python examples/paired_eval.py compare base.json edited.json --target routing \
  --min-gain 10 --max-drop 3 --max-losses 5
```

Substitute the actual checkpoint IDs. Every inference call requires the intended snapshot and checks the response header. Keep reports from the same run together. Numeric checkpoint IDs are local to the workspace. Each score call creates a new file. Give the output a unique name.

The included seven cases are a wiring check. Build a larger JSONL file with unique string IDs, a group, a prompt, a positive token budget and exactly one of these fields.

- `answer` requires the complete stripped response to match, including case. A one-token budget measures only the first token. Confirm the label is one token for your model.
- `contains` checks for a case-insensitive substring. Review open-ended responses separately for quality.

The comparison exits 1 if the target misses the minimum percentage-point gain, any other group drops by more than the allowed points, or any other group loses more than the allowed percentage of all its cases. For example, six wins and six losses on 100 controls fail the default 5% loss limit even though net accuracy is unchanged. Failure to validate the input or snapshot also stops execution. The comparison never approves, publishes, or rolls back a checkpoint.

## Run a larger evaluation

1. Reserve development examples for selecting edit strength. Keep the final evaluation prompts separate. Include lookalike controls using the same output vocabulary, unrelated capabilities and realistic multi-turn tasks.
2. Capture the full baseline once. Use the same model revision, template and decoding settings for each checkpoint. Include a prompt-only alternative where possible.
3. Use the OpenAI-compatible `/v1/chat/completions` endpoint for external evaluators. Pin each run by setting the harness `base_url` to `/ref/<id_or_tag>/v1` (e.g. `/ref/1/v1` or `/ref/best_v1/v1`, which works with any OpenAI client without custom headers and returns `409` if weights change), or send `X-LWSP-Require-Snapshot: #1` on every turn and verify the echoed `X-LWSP-Snapshot`.
4. Review the loss IDs and open responses even if the thresholds pass. Check that serving base again reproduces the starting results. A small passing sample cannot exclude rare regressions.

This script uses greedy chat with thinking disabled via `chat_template_kwargs`. Check that your engine supports it before comparing outputs. It uses a single user turn per case. External benchmarks such as Harbor should use their own environments and verifiers.
