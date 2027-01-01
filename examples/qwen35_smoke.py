"""Check live edits end to end: `lwsp serve Qwen/Qwen3.5-0.8B --engine vllm`, then run this beside it."""

import gc
from statistics import median
from time import perf_counter

import httpx
import torch
from transformers import AutoTokenizer

import lwsp
from lwsp.store.base_model import BaseModelIndex


def main():
    client = lwsp.Client()
    status = client.status()
    if status.engine != "vllm" or status.model_id != "Qwen/Qwen3.5-0.8B":
        raise RuntimeError("Expected Qwen/Qwen3.5-0.8B on vLLM")
    if status.active_ckpt_id or status.frozen:
        raise RuntimeError("Start with an unfrozen, dedicated server on base")

    tokenizer = AutoTokenizer.from_pretrained(status.model_path, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France? Reply with just the city."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    def sample(ref):
        response = httpx.post(
            f"{client.base_url}/v1/completions",
            headers=lwsp.auth_headers(),
            json=dict(model=status.model_id, prompt=prompt, max_tokens=1, temperature=0),
            timeout=120,
        )
        response.raise_for_status()
        if response.headers.get("X-LWSP-Snapshot") != ref:
            raise RuntimeError(f"Inference snapshot did not match {ref}")
        return response.json()["choices"][0]["text"]

    original = sample("#0")
    (index,) = tokenizer.encode(original, add_special_tokens=False)
    name = "model.language_model.embed_tokens.weight"
    row = BaseModelIndex(status.model_path).get_tensor(name)[index : index + 1].float().clone()
    timings = []
    try:
        try:
            client.edit({name: lwsp.rows([index], row * 1e-6)}, from_ref="base")
        except lwsp.EditLostError as err:
            print(f"Too-small edit refused as expected: {err}", flush=True)
        else:
            raise RuntimeError("An edit too small for the model's format was accepted")
        if client.status().active_ckpt_id:
            raise RuntimeError("A refused edit changed what is served")

        edit = client.edit(
            {name: lwsp.rows([index], -row)}, from_ref="base", note="Smoke test: zero one row"
        )
        client.serve(edit.ref)
        changed = sample(edit.ref)
        if changed == original:
            raise RuntimeError("The edit did not change the greedy token")
        print(f"Base {original!r}, edited {changed!r}", flush=True)

        for ref, expected in [("#0", original), (edit.ref, changed)] * 3:
            start = perf_counter()
            client.serve(ref)
            timings.append(perf_counter() - start)
            if sample(ref) != expected:
                raise RuntimeError(f"Unexpected output after switching to {ref}")

        print(f"Median of six switches {median(timings):.3f}s", flush=True)
        model, _ = client.load_hf()
        try:
            if torch.count_nonzero(model.get_input_embeddings().weight[index]):
                raise RuntimeError("HF replay did not zero the selected row")
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        if sample(edit.ref) != changed:
            raise RuntimeError("Edited output changed after wake")
    finally:
        client.serve("base")
    if sample("#0") != original:
        raise RuntimeError("Base output did not recover")
    print("PASS. Restored base.")


if __name__ == "__main__":
    main()
