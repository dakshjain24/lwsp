"""Score a fixed JSONL suite on the active LWSP checkpoint and compare paired results."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import httpx


def validate(cases):
    seen = set()
    for case in cases:
        for key in ("id", "group", "prompt"):
            if not isinstance(case.get(key), str) or not case[key].strip():
                raise ValueError(f"Missing or empty {key}")
        if case["id"] in seen:
            raise ValueError(f"Duplicate ID {case['id']}")
        seen.add(case["id"])
        if ("answer" in case) == ("contains" in case):
            raise ValueError("Specify exactly one of answer or contains")
        expected = case.get("answer", case.get("contains"))
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError("Expected a nonempty answer string")
        budget = case.get("max_tokens", 16)
        if type(budget) is not int or budget < 1:
            raise ValueError("max_tokens must be a positive integer")
    if not seen:
        raise ValueError("Empty evaluation suite")


def correct(case, text):
    if "answer" in case:
        return text.strip() == case["answer"]
    return case["contains"].casefold() in text.casefold()


def score(client, model, ref, cases):
    validate(cases)
    results = []
    for case in cases:
        response = client.post(
            "/v1/chat/completions",
            headers={"X-LWSP-Require-Snapshot": ref},
            json={
                "model": model,
                "messages": [{"role": "user", "content": case["prompt"]}],
                "temperature": 0,
                "max_tokens": case.get("max_tokens", 16),
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        response.raise_for_status()
        if response.headers.get("X-LWSP-Snapshot") != ref:
            raise RuntimeError(f"Expected snapshot {ref} on {case['id']}")
        output = response.json()["choices"][0]["message"]["content"]
        if not isinstance(output, str):
            raise ValueError(f"No text returned on {case['id']}")
        results.append({"case": case, "output": output, "correct": correct(case, output)})
    return {"model": model, "snapshot": ref, "results": results}


def compare(base, candidate):
    if base["model"] != candidate["model"]:
        raise ValueError("Different models")
    if base["snapshot"] == candidate["snapshot"]:
        raise ValueError("Expected different checkpoints")
    groups = defaultdict(lambda: dict(n=0, base=0, candidate=0, wins=[], losses=[], changed=0))
    for report in (base, candidate):
        validate([r["case"] for r in report["results"]])
    old = {r["case"]["id"]: r for r in base["results"]}
    for row in candidate["results"]:
        case = row["case"]
        before = old.pop(case["id"], None)
        if before is None or case != before["case"]:
            raise ValueError(f"Changed or unexpected case {case['id']}")
        group = groups[case["group"]]
        a, b = (correct(case, r["output"]) for r in (before, row))
        group["n"] += 1
        group["base"] += a
        group["candidate"] += b
        group["changed"] += before["output"] != row["output"]
        if a != b:
            group["wins" if b else "losses"].append(case["id"])
    if old:
        raise ValueError("Missing cases in candidate")
    return dict(groups)


def gate(groups, target, min_gain, max_drop, max_losses):
    if target not in groups or len(groups) < 2:
        raise ValueError("Require a target group and at least one control")
    failures = []
    for name, g in groups.items():
        delta = 100 * (g["candidate"] - g["base"]) / g["n"]
        if name == target:
            if delta < min_gain:
                failures.append(f"{name} gain below {min_gain} points")
        else:
            if delta < -max_drop:
                failures.append(f"{name} drop exceeds {max_drop} points")
            if 100 * len(g["losses"]) / g["n"] > max_losses:
                failures.append(f"{name} broken answers exceed {max_losses}% of cases")
    return failures


def percent(text):
    value = float(text)
    if not 0 <= value <= 100:
        raise argparse.ArgumentTypeError("Expected a percentage between 0 and 100")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("score")
    capture.add_argument("suite", type=Path)
    capture.add_argument("output", type=Path)
    capture.add_argument("--checkpoint", type=int, required=True)
    capture.add_argument("--url", default=os.environ.get("LWSP_URL", "http://127.0.0.1:8000"))
    diff = commands.add_parser("compare")
    diff.add_argument("base", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--target", required=True)
    diff.add_argument("--min-gain", type=percent, default=10)
    diff.add_argument("--max-drop", type=percent, default=3)
    diff.add_argument("--max-losses", type=percent, default=5)
    args = parser.parse_args()
    if args.command == "score":
        cases = [json.loads(line) for line in args.suite.read_text().splitlines() if line.strip()]
        from lwsp.compute.base import resolve_api_key

        api_key = resolve_api_key(args.url)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        with httpx.Client(base_url=args.url, headers=headers, timeout=300) as client:
            response = client.get("/lwsp/status")
            response.raise_for_status()
            status = response.json()
            if status["active_ckpt_id"] != args.checkpoint:
                parser.error("Check out the requested checkpoint first")
            report = score(client, status["model_id"], f"#{args.checkpoint}", cases)
        with args.output.open("x") as f:
            json.dump(report, f, indent=2)
        return
    base = json.loads(args.base.read_text())
    candidate = json.loads(args.candidate.read_text())
    groups = compare(base, candidate)
    failures = gate(groups, args.target, args.min_gain, args.max_drop, args.max_losses)
    summary = {
        "model": base["model"],
        "base": base["snapshot"],
        "candidate": candidate["snapshot"],
        "target": args.target,
        "min_gain": args.min_gain,
        "max_drop": args.max_drop,
        "max_losses": args.max_losses,
        "groups": groups,
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
