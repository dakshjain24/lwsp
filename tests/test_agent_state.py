"""Unit and integration tests for portable weight + agent chat session resume."""

from __future__ import annotations

import json
import sqlite3
import tarfile
from pathlib import Path

import pytest
import torch

from lwsp.agent_state import (
    build_resume_agent_cmd,
    encode_claude_project_dir,
    prepare_seed_archive,
    restore_seed_archive,
    stage_agent_state,
)
from lwsp.store.format import encode_patch_to_file
from lwsp.store.store import DeltaStore
from lwsp.types import rows
from tests.helpers import make_model, store_edit


def _make_wal_sqlite(db_path: Path, table: str, value: str) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, val TEXT)")
    conn.execute(f"INSERT INTO {table} (val) VALUES (?)", (value,))
    conn.commit()
    conn.close()


def test_build_resume_agent_cmd_for_claude_codex_agy_and_idempotency() -> None:
    assert build_resume_agent_cmd("claude") == "claude --continue"
    assert build_resume_agent_cmd("claude --model opus") == "claude --continue --model opus"
    assert build_resume_agent_cmd("claude --continue") == "claude --continue"
    assert build_resume_agent_cmd("claude -c") == "claude -c"

    assert build_resume_agent_cmd("codex") == "codex resume --last --all"
    assert build_resume_agent_cmd("codex --yolo") == "codex --yolo resume --last --all"
    assert build_resume_agent_cmd("codex resume --last") == "codex resume --last"

    assert build_resume_agent_cmd("agy") == "agy --continue"
    assert build_resume_agent_cmd("agy --mode auto") == "agy --continue --mode auto"
    assert build_resume_agent_cmd("agy --continue") == "agy --continue"
    assert build_resume_agent_cmd("agy -r abc") == "agy -r abc"

    assert build_resume_agent_cmd("bash") == "bash"


def test_stage_agent_state_strict_allowlist_and_wal_sqlite_backup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)

    fake_home = tmp_path / "home"
    # 1. Claude: session JSONL + forbidden credentials/cache
    c_proj = fake_home / ".claude" / "projects" / encode_claude_project_dir("/content/work")
    c_proj.mkdir(parents=True)
    (c_proj / "sess1.jsonl").write_text('{"role":"user","text":"hello"}\n', encoding="utf-8")
    (fake_home / ".claude" / "history.jsonl").write_text('{"ts":1}\n', encoding="utf-8")
    (fake_home / ".claude" / ".credentials.json").write_text('{"secret":"NOPE"}\n', encoding="utf-8")
    (fake_home / ".claude" / "cache").mkdir(parents=True)
    (fake_home / ".claude" / "cache" / "junk.bin").write_bytes(b"junk")
    (fake_home / ".claude" / "sessions").mkdir()
    (fake_home / ".claude" / "sessions" / "42.abc.key").write_text("process-key", encoding="utf-8")

    # 2. Codex: rollout + WAL SQLite + forbidden auth.json & logs_2.sqlite
    (fake_home / ".codex" / "sessions").mkdir(parents=True)
    (fake_home / ".codex" / "sessions" / "rollout-1.jsonl").write_text('{"msg":"codex"}\n', encoding="utf-8")
    (fake_home / ".codex" / "session_index.jsonl").write_text('{"id":"1"}\n', encoding="utf-8")
    _make_wal_sqlite(fake_home / ".codex" / "state_5.sqlite", "threads", "codex-thread-1")
    (fake_home / ".codex" / "auth.json").write_text('{"access_token":"SECRET"}\n', encoding="utf-8")
    (fake_home / ".codex" / "logs_2.sqlite").write_bytes(b"big-debug-log")

    # 3. Antigravity (agy): conversations + brain + WAL summaries DB + forbidden daemon/bin/settings
    agy_root = fake_home / ".gemini" / "antigravity-cli"
    (agy_root / "conversations").mkdir(parents=True)
    (agy_root / "conversations" / "conv1.pb").write_bytes(b"conv-data")
    (agy_root / "brain" / "conv1").mkdir(parents=True)
    (agy_root / "brain" / "conv1" / "notes.md").write_text("notes", encoding="utf-8")
    (agy_root / "history.jsonl").write_text('{"agy":1}\n', encoding="utf-8")
    _make_wal_sqlite(agy_root / "conversation_summaries.db", "summaries", "agy-summary-1")
    (agy_root / "daemon").mkdir(parents=True)
    (agy_root / "daemon" / "sock").write_text("secret", encoding="utf-8")
    (agy_root / "settings.json").write_text('{"private":true}', encoding="utf-8")

    stage = tmp_path / "stage"
    staged = stage_agent_state(stage, work_dir="/content/work", home_dir=fake_home)

    # Allowlisted files captured
    assert "agent_state/meta.json" in staged
    assert f"agent_state/claude/projects/{encode_claude_project_dir('/content/work')}/sess1.jsonl" in staged
    assert "agent_state/codex/sessions/rollout-1.jsonl" in staged
    assert "agent_state/codex/state_5.sqlite" in staged
    assert "agent_state/agy/conversations/conv1.pb" in staged
    assert "agent_state/agy/brain/conv1/notes.md" in staged
    assert "agent_state/agy/conversation_summaries.db" in staged

    # Credentials, caches, daemon, and debug logs strictly excluded!
    assert not any(name.endswith(".key") for name in staged)
    for forbidden in (".credentials.json", "auth.json", "logs_2.sqlite", "junk.bin", "daemon", "settings.json"):
        assert not any(forbidden in k for k in staged), f"Forbidden file leaked: {forbidden}"

    meta = json.loads(staged["agent_state/meta.json"].read_text(encoding="utf-8"))
    assert meta["agents"] == ["claude", "codex", "agy"]
    assert meta["work_dir"].endswith("/content/work")


def test_prepare_and_restore_seed_archive_weights_and_all_three_agents(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)

    # Build a source session repo on "machine A" (/content/work style)
    model_a = tmp_path / "host_a_model"
    base = make_model(model_a)
    store_a = DeltaStore(model_a, tmp_path / "work_a" / ".lwsp" / "ckpts", model_id="Qwen/Fake-8B")
    p1 = encode_patch_to_file({"lm_head.weight": rows([3], torch.ones((1, 16)) * 2.0)}, tmp_path / "p1.safetensors")
    p2 = encode_patch_to_file({"model.norm.weight": torch.full((16,), 0.5)}, tmp_path / "p2.safetensors")
    store_edit(store_a, patch_path=p1, note="edit 1")
    store_a.tag("best", "#1")
    store_edit(store_a, patch_path=p2, note="edit 2")

    # Stage fake agent state for all 3 agents on host A
    home_a = tmp_path / "home_a"
    c_proj = home_a / ".claude" / "projects" / encode_claude_project_dir(tmp_path / "work_a")
    c_proj.mkdir(parents=True)
    (c_proj / "chat.jsonl").write_text('{"turn":1}\n', encoding="utf-8")
    (home_a / ".codex" / "sessions").mkdir(parents=True)
    (home_a / ".codex" / "sessions" / "r1.jsonl").write_text('{"turn":1}\n', encoding="utf-8")
    _make_wal_sqlite(home_a / ".codex" / "state_5.sqlite", "threads", "t1")
    agy_a = home_a / ".gemini" / "antigravity-cli"
    (agy_a / "conversations").mkdir(parents=True)
    (agy_a / "conversations" / "c1.pb").write_bytes(b"agy1")
    _make_wal_sqlite(agy_a / "conversation_summaries.db", "summaries", "s1")

    probes_a = tmp_path / "work_a" / "human_probes.jsonl"
    probes_a.write_text('{"ckpt_id": 1}\n', encoding="utf-8")

    # Export a repo `.tar.gz` (just like GET /lwsp/download/repo)
    stage_a = tmp_path / "stage_a"
    extras = {"human_probes.jsonl": probes_a, **stage_agent_state(stage_a, work_dir=tmp_path / "work_a", home_dir=home_a)}
    repo_tgz = tmp_path / "downloaded_repo.tar.gz"
    repo_tgz.write_bytes(b"".join(store_a.iter_repo_tar_gz_chunks(extra_files=extras)))

    # Prepare a seed archive picking `--from-ref best` (#1) from the `.tar.gz` repo
    seed_tgz = tmp_path / "seed.tar.gz"
    meta = prepare_seed_archive(repo_tgz, seed_tgz, ref="best", include_agent_state=True)
    assert meta["active_id"] == 1
    assert meta["model_id"] == "Qwen/Fake-8B"
    assert set(meta["agents"]) == {"claude", "codex", "agy"}

    # Restore onto "machine B" with a DIFFERENT model_dir and work_dir, verifying all 3 agents!
    model_b = tmp_path / "host_b_different_cache_dir"
    make_model(model_b)

    for agent_name in ("claude", "codex", "agy"):
        home_b = tmp_path / f"home_b_{agent_name}"
        work_b = tmp_path / f"work_b_{agent_name}"
        # Existing Codex auth.json on host B must NOT be overwritten
        if agent_name == "codex":
            (home_b / ".codex").mkdir(parents=True)
            (home_b / ".codex" / "auth.json").write_text('{"keep":"me"}', encoding="utf-8")

        res = restore_seed_archive(seed_tgz, work_dir=work_b, agent=agent_name, resume_chat=True, home_dir=home_b)
        assert res["ckpts_restored"] is True
        assert res["chat_restored"] is True
        assert (work_b / "human_probes.jsonl").is_file()

        # Portable DeltaStore relocation succeeds on host B's different model_dir!
        store_b = DeltaStore(model_b, work_b / ".lwsp" / "ckpts", model_id="Qwen/Fake-8B")
        assert store_b.active_id == 1
        assert store_b.tags["best"] == 1
        assert set(store_b.checkpoints.keys()) == {0, 1, 2}
        weights = dict(store_b.active_weights())
        expected_lm1 = base["lm_head.weight"].float().clone()
        expected_lm1[3] += 2.0
        assert torch.equal(weights["lm_head.weight"], expected_lm1.to(torch.bfloat16))

        if agent_name == "claude":
            # Claude project subdir was remapped to work_b's encoded path!
            remapped = home_b / ".claude" / "projects" / encode_claude_project_dir(work_b) / "chat.jsonl"
            assert remapped.is_file()
        elif agent_name == "codex":
            assert (home_b / ".codex" / "sessions" / "r1.jsonl").is_file()
            assert (home_b / ".codex" / "auth.json").read_text(encoding="utf-8") == '{"keep":"me"}'
            conn = sqlite3.connect(str(home_b / ".codex" / "state_5.sqlite"))
            assert conn.execute("SELECT val FROM threads").fetchall() == [("t1",)]
            conn.close()
        elif agent_name == "agy":
            assert (home_b / ".gemini" / "antigravity-cli" / "conversations" / "c1.pb").read_bytes() == b"agy1"
            conn = sqlite3.connect(str(home_b / ".gemini" / "antigravity-cli" / "conversation_summaries.db"))
            assert conn.execute("SELECT val FROM summaries").fetchall() == [("s1",)]
            conn.close()

    # resume_chat=False restores weights ONLY (zero agent chat files written)
    home_no_chat = tmp_path / "home_no_chat"
    work_no_chat = tmp_path / "work_no_chat"
    res_nc = restore_seed_archive(seed_tgz, work_dir=work_no_chat, agent="claude", resume_chat=False, home_dir=home_no_chat)
    assert res_nc["ckpts_restored"] is True
    assert res_nc["chat_restored"] is False
    assert not (home_no_chat / ".claude").exists()

    # Incompatible base model shapes are rejected cleanly during relocation
    bad_model = tmp_path / "wrong_shape_model"
    bad_model.mkdir()
    from safetensors.torch import save_file

    save_file({"lm_head.weight": torch.zeros((8, 4), dtype=torch.bfloat16)}, str(bad_model / "model.safetensors"))
    work_bad = tmp_path / "work_bad"
    restore_seed_archive(seed_tgz, work_dir=work_bad, agent="claude", resume_chat=False, home_dir=tmp_path / "h_bad")
    with pytest.raises(ValueError, match="incompatible with the base model"):
        DeltaStore(bad_model, work_bad / ".lwsp" / "ckpts", model_id="Qwen/Fake-8B")

    # Verify tar archive has no traversal entries
    with tarfile.open(seed_tgz, "r:gz") as tar:
        assert all(not m.name.startswith(("/", "..")) for m in tar.getmembers())
