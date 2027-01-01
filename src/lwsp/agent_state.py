"""Portable agent chat session capture & restoration for Claude Code, Codex, and Antigravity (agy).

Strictly allowlists session history/transcripts and NEVER archives credentials, OAuth tokens,
caches, binaries, or debug logs. Uses `sqlite3.Connection.backup()` for WAL-safe SQLite
snapshots (Codex `state_*.sqlite` and Antigravity `conversation_summaries.db`).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sqlite3
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from lwsp.archive import extract_tar
from lwsp.store.manifest import RELOCATE, load_repo_manifest, resolve_manifest_ref

SUPPORTED_RESUME_AGENTS = ("claude", "codex", "agy")


# Explicit allowlists per agent — credentials/auth/caches/logs are NEVER included.
_CLAUDE_ALLOW_DIRS = ("projects", "plans")  # sessions/ only describes running processes, and holds a key for each
_CLAUDE_ALLOW_FILES = ("history.jsonl",)

_CODEX_ALLOW_DIRS = ("sessions",)
_CODEX_ALLOW_FILES = ("session_index.jsonl", "history.jsonl")
_CODEX_SQLITE_GLOB = "state_*.sqlite"

_AGY_ALLOW_DIRS = ("conversations", "brain", "annotations")
_AGY_ALLOW_FILES = ("history.jsonl", "jetski_state.pbtxt")
_AGY_SQLITE_FILES = ("conversation_summaries.db",)


def encode_claude_project_dir(work_dir: str | Path) -> str:
    """Encode a POSIX path the way Claude Code names subdirs under `~/.claude/projects/`."""
    norm = str(work_dir).rstrip("/") or "/"
    return norm.replace("/", "-").replace("_", "-")


def agent_binary_name(agent_cmd: str) -> str:
    return Path(shlex.split(agent_cmd)[0]).name


def build_resume_agent_cmd(agent_cmd: str) -> str:
    """Return the CLI invocation that resumes the last session for `claude`, `codex`, or `agy`."""
    args = shlex.split(agent_cmd)
    agent = Path(args[0]).name

    if agent == "claude":
        if any(a in ("-c", "--continue", "-r", "--resume") or a.startswith("--resume=") for a in args[1:]):
            return shlex.join(args)
        return shlex.join([args[0], "--continue", *args[1:]])

    if agent == "codex":
        if "resume" in args[1:]:
            return shlex.join(args)
        # `codex [OPTIONS] resume --last --all` preserves user flags (e.g. --yolo)
        # and continues the most recent session even if work_dir changed across providers.
        return shlex.join([*args, "resume", "--last", "--all"])

    if agent == "agy":
        if any(
            a in ("-c", "--continue", "-r", "--resume", "--conversation")
            or a.startswith(("--resume=", "--conversation="))
            for a in args[1:]
        ):
            return shlex.join(args)
        return shlex.join([args[0], "--continue", *args[1:]])

    return shlex.join(args)


def _sqlite_backup(src_db: Path, dst_db: Path) -> bool:
    """Safely snapshot a SQLite DB (including active WAL journal) into a standalone file."""
    if not src_db.is_file():
        return False
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True, timeout=5.0)
    try:
        dst_conn = sqlite3.connect(str(dst_db))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()
    return True


_DEFAULT_MAX_AGENT_BYTES = 64 * 1024 * 1024  # 64 MiB cap per repo snapshot
_DEFAULT_MAX_FILE_BYTES = 16 * 1024 * 1024  # Skip huge individual artifacts/binaries


def _copy_allowlisted_tree(
    src_root: Path,
    dst_root: Path,
    *,
    dirs: tuple[str, ...],
    files: tuple[str, ...],
    budget: list[int],
) -> int:
    count = 0
    for dname in dirs:
        src_d = src_root / dname
        if not src_d.is_dir():
            continue
        for item in sorted(src_d.rglob("*")):
            if item.is_file() and not item.is_symlink():
                size = item.stat().st_size
                if size > _DEFAULT_MAX_FILE_BYTES or size > budget[0]:
                    continue
                rel = item.relative_to(src_root)
                target = dst_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
                budget[0] -= size
                count += 1
    for fname in files:
        src_f = src_root / fname
        if src_f.is_file() and not src_f.is_symlink():
            size = src_f.stat().st_size
            if size > _DEFAULT_MAX_FILE_BYTES or size > budget[0]:
                continue
            target = dst_root / fname
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, target)
            budget[0] -= size
            count += 1
    return count


def stage_agent_state(
    stage_dir: Path,
    *,
    work_dir: str | Path,
    home_dir: Path | None = None,
    codex_home: Path | None = None,
    max_total_bytes: int = _DEFAULT_MAX_AGENT_BYTES,
) -> dict[str, Path]:
    """Snapshot allowlisted session state for Claude Code, Codex, and agy into `stage_dir`.

    Returns a mapping `{arcname: local_file_path}` ready to pass as `extra_files` to
    `DeltaStore.iter_repo_tar_gz_chunks()`. Never copies auth/credentials/logs/caches.

    When running outside a rented machine (`LWSP_ISOLATED_HOME != "1"` and
    `home_dir is None`), only workspace-scoped Claude project transcripts for `work_dir`
    are captured so a developer's unrelated laptop conversations are never bundled.
    """
    isolated = home_dir is not None or os.environ.get("LWSP_ISOLATED_HOME") == "1"
    home = home_dir or Path.home()
    root = stage_dir / "agent_state"
    captured_agents: list[str] = []
    budget = [max(0, int(max_total_bytes))]
    resolved_work = Path(work_dir).resolve()

    # 1. Claude Code (~/.claude) — scope projects/ to the active work_dir when present
    claude_dir = Path(os.environ.get("CLAUDE_CONFIG_DIR", str(home / ".claude"))).expanduser()
    if claude_dir.is_dir():
        proj_sub = f"projects/{encode_claude_project_dir(resolved_work)}"
        if (claude_dir / proj_sub).is_dir():
            c_dirs: tuple[str, ...] = (proj_sub, "plans") if isolated else (proj_sub,)
            c_files: tuple[str, ...] = _CLAUDE_ALLOW_FILES if isolated else ()
        elif isolated:
            c_dirs = _CLAUDE_ALLOW_DIRS
            c_files = _CLAUDE_ALLOW_FILES
        else:
            c_dirs = ()
            c_files = ()
        n = _copy_allowlisted_tree(claude_dir, root / "claude", dirs=c_dirs, files=c_files, budget=budget)
        if n > 0:
            captured_agents.append("claude")

    # 2. Codex ($CODEX_HOME or ~/.codex) — only capture when on a rented machine (or explicit home/CODEX_HOME)
    codex_dir = codex_home or Path(os.environ.get("CODEX_HOME", str(home / ".codex"))).expanduser()
    if (isolated or codex_home is not None) and codex_dir.is_dir():
        n = _copy_allowlisted_tree(
            codex_dir,
            root / "codex",
            dirs=_CODEX_ALLOW_DIRS,
            files=_CODEX_ALLOW_FILES,
            budget=budget,
        )
        for db_path in sorted(codex_dir.glob(_CODEX_SQLITE_GLOB)):
            if db_path.is_file() and not db_path.is_symlink() and db_path.stat().st_size <= budget[0]:
                try:
                    dst_db = root / "codex" / db_path.name
                    if _sqlite_backup(db_path, dst_db):
                        budget[0] = max(0, budget[0] - dst_db.stat().st_size)
                        n += 1
                except sqlite3.Error:
                    pass
        if n > 0:
            captured_agents.append("codex")

    # 3. Antigravity (~/.gemini/antigravity-cli) — only capture on a rented machine (or explicit home)
    agy_dir = home / ".gemini" / "antigravity-cli"
    if isolated and agy_dir.is_dir():
        n = _copy_allowlisted_tree(
            agy_dir,
            root / "agy",
            dirs=_AGY_ALLOW_DIRS,
            files=_AGY_ALLOW_FILES,
            budget=budget,
        )
        for db_name in _AGY_SQLITE_FILES:
            db_path = agy_dir / db_name
            if db_path.is_file() and not db_path.is_symlink() and db_path.stat().st_size <= budget[0]:
                try:
                    dst_db = root / "agy" / db_name
                    if _sqlite_backup(db_path, dst_db):
                        budget[0] = max(0, budget[0] - dst_db.stat().st_size)
                        n += 1
                except sqlite3.Error:
                    pass
        if n > 0:
            captured_agents.append("agy")

    if not captured_agents:
        return {}

    meta = {
        "work_dir": str(Path(work_dir).resolve()),
        "agents": captured_agents,
    }
    meta_path = root / "meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    out: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(stage_dir))] = p
    return out


def prepare_seed_archive(
    source_repo: str | Path,
    out_archive: str | Path,
    *,
    ref: str | None = None,
    include_agent_state: bool = True,
) -> dict[str, Any]:
    """Pack a downloaded LWSP repo (directory or `.tar.gz`) into a relocatable seed `.tar.gz`.

    Sets `model_dir` to `"__relocate__"` in the staged copy of `index.json` (never modifying
    the caller's original repo on disk), optionally selects `ref` as the starting `active_id`,
    and includes `human_probes.jsonl` and `agent_state/` when present.
    """
    src = Path(source_repo).resolve()
    with tempfile.TemporaryDirectory(prefix="lwsp-seed-prep-") as scratch:
        if src.is_file():
            extracted = Path(scratch) / "repo"
            extracted.mkdir()
            extract_tar(src, extracted)
            repo_root = extracted
        elif src.is_dir():
            repo_root = src
        else:
            raise FileNotFoundError(f"Resume source does not exist: {src}")

        ckpts_dir, manifest = load_repo_manifest(repo_root)
        active_id = int(manifest.get("active_id", 0))
        if ref is not None:
            active_id = resolve_manifest_ref(manifest, ref)

        manifest_copy = dict(manifest)
        manifest_copy["active_id"] = active_id
        manifest_copy["model_dir"] = RELOCATE

        staged_manifest = Path(scratch) / "index.json"
        staged_manifest.write_text(json.dumps(manifest_copy, indent=2), encoding="utf-8")

        # Locate optional human_probes.jsonl and agent_state/ relative to repo root
        repo_base = ckpts_dir.parent if ckpts_dir.name == "ckpts" else ckpts_dir
        probes_file = repo_base / "human_probes.jsonl"
        agent_state_dir = repo_base / "agent_state"
        captured_agents: list[str] = []
        if include_agent_state and agent_state_dir.is_dir():
            meta_file = agent_state_dir / "meta.json"
            if meta_file.is_file():
                try:
                    captured_agents = list(json.loads(meta_file.read_text(encoding="utf-8")).get("agents", []))
                except ValueError:
                    pass
            if not captured_agents:
                captured_agents = [
                    d.name for d in sorted(agent_state_dir.iterdir()) if d.is_dir() and d.name in SUPPORTED_RESUME_AGENTS
                ]

        out = Path(out_archive).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as tar:
            tar.add(staged_manifest, arcname="ckpts/index.json")
            for ckpt_rec in manifest.get("checkpoints", {}).values():
                fname = ckpt_rec.get("file")
                if fname:
                    fpath = ckpts_dir / fname
                    if not fpath.is_file():
                        raise FileNotFoundError(f"Checkpoint file missing from repo: {fpath}")
                    tar.add(fpath, arcname=f"ckpts/{fname}")
            if probes_file.is_file():
                tar.add(probes_file, arcname="human_probes.jsonl")
            if include_agent_state and agent_state_dir.is_dir():
                for p in sorted(agent_state_dir.rglob("*")):
                    if p.is_file() and not p.is_symlink():
                        tar.add(p, arcname=f"agent_state/{p.relative_to(agent_state_dir)}")

        return {
            "active_id": active_id,
            "model_id": str(manifest.get("model_id", "")),
            "n_checkpoints": len(manifest.get("checkpoints", {})),
            "agents": captured_agents,
        }


def _copy_tree_merge(src: Path, dst: Path) -> int:
    copied = 0
    for item in sorted(src.rglob("*")):
        if item.is_file() and not item.is_symlink():
            rel = item.relative_to(src)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            copied += 1
    return copied


def restore_seed_archive(
    archive_path: str | Path,
    *,
    work_dir: str | Path,
    agent: str = "",
    resume_chat: bool = True,
    home_dir: Path | None = None,
    codex_home: Path | None = None,
) -> dict[str, Any]:
    """Restore a prepared seed `.tar.gz` into `work_dir` and (optionally) agent session home.

    Returns `{"ckpts_restored": bool, "chat_restored": bool, "agent": str}`.
    """
    home = home_dir or Path.home()
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    ckpts_dst = work / ".lwsp" / "ckpts"

    ckpts_restored = False
    chat_restored = False

    with tempfile.TemporaryDirectory(prefix="lwsp-seed-restore-") as scratch:
        stage = Path(scratch) / "unpacked"
        stage.mkdir()
        extract_tar(Path(archive_path), stage)

        # 1. Restore checkpoint DAG into <work_dir>/.lwsp/ckpts/
        src_ckpts = stage / "ckpts"
        if src_ckpts.is_dir() and (src_ckpts / "index.json").is_file():
            if ckpts_dst.exists():
                shutil.rmtree(ckpts_dst)
            shutil.copytree(src_ckpts, ckpts_dst)
            ckpts_restored = True

        # 2. Restore human_probes.jsonl if present
        src_probes = stage / "human_probes.jsonl"
        if src_probes.is_file():
            shutil.copy2(src_probes, work / "human_probes.jsonl")

        # 3. Optionally restore agent chat session state (never overwriting auth files!)
        agent_name = agent_binary_name(agent) if agent else ""
        agent_root = stage / "agent_state"
        if resume_chat and agent_name in SUPPORTED_RESUME_AGENTS and (agent_root / agent_name).is_dir():
            old_work_dir = ""
            meta_file = agent_root / "meta.json"
            if meta_file.is_file():
                try:
                    old_work_dir = str(json.loads(meta_file.read_text(encoding="utf-8")).get("work_dir", ""))
                except ValueError:
                    pass

            src_agent = agent_root / agent_name
            if agent_name == "claude":
                dst_claude = Path(os.environ.get("CLAUDE_CONFIG_DIR", str(home / ".claude"))).expanduser()
                # Remap projects/<old_encoded_cwd> -> projects/<new_encoded_cwd> across providers
                if old_work_dir:
                    old_enc = encode_claude_project_dir(old_work_dir)
                    new_enc = encode_claude_project_dir(work)
                    old_proj = src_agent / "projects" / old_enc
                    if old_enc != new_enc and old_proj.is_dir():
                        new_proj = src_agent / "projects" / new_enc
                        if not new_proj.exists():
                            old_proj.rename(new_proj)
                if _copy_tree_merge(src_agent, dst_claude) > 0:
                    chat_restored = True

            elif agent_name == "codex":
                dst_codex = codex_home or Path(os.environ.get("CODEX_HOME", str(home / ".codex"))).expanduser()
                # Remove any stale WAL/SHM files next to restored SQLite snapshots
                for db in src_agent.glob(_CODEX_SQLITE_GLOB):
                    for suffix in ("-wal", "-shm"):
                        (dst_codex / f"{db.name}{suffix}").unlink(missing_ok=True)
                if _copy_tree_merge(src_agent, dst_codex) > 0:
                    chat_restored = True

            elif agent_name == "agy":
                dst_agy = home / ".gemini" / "antigravity-cli"
                for db_name in _AGY_SQLITE_FILES:
                    if (src_agent / db_name).is_file():
                        for suffix in ("-wal", "-shm"):
                            (dst_agy / f"{db_name}{suffix}").unlink(missing_ok=True)
                if _copy_tree_merge(src_agent, dst_agy) > 0:
                    chat_restored = True

    return {
        "ckpts_restored": ckpts_restored,
        "chat_restored": chat_restored,
        "agent": agent_binary_name(agent) if agent else "",
    }


def _cli_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Restore a saved session on this machine.")
    sub = p.add_subparsers(dest="cmd", required=True)
    rst = sub.add_parser("restore")
    rst.add_argument("archive", type=Path)
    rst.add_argument("--work-dir", required=True)
    rst.add_argument("--agent", default="")
    rst.add_argument("--resume-chat", action="store_true")
    rst.add_argument("--marker-file", default="")
    args = p.parse_args(argv)

    res = restore_seed_archive(
        args.archive,
        work_dir=args.work_dir,
        agent=args.agent,
        resume_chat=args.resume_chat,
    )
    if args.marker_file and res["chat_restored"]:
        Path(args.marker_file).write_text("1", encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    _cli_main()
