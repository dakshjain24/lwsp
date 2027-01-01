"""Safety around a launch: showing progress, and never leaving a machine running that nobody knows about."""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import signal
import sys
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from lwsp.compute.session import Session, config_dir

_progress_cb: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar(
    "lwsp_progress_cb", default=None
)
_verbose_var: contextvars.ContextVar[bool] = contextvars.ContextVar("lwsp_verbose", default=False)


@contextmanager
def progress_context(
    callback: Callable[[str], None] | None = None,
    *,
    verbose: bool = False,
) -> Iterator[None]:
    """Attach a progress reporter and verbosity flag for the current `prov.up()` call."""
    tok_cb = _progress_cb.set(callback)
    tok_v = _verbose_var.set(verbose)
    try:
        yield
    finally:
        _progress_cb.reset(tok_cb)
        _verbose_var.reset(tok_v)


def emit_progress(message: str) -> None:
    """Report a live startup phase or log line to the active CLI reporter (if any)."""
    cb = _progress_cb.get()
    if cb is not None:
        cb(message)


def is_verbose() -> bool:
    return _verbose_var.get()


def report_line(line: str) -> None:
    """Show a line of a machine's output: our own messages always, the rest only with --verbose."""
    line = line.rstrip()
    if line.startswith("[lwsp]"):
        emit_progress(line.removeprefix("[lwsp]").strip())
    elif line and is_verbose():
        emit_progress(line)


@contextmanager
def provisioning(
    session: str, provider: str, resource: str, cleanup: Callable[[], None],
) -> Iterator[None]:
    """Keep recovery details until a session is saved or rollback succeeds."""
    record = None
    try:
        directory = config_dir() / "provisioning"
        directory.mkdir(mode=0o700, exist_ok=True)
        record = directory / f"{uuid.uuid4().hex}.json"
        record.write_text(json.dumps({
            "provider": provider, "machine_id": resource, "session": session,
        }))
        yield
    except BaseException as failure:
        try:
            cleanup()
        except BaseException as error:
            record_path = record
            record = None
            if isinstance(error, Exception):
                failure.add_note(
                    f"Cleanup failed for {provider} {resource}: {error}. Recovery record: {record_path}"
                )
            else:
                error.add_note(
                    f"Cleanup interrupted for {provider} {resource}. Recovery record: {record_path}"
                )
                raise
        raise
    finally:
        if record is not None:
            try:
                record.unlink(missing_ok=True)
            except OSError:
                pass  # Never undo successful provisioning over a stale recovery record.




@contextmanager
def forget_when_stopped(session: Session) -> Iterator[None]:
    """Drop the saved session once its machine is gone; keep it if stopping failed, so the user can retry."""
    try:
        yield
    except Exception as exc:
        if "NotFound" not in type(exc).__name__:
            raise
    with contextlib.suppress(FileNotFoundError):
        # An unfinished launch can share its name with a session that is still running.
        if Session.load(session.name).machine_id == session.machine_id:
            session.delete_file()


def request_machine(
    request: Callable[[], Any], undo: Callable[[Any], object], *, wait_s: float = 30.0
) -> Any:
    """Run a provider's create call so that interrupting it can't leave a machine nobody knows about.

    The call runs in a thread, which signals don't reach. If we are interrupted, wait for its answer and undo it.
    """
    outcome: dict[str, Any] = {}
    answered = threading.Event()  # not Thread.join: a signal during join can mark a live thread as finished
    context = contextvars.copy_context()

    def run() -> None:
        try:
            outcome["machine"] = context.run(request)
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            answered.set()

    try:
        threading.Thread(target=run, daemon=True).start()
        while not answered.wait(0.2):  # short waits, so signals are handled promptly
            pass
    except BaseException:
        emit_progress("Interrupted. Checking that no machine was left running...")
        answered.wait(wait_s)
        if "machine" in outcome:
            undo(outcome["machine"])
        raise
    if "error" in outcome:
        raise outcome["error"]
    return outcome["machine"]


def unfinished_launches(name: str | None = None) -> list[tuple[Path, Session]]:
    """Machines whose launch was cut off before a session was saved, with the record that names each one."""
    found = []
    for path in sorted((config_dir() / "provisioning").glob("*.json")):
        try:
            record = json.loads(path.read_text())
            session = Session(
                name=record["session"], provider=record["provider"], machine_id=record["machine_id"],
                model="", engine="", url="", work_dir="",
                metadata={"pid": record["machine_id"]} if record["provider"] == "local" else {},
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if name in (None, session.name):
            found.append((path, session))
    return found


@contextmanager
def cleanup_on_close() -> Iterator[None]:
    """Turn a closed terminal or `kill` into an exception, so a launch cleans up as it does for Ctrl-C."""

    def leave(signum: int, _frame: Any) -> None:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)  # a second signal must not cut the cleanup short
        if signum != signal.SIGTERM:
            sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115  the terminal is gone
        raise SystemExit(128 + signum)

    previous: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGHUP", "SIGTERM"):
            sig = getattr(signal, name, None)
            # nohup ignores SIGHUP on purpose; respect that.
            if sig is not None and signal.getsignal(sig) != signal.SIG_IGN:
                previous[sig] = signal.signal(sig, leave)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
