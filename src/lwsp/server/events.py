"""The log of what happened on the server, which the control page and `lwsp logs` follow."""

from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any


class EventLog:
    """Keeps the latest events, and sends new ones to everyone listening."""

    def __init__(self) -> None:
        self._events: deque[dict[str, Any]] = deque(maxlen=500)
        self.listeners: set[asyncio.Queue[dict[str, Any]]] = set()
        self._seq = 0

    def emit(self, kind: str, message: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        self._seq += 1
        event = {"seq": self._seq, "ts": round(time.time(), 3), "kind": kind, "message": message, "data": data or {}}
        self._events.append(event)
        for queue in list(self.listeners):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
        return event

    def recent(self, count: int | None = None) -> list[dict[str, Any]]:
        return list(self._events)[-count if count else 0 :]

    async def follow(self) -> AsyncIterator[dict[str, Any]]:
        """Recent events first, then new ones as they happen."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        for event in self.recent():
            yield event
        self.listeners.add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self.listeners.discard(queue)


def tail(path: Path | None, lines: int) -> str:
    """The last lines of a file, without reading all of it."""
    if path is None or not path.is_file():
        return ""
    try:
        with path.open("rb") as file:
            size = file.seek(0, os.SEEK_END)
            file.seek(max(0, size - max(65536, lines * 512)))
            text = file.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])
