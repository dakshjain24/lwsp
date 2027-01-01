"""Durable journal for one live-weight deployment."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path


class DeploymentPhase(StrEnum):
    PREPARED = "prepared"
    APPLYING = "applying"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"


@dataclass(frozen=True)
class DeploymentTransaction:
    id: str
    phase: DeploymentPhase
    previous: str
    target: str
    updated_at: float

    @classmethod
    def from_dict(cls, raw: dict) -> DeploymentTransaction:
        phase = DeploymentPhase(raw["phase"])
        return cls(
            id=str(raw["id"]),
            phase=phase,
            previous=str(raw["previous"]),
            target=str(raw["target"]),
            updated_at=float(raw.get("updated_at", 0.0)),
        )


class DeploymentJournal:
    """Persist the active transaction so a crash cannot look like a clean commit."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def unresolved(self) -> bool:
        return self.path.is_file()

    def read(self) -> DeploymentTransaction | None:
        if not self.path.is_file():
            return None
        raw = json.loads(self.path.read_text())
        if not isinstance(raw, dict):
            raise ValueError(f"Malformed deployment journal: {self.path}")
        return DeploymentTransaction.from_dict(raw)

    def _write(self, tx: DeploymentTransaction) -> DeploymentTransaction:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(asdict(tx), indent=2))
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)
        return tx

    def begin(self, previous: str, target: str) -> DeploymentTransaction:
        tx = DeploymentTransaction(
            id=uuid.uuid4().hex,
            phase=DeploymentPhase.PREPARED,
            previous=previous,
            target=target,
            updated_at=time.time(),
        )
        return self._write(tx)

    def mark(self, tx: DeploymentTransaction, phase: DeploymentPhase) -> DeploymentTransaction:
        updated = DeploymentTransaction(
            id=tx.id,
            phase=phase,
            previous=tx.previous,
            target=tx.target,
            updated_at=time.time(),
        )
        return self._write(updated)

    def resolve(self, tx: DeploymentTransaction, phase: DeploymentPhase) -> None:
        self.mark(tx, phase)
        self.clear()

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)
