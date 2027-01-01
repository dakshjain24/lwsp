"""Compute providers: where a session runs (`modal`, `daytona` or `local`)."""

from __future__ import annotations

from lwsp.compute.base import ComputeProvider
from lwsp.compute.daytona import DaytonaProvider
from lwsp.compute.local import LocalProvider
from lwsp.compute.modal import ModalProvider
from lwsp.compute.session import Session

PROVIDERS: dict[str, type[ComputeProvider]] = {p.name: p for p in (ModalProvider, DaytonaProvider, LocalProvider)}


def get_provider(name: str) -> ComputeProvider:
    if name not in PROVIDERS:
        raise ValueError(f"Unknown compute provider {name!r}. Choose one of: {', '.join(PROVIDERS)}")
    return PROVIDERS[name]()


__all__ = ["PROVIDERS", "ComputeProvider", "Session", "get_provider"]
