"""Engine-aware deployment planning.

The store decides which logical tensors changed.  A deployment decides whether
those changes can be represented in the engine's serving encoding, which
physical tensors must move together, and whether the result is live-swappable,
raw-only, or only fit for export.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import torch

from lwsp.store.apply import same_entry
from lwsp.store.base_model import BaseModelIndex, is_float
from lwsp.store.codecs import (
    ADDITIVE_KINDS,
    CODECS,
    Encoding,
    ParameterSpec,
    codec_for_encoding,
    group_names,
)
from lwsp.store.format import DeltaEntry
from lwsp.types import TensorDiffStats


class SwapMode(StrEnum):
    LIVE_SWAP = "live_swap"
    RAW_ONLY = "raw_only"
    EXPORT_ONLY = "export_only"


class DeploymentError(ValueError):
    """A target version cannot be deployed to this engine in the requested way."""


@dataclass(frozen=True)
class SwapCapabilities:
    """Encoding kinds an engine can load while running, and those that need export."""

    live_additive: frozenset[str] = ADDITIVE_KINDS
    live_raw: frozenset[str] = frozenset(CODECS)
    export_only: frozenset[str] = frozenset()

    def mode_for(self, encoding: Encoding, entry: DeltaEntry | TensorDiffStats | None) -> SwapMode:
        kind = encoding.kind
        if kind in self.export_only:
            return SwapMode.EXPORT_ONLY
        is_raw = entry is None or entry.kind == "raw"
        if is_raw:
            return SwapMode.LIVE_SWAP if kind in self.live_raw else SwapMode.EXPORT_ONLY
        if codec_for_encoding(encoding).capabilities.additive and kind in self.live_additive:
            return SwapMode.LIVE_SWAP
        if kind in self.live_raw:
            return SwapMode.RAW_ONLY
        return SwapMode.EXPORT_ONLY


@dataclass(frozen=True)
class SwapUnit:
    """One atomic set of physical tensors the engine must receive together."""

    tensors: tuple[str, ...]
    encoding: Encoding
    mode: SwapMode
    changed: tuple[str, ...] = ()

    @property
    def owner(self) -> str:
        return self.tensors[0]


@dataclass(frozen=True)
class DeploymentPlan:
    """A validated transition between two versions."""

    units: tuple[SwapUnit, ...]

    @property
    def mode(self) -> SwapMode:
        if any(unit.mode is SwapMode.EXPORT_ONLY for unit in self.units):
            return SwapMode.EXPORT_ONLY
        if any(unit.mode is SwapMode.RAW_ONLY for unit in self.units):
            return SwapMode.RAW_ONLY
        return SwapMode.LIVE_SWAP

    @property
    def tensor_names(self) -> tuple[str, ...]:
        return tuple(name for unit in self.units for name in unit.tensors)

    @property
    def blocked(self) -> tuple[SwapUnit, ...]:
        return tuple(unit for unit in self.units if unit.mode is not SwapMode.LIVE_SWAP)

    def require_live_swap(self) -> None:
        blocked = self.blocked
        if not blocked:
            return
        details = "; ".join(
            f"{', '.join(unit.tensors)} ({unit.encoding.name}, {unit.mode.value})"
            for unit in blocked
        )
        raise DeploymentError(f"Target cannot be live-swapped by this engine: {details}")


def _mode_rank(mode: SwapMode) -> int:
    return {SwapMode.LIVE_SWAP: 0, SwapMode.RAW_ONLY: 1, SwapMode.EXPORT_ONLY: 2}[mode]


def _worst_modes(modes: Iterable[SwapMode]) -> SwapMode:
    return max(modes, key=_mode_rank, default=SwapMode.LIVE_SWAP)


def changed_logical_names(
    old_entries: Mapping[str, DeltaEntry],
    new_entries: Mapping[str, DeltaEntry],
) -> list[str]:
    names = set(old_entries) | set(new_entries)
    return sorted(
        name for name in names if not _same_optional(old_entries.get(name), new_entries.get(name))
    )


def _same_optional(a: DeltaEntry | None, b: DeltaEntry | None) -> bool:
    if a is None or b is None:
        return a is b
    return same_entry(a, b)


class Deployment:
    """The store + engine pair responsible for safe weight transitions."""

    def __init__(self, store, engine):
        self.store = store
        self.engine = engine

    @property
    def index(self) -> BaseModelIndex:
        return self.store.base_index

    def capabilities(self) -> SwapCapabilities:
        method = getattr(self.engine, "swap_capabilities", None)
        return method() if callable(method) else SwapCapabilities()

    def _target(self, spec: ParameterSpec) -> torch.dtype | None:
        method = getattr(self.engine, "runtime_dtype", None)
        dtype = method(spec) if method else None
        if dtype is not None and (
            not is_float(dtype) or not codec_for_encoding(spec.encoding).capabilities.decodable
        ):
            raise DeploymentError(
                f"Cannot convert {spec.name!r} from {spec.encoding.name} to {dtype}"
            )
        return dtype

    def runtime_weights(
        self, updates: list[tuple[str, torch.Tensor]]
    ) -> list[tuple[str, torch.Tensor]]:
        """Use identical conversion on startup, live updates and recovery."""
        physical = dict(updates)
        result = {}
        for name, value in updates:
            spec = self.index.parameters[name]
            dtype = self._target(spec)
            if dtype is None:
                result[name] = value
            elif spec.name not in result:
                codec = codec_for_encoding(spec.encoding)
                result[spec.name] = codec.decode(spec, physical).to(dtype)
        return list(result.items())

    def plan_entries(
        self,
        old_entries: Mapping[str, DeltaEntry],
        new_entries: Mapping[str, DeltaEntry],
        *,
        changed_names: Sequence[str] | None = None,
        companions: Iterable[str] = (),
    ) -> DeploymentPlan:
        """Plan the physical work for an already-resolved set of changed tensors.

        `changed_names` are physical tensor names produced by the store transition;
        `companions` are additional unchanged tensors the engine requires in the
        same request.  When omitted, logical differences are derived from entries.
        """
        logical = (
            changed_logical_names(old_entries, new_entries)
            if changed_names is None
            else changed_names
        )
        return self.plan_updates(new_entries, logical, companions)

    def plan_updates(
        self,
        new_entries: Mapping[str, DeltaEntry | TensorDiffStats],
        changed_names: Sequence[str],
        companions: Iterable[str] = (),
    ) -> DeploymentPlan:
        """Once the transition is known, only edit kinds are needed to check engine support."""
        changed = {member for name in changed_names for member in group_names(self.index, name)}
        required = changed | set(companions)
        if not required:
            return DeploymentPlan(())
        groups = self._groups(sorted(required))
        units: list[SwapUnit] = []
        caps = self.capabilities()
        for group in groups:
            names = tuple(group)
            modes = []
            encodings = []
            for tensor in names:
                spec = self.index.parameters[tensor]
                entry = new_entries.get(tensor, new_entries.get(spec.name))
                dtype = self._target(spec)
                encoding = spec.encoding
                if dtype is not None:
                    native = str(dtype).removeprefix("torch.")
                    encoding = Encoding(native, "float", native)
                encodings.append(encoding)
                modes.append(caps.mode_for(encoding, entry))
            mode = _worst_modes(modes)
            enc = encodings[modes.index(mode)]
            units.append(
                SwapUnit(
                    tensors=names,
                    encoding=enc,
                    mode=mode,
                    changed=tuple(name for name in names if name in changed),
                )
            )
        return DeploymentPlan(tuple(units))

    def plan(self, target: str, *, current: str = "current") -> DeploymentPlan:
        """Plan a transition using the engine to discover dependency closures."""
        old_entries = self.store.load_entries(current)
        new_entries = self.store.load_entries(target)
        changed = changed_logical_names(old_entries, new_entries)
        physical = {member for name in changed for member in group_names(self.index, name)}
        companions = self.engine.companions(sorted(physical), self.index)
        return self.plan_entries(
            old_entries, new_entries, changed_names=sorted(physical), companions=companions
        )

    def _groups(self, names: list[str]) -> list[list[str]]:
        method = getattr(self.engine, "swap_groups", None)
        if callable(method):
            groups = [list(group) for group in method(names, self.index)]
        else:
            groups = [[name] for name in names]
        covered = {name for group in groups for name in group}
        groups.extend([name] for name in names if name not in covered)
        return [sorted(group) for group in groups]
