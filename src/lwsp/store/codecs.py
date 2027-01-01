"""Canonical tensor codecs.

A stored checkpoint tensor is a physical encoding, not a logical weight.  Codecs
own the boundary between the two:

* additive deltas are always logical FP32 values;
* materialization targets one encoding (a native floating dtype, block-scaled
  FP8, or an opaque format that only accepts complete raw replacements);
* multi-tensor encodings declare their companion tensors so callers never
  split, for example, an FP8 weight from its scale.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lwsp.store import fp8
from lwsp.store.base_model import BaseModelIndex, is_float
from lwsp.store.format import DeltaEntry

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class Encoding:
    """A physical tensor encoding supported by the store."""

    name: str
    kind: str
    dtype: str
    block_size: tuple[int, int] | None = None
    scale_suffix: str | None = None


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    role: str


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    shape: tuple[int, ...]
    encoding: Encoding
    components: tuple[TensorSpec, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.components)


@dataclass(frozen=True)
class CodecCapabilities:
    additive: bool
    raw_replace: bool = True
    row_local: bool = False
    decodable: bool = True


class TensorCodec(ABC):
    """Maps one physical encoding to logical FP32 delta semantics."""

    def __init__(self, encoding: Encoding):
        self.encoding = encoding

    capabilities: CodecCapabilities

    def validate(self, name: str, entry: DeltaEntry, shape: list[int]) -> None:
        caps = self.capabilities
        if entry.kind == "raw" and not caps.raw_replace:
            raise ValueError(f"{name!r} does not support raw replacements")
        if entry.kind != "raw" and not caps.additive:
            raise ValueError(
                f"Parameter {name!r} has non-float dtype {self.encoding.dtype}, which lwsp cannot add an edit to; "
                "use lwsp.raw() to replace the whole tensor."
            )
        _validate_entry_shape(name, entry, shape)

    def validate_group(
        self,
        spec: ParameterSpec,
        entries: Mapping[str, DeltaEntry],
        parent: Mapping[str, DeltaEntry],
    ) -> None:
        """Validate cross-component constraints before merging and on the final edit."""
        owner = entries.get(spec.name)
        previous = parent.get(spec.name)
        for component in spec.components:
            name = component.name
            if name == spec.name:
                continue
            if name in entries and owner is not None and owner.kind != "raw":
                raise ValueError(f"{spec.name!r} manages {name!r} itself; do not edit both.")
            if (
                owner is not None
                and owner.kind == "raw"
                and previous is not None
                and previous.kind != "raw"
                and name not in entries
            ):
                raise ValueError(
                    f"Replace {name!r} with lwsp.raw() in the same call as {spec.name!r}."
                )

    @abstractmethod
    def materialize(
        self,
        entries: Mapping[str, DeltaEntry],
        *,
        index: BaseModelIndex,
        name: str,
    ) -> dict[str, torch.Tensor]:
        """Physical tensor(s) for `name` after applying `entries`."""

    def decode(self, spec: ParameterSpec, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Decode a materialized group without reapplying the edit."""
        return tensors[spec.name]


class FloatCodec(TensorCodec):
    """Native floating-point tensors; additive deltas are rounded to the target dtype."""

    capabilities = CodecCapabilities(additive=True, row_local=True)

    def materialize(
        self,
        entries: Mapping[str, DeltaEntry],
        *,
        index: BaseModelIndex,
        name: str,
    ) -> dict[str, torch.Tensor]:
        return {name: _native_value(index.get_tensor(name), entries.get(name))}


def _native_value(base: torch.Tensor, entry: DeltaEntry | None) -> torch.Tensor:
    if entry is None:
        return base
    if entry.kind == "raw":
        assert entry.tensor is not None
        return entry.tensor.to(base.dtype).contiguous()
    out = base.to(torch.float32)
    if entry.kind == "dense":
        assert entry.tensor is not None
        out = out + entry.tensor
    elif entry.kind == "row_sparse":
        assert entry.rows is not None and entry.row_delta is not None
        if entry.rows.numel() > 0:
            out = out.clone()
            out.index_add_(0, entry.rows, entry.row_delta)
    elif entry.kind == "low_rank":
        assert entry.U is not None and entry.V is not None
        out = out + (entry.U @ entry.V.T)
    else:
        raise ValueError(f"Unknown DeltaEntry kind: {entry.kind}")
    return out.to(base.dtype).contiguous()


class BlockFP8Codec(TensorCodec):
    """Block-scaled FP8 weight and its scale tensor as one atomic encoding."""

    def __init__(self, encoding: Encoding):
        super().__init__(encoding)
        assert encoding.block_size is not None
        self.block_size = encoding.block_size

    capabilities = CodecCapabilities(additive=True)

    def materialize(
        self,
        entries: Mapping[str, DeltaEntry],
        *,
        index: BaseModelIndex,
        name: str,
    ) -> dict[str, torch.Tensor]:
        owner, scale = index.parameters[name].names
        weight = index.get_tensor(owner)
        scale_value = _native_value(index.get_tensor(scale), entries.get(scale))
        entry = entries.get(owner)
        if entry is None:
            return {owner: weight, scale: scale_value}
        if entry.kind == "raw":
            assert entry.tensor is not None
            return {owner: entry.tensor.to(weight.dtype).contiguous(), scale: scale_value}
        delta = entry_to_dense(entry, list(weight.shape))
        new_weight, new_scale = fp8.encode_edit(weight, scale_value, self.block_size, delta)
        return {owner: new_weight, scale: new_scale}

    def decode(self, spec: ParameterSpec, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        owner, scale = spec.names
        return fp8.decode(tensors[owner], tensors[scale], self.block_size)


class OpaqueCodec(TensorCodec):
    """An encoding whose logical values are unknown; only complete raw replacement is safe."""

    capabilities = CodecCapabilities(additive=False, decodable=False)

    def materialize(
        self,
        entries: Mapping[str, DeltaEntry],
        *,
        index: BaseModelIndex,
        name: str,
    ) -> dict[str, torch.Tensor]:
        base = index.get_tensor(name)
        entry = entries.get(name)
        if entry is None:
            return {name: base}
        assert entry.kind == "raw" and entry.tensor is not None
        return {name: entry.tensor.to(base.dtype).contiguous()}


def _validate_entry_shape(name: str, entry: DeltaEntry, shape: list[int]) -> None:
    if entry.kind == "dense":
        assert entry.tensor is not None
        if list(entry.tensor.shape) != shape:
            raise ValueError(
                f"Shape mismatch for {name!r}: expected {shape}, got {list(entry.tensor.shape)}"
            )
    elif entry.kind == "row_sparse":
        assert entry.rows is not None and entry.row_delta is not None
        if len(shape) != 2:
            raise ValueError(f"RowSparse requires a 2D parameter; {name!r} has shape {shape}")
        if entry.row_delta.shape[1] != shape[1]:
            raise ValueError(
                f"RowSparse dim mismatch for {name!r}: expected {shape[1]}, got {entry.row_delta.shape[1]}"
            )
        if entry.rows.numel() > 0 and (
            int(entry.rows.min()) < 0 or int(entry.rows.max()) >= shape[0]
        ):
            raise ValueError(f"RowSparse indices out of range [0, {shape[0]}) for {name!r}")
    elif entry.kind == "low_rank":
        assert entry.U is not None and entry.V is not None
        if len(shape) != 2:
            raise ValueError(f"LowRank requires a 2D parameter; {name!r} has shape {shape}")
        if entry.U.shape[0] != shape[0] or entry.V.shape[0] != shape[1]:
            raise ValueError(
                f"LowRank shape mismatch for {name!r}: expected ({shape[0]}, r) & ({shape[1]}, r), "
                f"got {tuple(entry.U.shape)} & {tuple(entry.V.shape)}"
            )
    elif entry.kind == "raw":
        assert entry.tensor is not None
        if list(entry.tensor.shape) != shape:
            raise ValueError(
                f"RawOverride shape mismatch for {name!r}: expected {shape}, got {list(entry.tensor.shape)}"
            )


def entry_to_dense(entry: DeltaEntry, shape: list[int]) -> torch.Tensor:
    if entry.kind == "dense":
        assert entry.tensor is not None
        return entry.tensor.to(torch.float32).clone()
    if entry.kind == "row_sparse":
        assert entry.rows is not None and entry.row_delta is not None
        out = torch.zeros(shape, dtype=torch.float32)
        out.index_add_(0, entry.rows, entry.row_delta)
        return out
    if entry.kind == "low_rank":
        assert entry.U is not None and entry.V is not None
        return entry.U @ entry.V.T
    raise ValueError(f"Cannot convert entry kind={entry.kind!r} to FP32 dense delta")


CODECS = {"float": FloatCodec, "fp8_block": BlockFP8Codec, "opaque": OpaqueCodec}
ADDITIVE_KINDS = frozenset(kind for kind, codec in CODECS.items() if codec.capabilities.additive)


def _component(index: BaseModelIndex, name: str, role: str) -> TensorSpec:
    if name in index.shapes and name in index.dtypes:
        return TensorSpec(name, tuple(index.shapes[name]), index.dtypes[name], role)
    tensor = index.get_tensor(name)
    return TensorSpec(name, tuple(tensor.shape), tensor.dtype, role)


def _discover_block(index: BaseModelIndex, name: str) -> ParameterSpec | None:
    owner = name.removesuffix("_scale_inv")
    scale = index.fp8_scale(owner)
    if scale is None:
        return None
    weight = _component(index, owner, "weight")
    encoding = Encoding(
        "float8_block",
        "fp8_block",
        str(weight.dtype).removeprefix("torch."),
        index.fp8_block(owner),
        "_scale_inv",
    )
    return ParameterSpec(owner, weight.shape, encoding, (weight, _component(index, scale, "scale")))


DISCOVERERS = (_discover_block,)


class ParameterIndex:
    """Resolve any physical member to one logical parameter, lazily for sharded reads."""

    def __init__(self, index: BaseModelIndex):
        self.index = index
        self._by_name: dict[str, ParameterSpec] = {}

    def __getitem__(self, name: str) -> ParameterSpec:
        if name in self._by_name:
            return self._by_name[name]
        if not self.index.has_param(name):
            raise KeyError(f"Unknown parameter {name!r} in base model")
        for discover in DISCOVERERS:
            spec = discover(self.index, name)
            if spec is not None:
                break
        else:
            tensor = _component(self.index, name, "weight")
            dtype = str(tensor.dtype).removeprefix("torch.")
            encoding = Encoding(dtype, "float" if is_float(tensor.dtype) else "opaque", dtype)
            spec = ParameterSpec(name, tensor.shape, encoding, (tensor,))
        for member in spec.names:
            self._by_name[member] = spec
        return spec

    def edit_shape(self, name: str, entry: DeltaEntry) -> list[int]:
        spec = self[name]
        if name == spec.name and entry.kind != "raw":
            return list(spec.shape)
        return self.index.shapes[name]

    def logical_names(self) -> set[str]:
        return {self[name].name for name in self.index.weight_map}


def encoding_for(index: BaseModelIndex, name: str) -> Encoding:
    return index.parameters[name].encoding


def codec_for_encoding(encoding: Encoding) -> TensorCodec:
    return CODECS[encoding.kind](encoding)


def codec_for(index: BaseModelIndex, name: str) -> TensorCodec:
    return codec_for_encoding(encoding_for(index, name))


def group_names(index: BaseModelIndex, name: str) -> list[str]:
    return list(index.parameters[name].names)
