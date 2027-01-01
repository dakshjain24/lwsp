"""Core types and schemas for lwsp."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

DELTA_FORMAT_VERSION = "lwsp-delta/v1"
DEFAULT_MAX_LOSS = 0.5  # refuse an edit when rounding removes more than this share of it
WARN_LOSS = 0.1
DEFAULT_LORA_RANK = 16
MAX_LORA_RANK = 512
SHORT_CONTEXT = 16000


def short_context_warning(limit: int | None) -> str | None:
    """Message for an automatically chosen context length that is too short for most agents."""
    if limit is None or limit >= SHORT_CONTEXT:
        return None
    return (
        f"Requests are limited to {limit:,} tokens, which is short for an agent. If the model nearly fills "
        "the GPU, use a bigger GPU or a smaller model, or switch from vLLM to SGLang, which can fit more."
    )


@dataclass(frozen=True)
class RowSparse:
    """Row-sparse FP32 delta for a 2D parameter (e.g., lm_head.weight[rows] += delta)."""

    rows: Any  # 1D int tensor/array/list of row indices
    delta: Any  # 2D float tensor/array of shape [len(rows), dim]


@dataclass(frozen=True)
class LowRank:
    """Factored low-rank FP32 delta (base + U @ V.T)."""

    U: Any  # 2D float tensor/array [m, r]
    V: Any  # 2D float tensor/array [n, r]


@dataclass(frozen=True)
class RawOverride:
    """Raw native-dtype verbatim tensor replacement (e.g., FP8 weight + weight_scale_inv)."""

    tensor: Any


def rows(indices: Any, delta: Any) -> RowSparse:
    """Convenience constructor for row-sparse weight edits."""
    return RowSparse(rows=indices, delta=delta)


def low_rank(U: Any, V: Any) -> LowRank:
    """Convenience constructor for factored low-rank (U @ V.T) weight edits."""
    return LowRank(U=U, V=V)


def raw(tensor: Any) -> RawOverride:
    """Convenience constructor for native-dtype verbatim tensor replacement."""
    return RawOverride(tensor=tensor)


class TensorDiffStats(BaseModel):
    name: str
    kind: Literal["dense", "row_sparse", "low_rank", "raw"]
    shape: list[int]
    dtype: str
    n_changed_params: int
    frob_norm: float | None = None
    rel_frob_norm: float | None = None
    max_abs: float | None = None


class EditSurvival(BaseModel):
    """How much of one requested edit was left after rounding to the model's own format."""

    requested_norm: float
    kept: float  # 1.0 = the whole edit landed, 0.0 = it was rounded away
    rounding_error: float  # size of the rounding noise relative to the edit

    @property
    def lost(self) -> float:
        """Share of the edit that rounding removed, from 0.0 to 1.0."""
        return min(1.0, max(0.0, 1.0 - self.kept))


class CheckpointRecord(BaseModel):
    id: int
    ref: str
    parent: str | None = None
    timestamp: float
    note: str = ""
    tags: list[str] = Field(default_factory=list)
    file: str | None = None
    touched_tensors: dict[str, TensorDiffStats] = Field(default_factory=dict)
    survival: dict[str, EditSurvival] = Field(default_factory=dict)  # this edit, compared with its parent
    warnings: list[str] = Field(default_factory=list)

    @property
    def mostly_lost(self) -> dict[str, EditSurvival]:
        return {name: s for name, s in self.survival.items() if s.lost > WARN_LOSS}

    @property
    def rounding_warning(self) -> str | None:
        """One message about what rounding removed from this edit, however many tensors it touched."""
        lost = self.mostly_lost
        if not lost or any("SVD truncation" in msg for msg in self.warnings):  # that warning already counts rounding
            return None
        worst, s = min(lost.items(), key=lambda item: item[1].kept)
        gone = sum(x.kept <= 0 for x in lost.values())
        saved = f"{self.ref} keeps the full-precision edit, so serving it as a LoRA or building on it loses nothing."
        if len(lost) == 1:
            if gone:
                return f"none of your edit to {worst} survived rounding, so serving it live changes nothing. {saved}"
            return (
                f"your edit to {worst} lost {s.lost:.0%} to rounding (noise {s.rounding_error:.0%} of the edit). "
                f"If you serve it live, a weak result may come from the rounding. A larger or more focused edit loses less. {saved}"
            )
        entirely = f", {gone} of them entirely" if gone else ""
        return (
            f"{len(lost)} of {len(self.survival)} edited tensors lost more than {WARN_LOSS:.0%} to rounding{entirely} "
            f"(worst: {worst} lost {s.lost:.0%}). If you serve it live, the model gets only what survived, so a weak result "
            f"may come from the rounding. {saved} Numbers per tensor are in `.survival`."
        )


class GPUProcessInfo(BaseModel):
    pid: int
    used_mb: float
    cmd: str = ""


class GPUDeviceStatus(BaseModel):
    index: int
    device_name: str = ""
    total_mb: float = 0.0
    used_mb: float = 0.0
    free_mb: float = 0.0
    processes: list[GPUProcessInfo] = Field(default_factory=list)


class GPUStatus(BaseModel):
    available: bool = False
    device_name: str = ""
    total_mb: float = 0.0
    used_mb: float = 0.0
    free_mb: float = 0.0
    processes: list[GPUProcessInfo] = Field(default_factory=list)
    devices: list[GPUDeviceStatus] = Field(default_factory=list)


class Serving(BaseModel):
    """What the engine is serving right now."""

    live: str  # the version in the engine's own weights, answered by /v1
    loras: list[str] = Field(default_factory=list)  # versions served next to it, answered by /ref/{ref}/v1


class ServerStatus(BaseModel):
    model_id: str
    model_path: str
    engine: str
    engine_state: Literal["awake", "asleep", "starting", "updating", "error"]
    frozen: bool
    freeze_reason: str = ""
    active_ckpt_id: int  # the live version
    active_ref: str
    serving: Serving
    lora_slots: int = 0  # how many LoRAs can be served at once
    lora_rank: int = 0
    tags: dict[str, int] = Field(default_factory=dict)
    total_checkpoints: int
    openai_base_url: str
    control_url: str
    chat_url: str
    gpu: GPUStatus = Field(default_factory=GPUStatus)
    touched_tensors: dict[str, TensorDiffStats] = Field(default_factory=dict)
    sleep_count: int = 0
    wake_count: int = 0
    total_sleep_s: float = 0.0
    total_wake_s: float = 0.0
    total_sleep_wake_s: float = 0.0
    max_loss: float = DEFAULT_MAX_LOSS
    context_length: int | None = None  # longest request the engine accepts, in tokens


class EditRequest(BaseModel):
    patch_path: str | None = None
    replace_keys: list[str] = Field(default_factory=list)
    reset: list[str] = Field(default_factory=list)
    from_ref: str = "current"
    tag: str | None = None
    note: str = ""
    max_loss: float | None = Field(default=None, ge=0, le=1)  # None = the server's own limit


class ImportCheckpointRequest(BaseModel):
    source: str
    tag: str | None = "trained"
    scale: float = 1.0
    rank: int | None = Field(default=None, ge=1)
    atol: float = Field(default=0.0, ge=0.0)
    max_loss: float = Field(default=1.0, ge=0, le=1)
    note: str = ""


class ServeRequest(BaseModel):
    live: str
    loras: list[str] = Field(default_factory=list)


class TagRequest(BaseModel):
    name: str
    ref: str = "current"


class ExportRequest(BaseModel):
    out_dir: str
    ref: str = "current"
    standalone: bool = False


class FreezeRequest(BaseModel):
    frozen: bool
    reason: str = "human testing"


class WakeRequest(BaseModel):
    force: bool = False


class PruneRequest(BaseModel):
    keep_refs: list[str] = Field(default_factory=list)
