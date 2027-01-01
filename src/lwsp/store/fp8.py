"""Block-scaled FP8 (`F8_E4M3` weight + `weight_scale_inv`), as in Qwen and DeepSeek FP8 checkpoints.

A stored FP8 number is not the weight itself: the real weight is `stored * scale`, with one scale
per block (usually 128 x 128). Edits are made in real units, then packed back.
"""

from __future__ import annotations

import torch

FP8_MAX = 448.0
# Values up to here still round to 448, so a block keeps its scale and its other bytes until it must grow.
_FP8_OVERFLOW = 464.0


def valid_block(shape: list[int], scale_shape: list[int], block: tuple[int, int]) -> bool:
    return len(shape) == len(scale_shape) == 2 and all(
        b > 0 and -(-n // b) == s for n, s, b in zip(shape, scale_shape, block, strict=True)
    )


def _expand(per_block: torch.Tensor, shape: torch.Size, block: tuple[int, int]) -> torch.Tensor:
    out = per_block.repeat_interleave(block[0], 0)[: shape[0]]
    return out.repeat_interleave(block[1], 1)[:, : shape[1]]


def _block_max(x: torch.Tensor, block: tuple[int, int]) -> torch.Tensor:
    pad = (0, -x.shape[1] % block[1], 0, -x.shape[0] % block[0])
    x = torch.nn.functional.pad(x, pad)
    return x.reshape(x.shape[0] // block[0], block[0], -1, block[1]).amax((1, 3))


def decode(weight: torch.Tensor, scale: torch.Tensor, block: tuple[int, int]) -> torch.Tensor:
    """Real FP32 weights from stored FP8 numbers."""
    return weight.to(torch.float32) * _expand(scale.to(torch.float32), weight.shape, block)


def encode_edit(
    weight: torch.Tensor, scale: torch.Tensor, block: tuple[int, int], delta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add a real-unit FP32 `delta` and repack. Returns the new `(weight, scale)`.

    Entries the delta leaves alone keep their exact bytes, unless their block needs a larger scale.
    """
    edited = decode(weight, scale, block) + delta
    old = scale.to(torch.float32)
    peak = _block_max(edited.abs(), block)
    grow = (peak >= old.abs() * _FP8_OVERFLOW) & (peak > 0)
    new_scale = torch.where(grow, peak / FP8_MAX, old).to(scale.dtype)
    new_scale = torch.where(grow, new_scale, scale)
    per_value = _expand(new_scale.to(torch.float32), weight.shape, block)
    stored = torch.where(per_value == 0, torch.zeros_like(edited), edited / per_value)
    packed = stored.clamp(-FP8_MAX, FP8_MAX).to(weight.dtype)
    untouched = (delta == 0) & ~_expand(grow, weight.shape, block)
    out = torch.where(untouched, weight.contiguous().view(torch.uint8), packed.contiguous().view(torch.uint8))
    return out.view(weight.dtype).contiguous(), new_scale.contiguous()
