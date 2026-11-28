"""MX activation simulators: MXFP8 (E4M3), MXFP6 (E2M3, E3M2), MXFP4 (E2M1).

Block of 32 elements with a shared power-of-two (E8M0) scale. Two scale conventions:

* ``"ocp"``: OCP MX v1.0, shared exponent = floor(log2 amax) - emax_elem, so the
  block maximum lands in the element format's top binade. Default for FP6/FP4.
* ``"chameleon"``: shared exponent = floor(log2 amax) (block max normalized into
  [1, 2)), as in Chameleon's ``DynamicTimestepFakeQuantize._mx_block_quantize``.
  With E4M3 this reproduces Chameleon's MXFP8 path bit-for-bit (tests/test_formats.py).

Blocking follows Chameleon: the tensor is flattened in memory order and cut into
contiguous blocks of 32 (``axis=None``); ``axis=-1`` blocks along the last dim instead.
Element rounding is round-to-nearest-even with subnormals; values saturate at the
format's largest finite value (MX element formats have no inf/NaN except E4M3fn's NaN).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FPFormat:
    name: str
    ebits: int
    mbits: int
    max_override: float | None = None  # E4M3fn: 448 (top mantissa code is NaN)

    @property
    def bias(self) -> int:
        return 2 ** (self.ebits - 1) - 1

    @property
    def emax(self) -> int:  # largest unbiased exponent of a normal number
        return 2**self.ebits - 1 - self.bias

    @property
    def emin(self) -> int:
        return 1 - self.bias

    @property
    def max_value(self) -> float:
        if self.max_override is not None:
            return self.max_override
        return (2 - 2.0 ** (-self.mbits)) * 2.0**self.emax

    @property
    def bits(self) -> int:
        return 1 + self.ebits + self.mbits


E4M3 = FPFormat("e4m3", 4, 3, max_override=448.0)
E5M2 = FPFormat("e5m2", 5, 2, max_override=57344.0)
E2M3 = FPFormat("e2m3", 2, 3)
E3M2 = FPFormat("e3m2", 3, 2)
E2M1 = FPFormat("e2m1", 2, 1)
FORMATS = {f.name: f for f in (E4M3, E5M2, E2M3, E3M2, E2M1)}


def fp_round(x: torch.Tensor, fmt: FPFormat) -> torch.Tensor:
    """Round float32 x to the nearest value of `fmt` (RNE, subnormals, saturating)."""
    x = x.float()
    ax = x.abs()
    # floor(log2|x|) exactly from the float32 exponent field (float32 subnormals -> clamped to emin)
    e = ((ax.view(torch.int32) >> 23) - 127).clamp(min=fmt.emin)
    # 2^(e - mbits) built from its exponent bits (e - mbits >= -126 for every MX element format)
    step = ((e - fmt.mbits + 127) << 23).view(torch.float32)
    q = torch.round(ax / step) * step
    q = q.clamp(max=fmt.max_value)
    return torch.copysign(q, x)


def mx_quantize(x: torch.Tensor, fmt: FPFormat, block: int = 32, scale: str = "ocp",
                axis: int | None = None) -> torch.Tensor:
    """Fake-quantize x to MX(fmt) with block size `block`; returns x's shape and dtype."""
    orig_dtype, shape = x.dtype, x.shape
    if axis is None:
        flat = x.float().flatten()
    else:
        flat = x.float().movedim(axis, -1).contiguous().flatten()
    n = flat.numel()
    pad = (block - n % block) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(-1, block)
    amax = blocks.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-10)
    if scale == "chameleon":
        # mirror Chameleon's computation exactly (log2 + floor), for bit-exactness
        eblock = torch.floor(torch.log2(amax))
    elif scale == "ocp":
        _, e = torch.frexp(amax)
        eblock = ((e - 1).float() - fmt.emax).clamp(-127, 127)  # E8M0 range
    else:
        raise ValueError(scale)
    bscale = torch.pow(2.0, eblock)
    q = fp_round(blocks / bscale, fmt)
    out = (q * bscale).flatten()[:n]
    if axis is None:
        return out.view(shape).to(orig_dtype)
    moved = list(x.movedim(axis, -1).shape)
    return out.view(moved).movedim(-1, axis).to(orig_dtype)


# Activation option menu. `chameleon_a8` is Chameleon's own LUT path, not simulated here.
MX_OPTIONS = {
    "mxfp8": dict(fmt=E4M3, bits=8),
    "mxfp6_e2m3": dict(fmt=E2M3, bits=6),
    "mxfp6_e3m2": dict(fmt=E3M2, bits=6),
    "mxfp4": dict(fmt=E2M1, bits=4),
}
