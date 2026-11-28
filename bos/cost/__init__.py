"""Roofline cost model.

cost(o) = max(flops / peak[fmt], bytes / bw), normalized so one `chameleon_a8` guided
evaluation (a CFG pair = 2 forward passes) is 1 budget unit. Also BOPs and the
elasticities eps_c, eps_D used by the T15a share test.

GEMM rate rule (``operand_rule``): tensor cores need both operands in one format
class, so a GEMM runs at the rate of max(weight bits, activation bits) ("max", default);
"act" charges activation bits only (an optimistic, mixed-operand hypothetical).
Attention BMMs and other unquantized ops run at the fp16 rate in every arm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# peak dense throughput in TFLOP/s (TOP/s for int) by compute bit-width class, bandwidth in TB/s
DEVICES: Dict[str, dict] = {
    # A100 80GB PCIe: no FP8/FP6/FP4 tensor cores; 8-bit work runs on the INT8 path
    "a100": dict(peak={16: 312.0, 8: 624.0, 6: 624.0, 4: 624.0}, bw=1.94),
    # H100 SXM: FP8 tensor cores; FP6/FP4 run on the FP8 path
    "h100": dict(peak={16: 989.0, 8: 1979.0, 6: 1979.0, 4: 1979.0}, bw=3.35),
    # B200: FP6 at the FP8 rate, FP4 at 2x
    "b200": dict(peak={16: 2250.0, 8: 4500.0, 6: 4500.0, 4: 9000.0}, bw=8.0),
    # Jetson AGX Orin 64GB: INT8 dense ~138 TOPS, FP16 ~69; no FP8/FP4
    "jetson_orin": dict(peak={16: 69.0, 8: 138.0, 6: 138.0, 4: 138.0}, bw=0.2048),
    # idealized bit-proportional hardware (A7 reference): throughput proportional to 8/bits
    "proportional": dict(peak={16: 500.0, 8: 1000.0, 6: 1000.0 * 8 / 6, 4: 2000.0}, bw=4.0),
}

OPTION_ABITS = {"fp16": 16, "chameleon_a8": 8, "mxfp8": 8, "mxfp6": 6, "mxfp6_e2m3": 6,
                "mxfp6_e3m2": 6, "mxfp4": 4}
MX_SCALE_BITS = 8 / 32  # one E8M0 scale per 32-element block


@dataclass
class LayerStat:
    name: str
    macs: int          # multiply-accumulates per forward pass (batch 1)
    act_in: int        # quantized activation elements read per forward pass
    params: int        # weight elements
    quantized: bool = True


@dataclass
class ModelStat:
    layers: List[LayerStat]
    other_flops: float = 0.0   # unquantized FLOPs per pass (attention BMMs, norms), fp16 rate
    other_bytes: float = 0.0   # unquantized bytes per pass

    @property
    def qmacs(self):
        return sum(l.macs for l in self.layers if l.quantized)

    @property
    def params(self):
        return sum(l.params for l in self.layers)


def _bits_with_scale(option: str, bits: int) -> float:
    return bits + (MX_SCALE_BITS if option.startswith("mx") else 0.0)


def eval_cost(stat: ModelStat, option: str, wbits: int, device: str = "b200", batch: int = 2,
              operand_rule: str = "max", weight_bits_eff: Optional[float] = None) -> dict:
    """Seconds for one guided evaluation (`batch` forward passes sharing one weight read)."""
    dev = DEVICES[device]
    ab = OPTION_ABITS[option]
    cb = max(wbits, ab) if operand_rule == "max" else ab
    cls = 16 if cb > 8 else (8 if cb > 6 else (6 if cb > 4 else 4))
    flops_q = 2.0 * stat.qmacs * batch
    t_comp = flops_q / (dev["peak"][cls] * 1e12) + stat.other_flops * batch / (dev["peak"][16] * 1e12)
    wb = weight_bits_eff if weight_bits_eff is not None else wbits
    w_bytes = stat.params * wb / 8.0
    a_bytes = sum(l.act_in for l in stat.layers if l.quantized) * batch * _bits_with_scale(option, ab) / 8.0
    bytes_ = w_bytes + a_bytes + stat.other_bytes * batch
    t_mem = bytes_ / (dev["bw"] * 1e12)
    bops = flops_q / 2 * wbits * ab
    return dict(seconds=max(t_comp, t_mem), t_compute=t_comp, t_memory=t_mem, flops=flops_q,
                bytes=bytes_, bops=bops, bound="compute" if t_comp >= t_mem else "memory")


def option_costs(stat: ModelStat, options: List[str], wbits: int, device: str = "b200",
                 batch: int = 2, operand_rule: str = "max", resolution: int = 4,
                 weight_bits_eff: Optional[float] = None) -> dict:
    """Per-option cost in A8 units (float) and as integers at `resolution` units per A8 eval."""
    base = eval_cost(stat, "chameleon_a8", wbits, device, batch, operand_rule, weight_bits_eff)["seconds"]
    out = {}
    for o in options:
        c = eval_cost(stat, o, wbits, device, batch, operand_rule, weight_bits_eff)
        rel = c["seconds"] / base
        out[o] = dict(rel=rel, int=max(1, int(round(rel * resolution))), **c)
    return out


def elasticities(bits: List[float], cost: List[float], D: List[float]) -> List[dict]:
    """Finite-difference eps_c = c'/c and eps_D = -D'/D between adjacent menu points (sorted by bits)."""
    order = np.argsort(bits)
    b, c, d = (np.asarray(v, dtype=float)[order] for v in (bits, cost, D))
    out = []
    for k in range(len(b) - 1):
        db = b[k + 1] - b[k]
        bm = 0.5 * (b[k] + b[k + 1])
        # log-derivatives are the exact elasticities of a local power law
        eps_c = (np.log(c[k + 1]) - np.log(c[k])) / db
        eps_D = -(np.log(d[k + 1]) - np.log(d[k])) / db
        out.append(dict(b_lo=b[k], b_hi=b[k + 1], b_mid=bm, eps_c=eps_c, eps_D=eps_D,
                        predicted_share=eps_c / eps_D if eps_D > 0 else np.nan))
    return out


def count_model(module, run_forward, quantized_types=None) -> ModelStat:
    """Count MACs / activation elements / params of Linear and Conv layers with forward hooks.

    `run_forward()` must execute exactly one batch-1 forward pass of `module`.
    """
    import torch
    import torch.nn as nn
    types = quantized_types or (nn.Linear, nn.Conv2d)
    stats, hooks = [], []

    def mk(name, m):
        def hook(mod, inp, out):
            x = inp[0]
            if isinstance(mod, nn.Linear) or (hasattr(mod, "in_features") and not hasattr(mod, "kernel_size")):
                macs = x.numel() // x.shape[-1] * mod.in_features * mod.out_features
            else:
                k = int(np.prod(mod.kernel_size)) if hasattr(mod, "kernel_size") else 1
                macs = out.numel() * (mod.in_channels // mod.groups) * k
            w = getattr(mod, "weight", None)
            stats.append(LayerStat(name, int(macs), int(x.numel()), int(w.numel()) if w is not None else 0))
        return hook

    for name, m in module.named_modules():
        if isinstance(m, types):
            hooks.append(m.register_forward_hook(mk(name, m)))
    try:
        with torch.no_grad():
            run_forward()
    finally:
        for h in hooks:
            h.remove()
    return ModelStat(stats)
