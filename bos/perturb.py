"""Approximate denoisers (theory Part VI): reversible perturbations of any torch model's nn.Linear layers.

An option is a '+'-joined spec, e.g. "w4g128+a8mx" or "prune0.3":
  fp           no perturbation
  w8           RTN weight fake-quant, symmetric int8 per output channel
  w4g128       RTN weight fake-quant, symmetric int4 in groups of 128 along the input dim (any g: w4g64, ...)
  a8mx/a6mx/a4mx  MX activation fake-quant of every Linear *input* (MXFP8 E4M3, MXFP6 E2M3, MXFP4 E2M1; OCP scale)
  prune<p>     unstructured magnitude pruning of a fraction p of each layer's weights (e.g. prune0.3)
Layers whose qualified name contains any of `skip` (default: lm_head, embeddings) are left untouched.

    P = Perturber(model); P.apply("w4g128+a8mx"); ...; P.restore()
Weight perturbations keep a CPU copy of the original weights so `restore` is exact.
"""
from __future__ import annotations

import re
from typing import Iterable, List

import torch
import torch.nn as nn

from bos.formats import E2M1, E2M3, E4M3, mx_quantize

MX_ACT = {"a8mx": E4M3, "a6mx": E2M3, "a4mx": E2M1}


def _rtn_int(w: torch.Tensor, bits: int, group: int | None) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    W = w.float()
    if group is None:
        s = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax
        return (torch.round(W / s).clamp(-qmax, qmax) * s).to(w.dtype)
    out_f, in_f = W.shape
    assert in_f % group == 0, f"in_features {in_f} not divisible by group {group}"
    G = W.view(out_f, in_f // group, group)
    s = G.abs().amax(dim=2, keepdim=True).clamp(min=1e-12) / qmax
    return (torch.round(G / s).clamp(-qmax, qmax) * s).view(out_f, in_f).to(w.dtype)


def _prune(w: torch.Tensor, p: float) -> torch.Tensor:
    k = int(round(p * w.numel()))
    if k <= 0:
        return w
    thr = w.abs().float().flatten().kthvalue(k).values
    return torch.where(w.abs().float() > thr, w, torch.zeros_like(w))


def parse(spec: str) -> List[str]:
    return [] if spec in ("fp", "", None) else spec.split("+")


class Perturber:
    def __init__(self, model: nn.Module, skip: Iterable[str] = ("lm_head", "embed", "wte", "wpe")):
        self.model = model
        self.layers = [(n, m) for n, m in model.named_modules()
                       if isinstance(m, nn.Linear) and not any(s in n for s in skip)]
        self._orig = {}
        self._hooks = []
        self.spec = "fp"

    @torch.no_grad()
    def apply(self, spec: str):
        assert self.spec == "fp", "restore() before applying another perturbation"
        parts = parse(spec)
        for part in parts:
            if part in MX_ACT:
                fmt = MX_ACT[part]
                for _, m in self.layers:
                    self._hooks.append(m.register_forward_pre_hook(
                        lambda mod, args, _f=fmt: (mx_quantize(args[0], _f, block=32, scale="ocp"),) + tuple(args[1:])))
                continue
            mq = re.fullmatch(r"w(\d+)(?:g(\d+))?", part)
            mp = re.fullmatch(r"prune(0?\.\d+)", part)
            if not (mq or mp):
                raise ValueError(f"unknown perturbation '{part}' in '{spec}'")
            for n, m in self.layers:
                if n not in self._orig:
                    self._orig[n] = m.weight.detach().to("cpu", copy=True)
                if mq:
                    bits, g = int(mq.group(1)), mq.group(2)
                    m.weight.copy_(_rtn_int(m.weight, bits, int(g) if g else None))
                else:
                    m.weight.copy_(_prune(m.weight, float(mp.group(1))))
        self.spec = spec if parts else "fp"
        return self

    @torch.no_grad()
    def restore(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        for n, m in self.layers:
            if n in self._orig:
                m.weight.copy_(self._orig[n].to(m.weight.device))
        self._orig = {}
        self.spec = "fp"
        return self
