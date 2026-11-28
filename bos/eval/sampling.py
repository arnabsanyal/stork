"""Sampling with per-call options: the allocated sampler, FP references, and synthetic injection."""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
import torch

from bos.solvers import Pred, sample, to_pred


def initial_noise(bb, seeds: Sequence[int]):
    return torch.stack([torch.randn(bb.latent_shape, generator=torch.Generator(device="cuda").manual_seed(int(s)),
                                    device="cuda") for s in seeds]).float()


def make_f(bb, cond, options_per_bucket: Optional[Sequence[str]] = None, option: Optional[str] = None,
           inject: Optional[Callable] = None, record: Optional[list] = None,
           options_per_step: Optional[Sequence[str]] = None):
    """f(x, t, i) -> Pred. Option per call = options_per_step[i] if given, else options_per_bucket[bucket(t)]
    (or a fixed `option`).

    inject(i, t, eps) -> eps + Delta adds a synthetic error to the eps prediction (G2 test).
    """
    def f(x, t, i):
        if options_per_step is not None:
            o = options_per_step[i]
        else:
            o = option if option is not None else options_per_bucket[bb.bucket(t)]
        nat = bb.f(x, t, cond, o).float()
        p = to_pred(nat, x.float(), t, bb.sched, bb.param)
        if inject is not None:
            e = inject(i, t, p.eps)
            p = to_pred(e, x.float(), t, bb.sched, "eps")
        if record is not None:
            record.append((t, o))
        return p
    return f


@torch.no_grad()
def run(bb, cond, xT, schedule_t, solver: str, options_per_bucket=None, option=None, inject=None,
        noise_seed: Optional[int] = None, options_per_step=None):
    """noise_seed seeds the ancestral sampler's per-step noise, so arms that share prompts, seeds and
    batch layout draw identical noise (paired comparisons); deterministic solvers ignore it."""
    rec = []
    f = make_f(bb, cond, options_per_bucket, option, inject, rec, options_per_step)
    kw = {}
    if solver == "ancestral" and noise_seed is not None:
        kw["generator"] = torch.Generator(device=xT.device).manual_seed(int(noise_seed))
    x, _ = sample(xT.clone(), np.asarray(schedule_t, dtype=float), f, solver, bb.sched, **kw)
    return x, rec


def grid_schedule(grid_t, K: int):
    """K steps on grid nodes, uniform in node index (= uniform in log-SNR), plus the clean terminal."""
    G = len(grid_t) - 1
    nodes = np.unique(np.round(np.linspace(0, G - 1, K)).astype(int))
    nodes = list(nodes) + [G]
    return tuple(nodes), np.asarray(grid_t)[nodes]
