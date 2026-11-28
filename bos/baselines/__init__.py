"""Baselines that do not need search: default schedules, uniform options, cheap-early heuristic.

Search baselines (DiffPro-style, TMPQ-style) live in bos.baselines.search.
"""
from __future__ import annotations

import numpy as np


def default_schedule(backbone: str, K: int):
    """The sampler's default timesteps for K steps, plus the clean terminal (as bos times)."""
    if backbone == "sdxl":       # EulerDiscrete, "leading" spacing, steps_offset 1
        step = 1000 // K
        ts = (np.arange(0, K) * step).round()[::-1].astype(float) + 1
    elif backbone == "pixart_alpha":  # DPMSolverMultistep, "linspace" spacing
        ts = np.linspace(0, 999, K + 1).round()[::-1][:-1].astype(float)
    elif backbone == "sd35_medium":   # FlowMatchEuler, shift 3
        s = np.linspace(1.0, 1 / 1000, K)
        ts = 3 * s / (1 + 2 * s)
        return np.concatenate([ts, [0.0]])
    else:
        raise ValueError(backbone)
    return np.concatenate([ts, [-1.0]])


def snap_to_grid(ts, grid_t):
    """Nearest grid node of each time (for scoring an off-grid schedule with the tables)."""
    nodes = [int(np.argmin(np.abs(grid_t[:-1] - t))) for t in ts[:-1]] + [len(grid_t) - 1]
    out = [nodes[0]]
    for n in nodes[1:]:
        if n > out[-1]:
            out.append(n)
    return tuple(out)


def cheap_early(options, B=10, cheap="mxfp4", split=5):
    """Cheap option in high-noise buckets (b >= split), chameleon_a8 in low-noise buckets."""
    a8 = options.index("chameleon_a8")
    c = options.index(cheap)
    return tuple(c if b >= split else a8 for b in range(B))
