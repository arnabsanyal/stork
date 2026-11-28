"""DiffPro-style evolutionary search over (timestep subset, per-bucket option) under the same budget.

Fitness = mean paired LPIPS vs FP on held-out search prompts (lower is better). Population seeded with
the default schedule; tournament selection; mutation flips one timestep in/out or one bucket's option;
infeasible candidates repaired by dropping the costliest step. Elitism keeps the best candidate.
Every generation is checkpointed; evaluated candidates are cached; forward passes are counted.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

Cand = Tuple[Tuple[int, ...], Tuple[int, ...]]  # (sorted evaluation nodes, per-bucket options)


@dataclass
class SearchSpace:
    G: int                      # evaluation nodes 0..G-1 (node G = clean terminal)
    bucket: np.ndarray          # (G,)
    cost: np.ndarray            # (O,) integer option cost
    U: int                      # budget
    n_opt: int
    evals_per_step: int = 1

    def cost_of(self, c: Cand) -> int:
        nodes, opts = c
        return int(sum(self.cost[opts[self.bucket[n]]] * self.evals_per_step for n in nodes))

    def repair(self, c: Cand) -> Cand:
        nodes, opts = list(c[0]), c[1]
        while self.cost_of((tuple(nodes), opts)) > self.U and len(nodes) > 1:
            k = int(np.argmax([self.cost[opts[self.bucket[n]]] for n in nodes[1:]])) + 1  # keep node 0 (t_max)
            nodes.pop(k)
        return tuple(sorted(nodes)), opts

    def mutate(self, c: Cand, rng) -> Cand:
        nodes, opts = set(c[0]), list(c[1])
        if rng.random() < 0.5:
            n = int(rng.integers(1, self.G))
            nodes.symmetric_difference_update({n})
            nodes.add(0)
        else:
            b = int(rng.integers(0, len(opts)))
            opts[b] = int(rng.integers(0, self.n_opt))
        return self.repair((tuple(sorted(nodes)), tuple(opts)))


def evolve(space: SearchSpace, fitness: Callable[[Cand], float], seeds: Sequence[Cand], pop: int = 32,
           gens: int = 50, tour: int = 4, rng_seed: int = 0, ckpt: str | None = None,
           on_gen: Callable | None = None):
    rng = np.random.default_rng(rng_seed)
    cache: Dict[str, float] = {}
    state = dict(gen=0, population=[], history=[])
    if ckpt and os.path.exists(ckpt):
        state = json.load(open(ckpt))
        cache = {k: v for k, v in state.get("cache", {}).items()}
        rng = np.random.default_rng(rng_seed + 1000 * state["gen"])

    def key(c):
        return json.dumps([list(c[0]), list(c[1])])

    def fit(c):
        k = key(c)
        if k not in cache:
            cache[k] = float(fitness(c))
        return cache[k]

    if not state["population"]:
        P = [space.repair(s) for s in seeds]
        while len(P) < pop:
            P.append(space.mutate(P[int(rng.integers(0, len(seeds)))], rng))
        state["population"] = [[list(c[0]), list(c[1])] for c in P]
    P = [(tuple(a), tuple(b)) for a, b in state["population"]]
    for g in range(state["gen"], gens):
        F = [fit(c) for c in P]
        best = int(np.argmin(F))
        state["history"].append(dict(gen=g, best=F[best], mean=float(np.mean(F)), cand=key(P[best]),
                                     n_evaluated=len(cache), time=time.time()))
        newP = [P[best]]
        while len(newP) < pop:
            idx = rng.choice(len(P), size=tour, replace=False)
            parent = P[int(idx[np.argmin([F[i] for i in idx])])]
            newP.append(space.mutate(parent, rng))
        P = newP
        state.update(gen=g + 1, population=[[list(c[0]), list(c[1])] for c in P], cache=cache)
        if ckpt:
            json.dump(state, open(ckpt, "w"))
        if on_gen:
            on_gen(state)
    F = [fit(c) for c in P]
    best = int(np.argmin(F))
    return P[best], F[best], state
