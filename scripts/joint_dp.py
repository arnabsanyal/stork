"""Joint "when and how precisely" DP: choose the sampling timesteps AND the evaluation option of every step under a
hardware cost budget, by trajectory matching to a dense FP teacher (OSS-style state DP, see oss_dp.py).

State (j, b): the student state reached at grid node j having spent b cost units, kept only if it is the closest
to the teacher state at j among states reaching j with that spend. A state at node i is expanded only if it is on
the Pareto front at i (no cheaper state is closer). One evaluation per (state, option) serves every jump i -> j.
Option costs come from bos.cost (B200 roofline, operand rule max(w, a)), in units of 1/resolution A8 evaluations.

Baselines written at the same budgets (same allocation format, `options_per_step`):
  lin_<o>      : single option o on the linear-in-t schedule with the largest K that fits the budget
  linfp<m>     : first m steps FP, rest MXFP4, linear-in-t, largest K that fits (m tuned on the search prompts)
  dpT_<o>      : time-only DP with the single option o (this script with --options o)
  joint        : this DP over all options
Outputs: allocations/<bb>_w<b>_jdp_<method>_B<B>.json and results/joint_dp_<bb>_w<b><tag>.json (held-out L2).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.cost import LayerStat, ModelStat, option_costs  # noqa: E402
from bos.eval.prompts import pool  # noqa: E402
from bos.eval.sampling import initial_noise  # noqa: E402
from bos.models import ChameleonBackbone  # noqa: E402
from bos.solvers import make_grid, to_pred  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="pixart_alpha")
ap.add_argument("--wbits", type=int, default=4)
ap.add_argument("--options", default="fp,mxfp6,mxfp4")
ap.add_argument("--device", default="b200")
ap.add_argument("--resolution", type=int, default=4, help="cost units per A8 evaluation")
ap.add_argument("--budgets", default="40,28", help="in cost units (40 = ten A8/MXFP6 evaluations at resolution 4)")
ap.add_argument("--G", type=int, default=32)
ap.add_argument("--fine", type=int, default=6)
ap.add_argument("--P", type=int, default=8)
ap.add_argument("--V", type=int, default=12)
ap.add_argument("--tag", default="")
args = ap.parse_args()

M = yaml.safe_load(open(os.path.join(ROOT, "configs", "paths.yaml")))
bb = ChameleonBackbone(args.backbone, args.wbits, M["CHAMELEON_ARTIFACTS"][args.backbone][f"w{args.wbits}"])
S = bb.sched
OPTS = args.options.split(",")
ms = json.load(open(os.path.join(ROOT, "tables", f"{args.backbone}_modelstat.json")))
stat = ModelStat([LayerStat(**{k: l[k] for k in ("name", "macs", "act_in", "params", "quantized")}) for l in ms["layers"]],
                 ms.get("other_flops", 0.0), ms.get("other_bytes", 0.0))
oc = option_costs(stat, [("fp16" if o == "fp" else o) for o in OPTS], args.wbits, args.device, resolution=args.resolution)
COST = {o: oc["fp16" if o == "fp" else o]["int"] for o in OPTS}
BUD = [int(b) for b in args.budgets.split(",")]
BMAX = max(BUD)
print("option costs (units):", COST, " rel:", {o: round(oc["fp16" if o == "fp" else o]["rel"], 3) for o in OPTS}, flush=True)

grid = make_grid(S, args.G)
N = len(grid)
fine = make_grid(S, (args.G - 1) * args.fine + 1)
assert np.allclose(fine[:-1][::args.fine], grid[:-1]) and fine[-1] == grid[-1]
a = lambda t: float(S.alpha(t))
sg = lambda t: float(S.sigma(t))
T_CLEAN = float(grid[-1])


def pred(x, t, cond, o):
    return to_pred(bb.f(x, t, cond, o).float(), x.float(), t, S, bb.param)


def jump(p, s):
    return p.x0 if sg(s) == 0.0 else a(s) * p.x0 + sg(s) * p.eps


def dist(x, ref):
    return ((x - ref) ** 2).flatten(1).mean(1)


@torch.no_grad()
def teacher(xT, cond):
    x, out = xT.clone(), [xT.clone()]
    for n in range(len(fine) - 1):
        x = jump(pred(x, fine[n], cond, "fp"), fine[n + 1])
        if (n + 1) % args.fine == 0 or n + 1 == len(fine) - 1:
            out.append(x.clone())
    return torch.stack(out)


@torch.no_grad()
def rollout(xT, cond, ts, opts):
    x = xT.clone()
    for k in range(len(ts) - 1):
        x = jump(pred(x, ts[k], cond, opts[k]), ts[k + 1])
    return x


@torch.no_grad()
def dp(opts, xT, cond, X):
    """Returns plans {B: (schedule_t, options_per_step, cost)} for every budget in BUD."""
    best = {(0, 0): (0.0, xT.clone())}           # (node, spent) -> (dist, state)
    back = {}                                     # (node, spent) -> (prev node, prev spent, option)
    n_eval = 0
    for i in range(N - 1):
        cand = sorted((b, d) for (j, b), (d, _) in best.items() if j == i)
        front, run_min = [], float("inf")
        for b, d in cand:
            if d < run_min:
                front.append(b); run_min = d
        for b in front:
            x = best[(i, b)][1]
            for o in opts:
                nb = b + COST[o]
                if nb > BMAX:
                    continue
                p = pred(x, grid[i], cond, o); n_eval += 1
                for j in range(i + 1, N):
                    y = jump(p, grid[j])
                    d = float(dist(y, X[j]).mean())
                    if (j, nb) not in best or d < best[(j, nb)][0]:
                        best[(j, nb)] = (d, y if j < N - 1 else None)
                        back[(j, nb)] = (i, b, o)
        for key in [k for k in best if k[0] == i and k != (0, 0)]:   # free node-i states once expanded
            best[key] = (best[key][0], None)
    plans = {}
    for B in BUD:
        ends = [(best[(N - 1, b)][0], b) for b in range(B + 1) if (N - 1, b) in best]
        if not ends:
            continue
        d, b = min(ends)
        nodes, os_, key = [N - 1], [], (N - 1, b)
        while key in back:
            i, pb, o = back[key]
            nodes.append(i); os_.append(o); key = (i, pb)
        nodes, os_ = nodes[::-1], os_[::-1]
        plans[B] = ([float(grid[n]) for n in nodes], os_, b, d)
    return plans, n_eval


def lin_t(K):
    T = float(S.t_max)
    return [T * (1 - k / K) for k in range(K)] + [T_CLEAN]


t0 = time.time()
sel = pool("search", args.P)
cond = bb.encode([p[1] for p in sel]); xT = initial_noise(bb, [p[0] for p in sel])
X = teacher(xT, cond)
print(f"teacher {time.time() - t0:.0f}s", flush=True)

methods = {}   # name -> {B: (ts, opts)}
plans, ne = dp(OPTS, xT, cond, X)
methods["joint"] = {B: (p[0], p[1]) for B, p in plans.items()}
print(f"joint DP: {ne} evaluations, {time.time() - t0:.0f}s", flush=True)
for B, p in plans.items():
    print(f"  B={B} cost={p[2]} search-L2={p[3]:.5f}  t={[round(t) for t in p[0]]}\n        opts={p[1]}", flush=True)
for o in OPTS:
    pl, ne = dp([o], xT, cond, X)
    methods[f"dpT_{o}"] = {B: (p[0], p[1]) for B, p in pl.items()}
    print(f"time-only DP {o}: {ne} evaluations, {time.time() - t0:.0f}s", flush=True)
for B in BUD:
    for o in OPTS:
        K = B // COST[o]
        methods.setdefault(f"lin_{o}", {})[B] = (lin_t(K), [o] * K)
    # FP-first-m heuristic, m tuned on the search prompts by terminal trajectory L2
    best_m = None
    for m in range(0, B // COST["fp"] + 1):
        K = m + (B - m * COST["fp"]) // COST["mxfp4"]
        ts, os_ = lin_t(K), ["fp"] * m + ["mxfp4"] * (K - m)
        d = float(dist(rollout(xT, cond, ts, os_), X[-1]).mean())
        if best_m is None or d < best_m[0]:
            best_m = (d, m, ts, os_)
    methods.setdefault("linfp", {})[B] = (best_m[2], best_m[3])
    print(f"  B={B}: FP-first heuristic best m={best_m[1]} (K={len(best_m[3])})", flush=True)

# held-out trajectory L2 and allocation files
val = pool("validate", args.V)
vc = bb.encode([p[1] for p in val]); vx = initial_noise(bb, [p[0] for p in val])
VX = teacher(vx, vc)[-1]
rep = dict(costs=COST, options=OPTS, budgets=BUD, G=args.G, P=args.P, V=args.V, heldout={}, plans={})
pref = f"{args.backbone}_w{args.wbits}_jdp{args.tag}"
for name, per_b in methods.items():
    for B, (ts, os_) in per_b.items():
        h = dist(rollout(vx, vc, ts, os_), VX).cpu().tolist()
        cost = sum(COST[o] for o in os_)
        rep["heldout"].setdefault(name, {})[B] = dict(mean=float(np.mean(h)), per_prompt=h, cost=cost, K=len(os_))
        rep["plans"].setdefault(name, {})[B] = dict(schedule_t=ts, options_per_step=os_)
        json.dump(dict(schedule_t=ts, options_per_step=os_, options_per_bucket=[os_[0]] * bb.num_buckets, solver="ddim",
                       budget=B, cost=cost, method=f"jdp_{name}"),
                  open(os.path.join(ROOT, "allocations", f"{pref}_{name}_B{B}.json"), "w"), indent=1)
for B in BUD:
    print(f"B={B} held-out L2: " + "  ".join(f"{n} {rep['heldout'][n][B]['mean']:.4f}" for n in rep["heldout"] if B in rep["heldout"][n]), flush=True)
json.dump(rep, open(os.path.join(ROOT, "results", f"joint_dp_{args.backbone}_w{args.wbits}{args.tag}.json"), "w"), indent=1)
print(f"done {time.time() - t0:.0f}s")
