"""Option 1: trajectory-matching schedules (OSS-style DP) for an approximate denoiser.

Teacher: the FP model with a dense DDIM trajectory (`--fine` substeps per grid interval), recorded at the G+1 grid
nodes (uniform in log-SNR, clean terminal last). Student: the model under `--option` (fp, chameleon_a8, mxfp6, ...)
taking DDIM jumps between grid nodes. For k = 1..Kmax and every node j, keep the student state reached at j in
exactly k steps that is closest to the teacher state x*_j (squared latent L2, mean over prompts), as in Optimal
Stepsize for Diffusion Sampling (OSS). One student evaluation at each (k-1, i) serves every jump i -> j, so the
cost is about Kmax * G evaluations per prompt. The K-step schedule is the back-pointer path ending at the clean node.

The cost targets sample fidelity to the exact model (a PSNR-type cost), not the ELBO, so the schedule of an
approximate denoiser is chosen for what the approximation actually does to the samples.

Outputs (for every K in --emit):
  allocations/<backbone>_chameleon_w<b>_ddim_oss_m<option>_<O>_K<K>.json   for O in --apply (the schedule chosen
      with this student, applied to option O; same format as allocate.py, so generate.py --alloc/--fp-same use it)
  results/oss_dp_<backbone>_w<b>_<option>.json  per-k terminal costs, schedules, and held-out rollouts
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
from bos.eval.prompts import pool  # noqa: E402
from bos.eval.sampling import initial_noise  # noqa: E402
from bos.models import ChameleonBackbone  # noqa: E402
from bos.solvers import make_grid, to_pred  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="pixart_alpha")
ap.add_argument("--wbits", type=int, default=8)
ap.add_argument("--option", default="fp", help="student option")
ap.add_argument("--apply", default=None, help="options the schedule is written for (default: the student option; "
                                              "for fp: chameleon_a8,mxfp6)")
ap.add_argument("--G", type=int, default=32)
ap.add_argument("--fine", type=int, default=6, help="teacher substeps per grid interval")
ap.add_argument("--Kmax", type=int, default=20)
ap.add_argument("--emit", default="10,20")
ap.add_argument("--P", type=int, default=12, help="selection prompts (search pool)")
ap.add_argument("--V", type=int, default=12, help="held-out prompts for rollouts (validate pool)")
ap.add_argument("--tag", default="")
ap.add_argument("--conf", action="store_true", help="also write the confirmation-run allocations "
                                                    "<bb>_w<b>_conf_{dp,uni,lin}_<O>_K<K>.json")
args = ap.parse_args()

M = yaml.safe_load(open(os.path.join(ROOT, "configs", "paths.yaml")))
bb = ChameleonBackbone(args.backbone, args.wbits, M["CHAMELEON_ARTIFACTS"][args.backbone][f"w{args.wbits}"])
S = bb.sched
grid = make_grid(S, args.G)                     # (G+1,), t decreasing, grid[G] = clean
N = len(grid)
fine = make_grid(S, (args.G - 1) * args.fine + 1)
assert np.allclose(fine[:-1][::args.fine], grid[:-1]) and fine[-1] == grid[-1], "teacher grid must contain the coarse grid"
a = lambda t: float(S.alpha(t))
sg = lambda t: float(S.sigma(t))


def pred(x, t, cond, option):
    return to_pred(bb.f(x, t, cond, option).float(), x.float(), t, S, bb.param)


def jump(p, s):
    """DDIM state at s from a prediction made at t (clean node: x0)."""
    if sg(s) == 0.0:
        return p.x0
    return a(s) * p.x0 + sg(s) * p.eps


@torch.no_grad()
def teacher(xT, cond):
    x, out = xT.clone(), [xT.clone()]
    for n in range(len(fine) - 1):
        x = jump(pred(x, fine[n], cond, "fp"), fine[n + 1])
        if (n + 1) % args.fine == 0 or n + 1 == len(fine) - 1:   # grid nodes, and the clean terminal
            out.append(x.clone())
    return torch.stack(out)                      # (N, P, ...)


@torch.no_grad()
def rollout(xT, cond, nodes, option):
    x = xT.clone()
    for i, j in zip(nodes[:-1], nodes[1:]):
        x = jump(pred(x, grid[i], cond, option), grid[j])
    return x


def dist(x, ref):                                # per-prompt squared latent L2, mean over elements
    return ((x - ref) ** 2).flatten(1).mean(1)


t0 = time.time()
sel = pool("search", args.P)
cond = bb.encode([p[1] for p in sel])
xT = initial_noise(bb, [p[0] for p in sel])
X = teacher(xT, cond)
print(f"teacher {time.time() - t0:.0f}s", flush=True)

# ---------------------------------------------------------------- DP over (k, j)
INF = float("inf")
cost = np.full((args.Kmax + 1, N), INF); cost[0, 0] = 0.0
back = np.full((args.Kmax + 1, N), -1, dtype=int)
state = {0: xT.clone()}                          # node -> student state reached in k-1 steps
for k in range(1, args.Kmax + 1):
    best_c = torch.full((N,), INF, device="cuda"); best_s = {}; best_i = np.full(N, -1)
    for i in sorted(state):
        if i >= N - 1:
            continue
        p = pred(state[i], grid[i], cond, args.option)
        for j in range(i + 1, N):
            y = jump(p, grid[j])
            c = dist(y, X[j]).mean()
            if c < best_c[j]:
                best_c[j], best_s[j], best_i[j] = c, y, i
    cost[k] = best_c.cpu().numpy(); back[k] = best_i
    state = {j: s for j, s in best_s.items() if j < N - 1}
    print(f"k={k:2d}  terminal cost {cost[k, N - 1]:.5f}  ({time.time() - t0:.0f}s)", flush=True)


def path(K):
    nodes = [N - 1]
    for k in range(K, 0, -1):
        nodes.append(int(back[k, nodes[-1]]))
    return nodes[::-1]


# ---------------------------------------------------------------- outputs
emit = [int(k) for k in args.emit.split(",")]
apply = args.apply.split(",") if args.apply else (["chameleon_a8", "mxfp6"] if args.option == "fp" else [args.option])
prefix = f"{args.backbone}_chameleon_w{args.wbits}_ddim_oss{args.tag}_m{args.option}"
for K in emit:
    nodes = path(K)
    for O in apply:
        A = dict(schedule_t=[float(grid[n]) for n in nodes], nodes=nodes, options_per_bucket=[O] * bb.num_buckets,
                 solver="ddim", budget=None, method="oss_dp", student=args.option, G=args.G, fine=args.fine,
                 P=args.P, cost=float(cost[K, N - 1]))
        json.dump(A, open(os.path.join(ROOT, "allocations", f"{prefix}_{O}_K{K}.json"), "w"), indent=1)
        if args.conf:   # confirmation run: DP vs uniform log-SNR vs linear-in-t (DDIM default) for option O
            T = float(S.t_max)
            sch = dict(dp=A["schedule_t"], uni=[float(t) for t in make_grid(S, K)],
                       lin=[T * (1 - k / K) for k in range(K)] + [float(grid[-1])])
            for name, st in sch.items():
                json.dump(dict(schedule_t=st, options_per_bucket=[O] * bb.num_buckets, solver="ddim", budget=None,
                               method=f"conf_{name}", student=args.option),
                          open(os.path.join(ROOT, "allocations", f"{args.backbone}_w{args.wbits}_conf_{name}_{O}_K{K}.json"), "w"),
                          indent=1)

# held-out rollouts: this student on its own schedule vs the uniform log-SNR grid, at each emitted K
val = pool("validate", args.V)
vc = bb.encode([p[1] for p in val]); vx = initial_noise(bb, [p[0] for p in val])
VX = teacher(vx, vc)[-1]
rep = dict(option=args.option, G=args.G, fine=args.fine, P=args.P, V=args.V, grid_t=grid.tolist(),
           terminal_cost=cost[:, N - 1].tolist(), schedules={}, heldout={})
for K in emit:
    own = path(K)
    uni = sorted(set(np.round(np.linspace(0, N - 2, K)).astype(int).tolist())) + [N - 1]
    rep["schedules"][K] = dict(own=own, uniform=uni)
    rep["heldout"][K] = {n: dist(rollout(vx, vc, p, args.option), VX).cpu().tolist() for n, p in (("own", own), ("uniform", uni))}
    h = rep["heldout"][K]
    print(f"K={K}  own {[round(float(grid[n])) for n in own]}\n      held-out L2 own {np.mean(h['own']):.5f}  "
          f"uniform {np.mean(h['uniform']):.5f}", flush=True)
json.dump(rep, open(os.path.join(ROOT, "results", f"oss_dp_{args.backbone}_w{args.wbits}_{args.option}{args.tag}.json"), "w"), indent=1)
print(f"done {time.time() - t0:.0f}s")
