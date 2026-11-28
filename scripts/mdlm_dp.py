"""Masked-diffusion schedules (theory T18) chosen on the 'select' table, scored on the held-out 'eval' table.

Nodes are the grid mask rates beta = 1, (G-1)/G, ..., 1/G and the clean terminal beta = 0. A K-step schedule is a
path from beta = 1 to 0 with K edges, and its likelihood bound is the sum of edge costs
    c(t -> s) = rho(t, s) C(beta_t),   rho = (beta_t - beta_s) / beta_t        (T18 i; prior term = 0)
Per token: bound / L nats, reported in bits/token.

Schedules compared, for each option o and budget K:
  linear   equal number of tokens revealed per step (LLaDA's default)
  dp_fp    exact DP on the FP model's select table      (reusing the FP-optimal schedule)
  dp_own   exact DP on o's own select table             (the approximate denoiser's own schedule)
Report: held-out bound for each, regret_fp = bound(dp_fp) - bound(dp_own), and dp_own - linear, with paired
bootstrap 95% CIs over eval blocks; also T18(iii)'s square-root-law prediction of the own schedule.
  python scripts/mdlm_dp.py --tag llada-8b-base --K 8,16,32,64      (reads tables/mdlm/<tag>_{select,eval}_<opt>.npz)
"""
import argparse
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="llada-8b-base")
ap.add_argument("--K", default="8,16,32,64")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--smooth-deg", type=int, default=6, help="polynomial degree for the per-token CE fit (0 = raw table)")
ap.add_argument("--select", default=None)
ap.add_argument("--eval", default=None)
ap.add_argument("--table-dir", default=None, help="default: tables/mdlm")
args = ap.parse_args()

def load_split(path_or_none, split):
    """Merge per-option files into one dict with keys C/<opt>, n_masked, beta, L (or load a merged npz)."""
    if path_or_none:
        return dict(np.load(path_or_none, allow_pickle=True))
    out = {}
    for f in sorted(glob.glob(os.path.join(args.table_dir or os.path.join(ROOT, "tables", "mdlm"), f"{args.tag}_{split}_*.npz"))):
        z = np.load(f, allow_pickle=True)
        out[f"C/{z['option']}"] = z["C"]
        for k in ("beta", "L", "n_masked"):
            out.setdefault(k, z[k])
    return out


S, E = load_split(args.select, "select"), load_split(args.eval, "eval")
beta_grid = np.asarray(S["beta"], float)            # ascending k/G
L = int(S["L"])
nodes = np.concatenate([beta_grid[::-1], [0.0]])    # beta at node index: 1, ..., 1/G, 0
G = len(beta_grid)
opts = [k[2:] for k in S if k.startswith("C/") and f"C/{k[2:]}" in E]
assert "fp" in opts, "the fp option is needed"


def node_C(C_blocks, n_masked=None):
    """(n, G) per-block C on the ascending grid -> (G,) C at nodes 0..G-1 (descending beta).

    With --smooth-deg > 0, the per-token cross-entropy ce(beta) = sum C / sum n_masked is fit by a weighted
    polynomial in beta and C is rebuilt as beta * L * ce_fit(beta): the true C is smooth, and a DP on the raw
    Monte-Carlo table overfits its noise (T16). The same fit is applied to every option."""
    if args.smooth_deg <= 0 or n_masked is None:
        return C_blocks.mean(0)[::-1]
    nm = n_masked.sum(0).astype(float)
    ce = C_blocks.sum(0) / nm
    coef = np.polynomial.polynomial.polyfit(beta_grid, ce, args.smooth_deg, w=np.sqrt(nm))
    return (beta_grid * L * np.polynomial.polynomial.polyval(beta_grid, coef))[::-1]


def edges(Cn):
    b = nodes
    W = np.full((G + 1, G + 1), np.inf)
    for i in range(G):
        W[i, i + 1:] = (b[i] - b[i + 1:]) / b[i] * Cn[i]
    return W


def dp_K(W, K):
    N = W.shape[0]
    C = np.full(N, np.inf); C[0] = 0.0
    back = np.zeros((K + 1, N), dtype=int)
    for k in range(1, K + 1):
        cand = C[:, None] + W
        back[k] = np.argmin(cand, axis=0)
        C = cand[back[k], np.arange(N)]
    path = [N - 1]
    for k in range(K, 0, -1):
        path.append(int(back[k][path[-1]]))
    return path[::-1]


def linear_path(K):
    return sorted(set(np.round(np.linspace(0, G, K + 1)).astype(int)))


def sqrt_law_path(Cn, K):
    """T18(iii): node quantiles of sqrt(f'), f = C / beta, on the node grid (beta descending)."""
    b = nodes[:-1]
    f = Cn / b
    fp = np.clip(np.gradient(f, np.arange(G)) / np.gradient(b, np.arange(G)), 1e-12, None)  # df/dbeta
    w = np.sqrt(fp)
    F = np.concatenate([[0], np.cumsum(w)]); F /= F[-1]
    return sorted(set(np.round(np.interp(np.linspace(0, 1, K + 1), F, np.arange(G + 1))).astype(int)))


def bound_blocks(C_blocks, path):
    """(n,) per-block bound (nats) of a path, from per-block C on the ascending grid."""
    Cn = C_blocks[:, ::-1]                          # (n, G) at nodes
    tot = np.zeros(C_blocks.shape[0])
    for i, j in zip(path[:-1], path[1:]):
        tot += (nodes[i] - nodes[j]) / nodes[i] * Cn[:, i]
    return tot


rng = np.random.default_rng(0)
n_eval = E[f"C/fp"].shape[0]
boot = rng.integers(0, n_eval, (args.boot, n_eval))
bits = lambda nats: nats / L / np.log(2)
ci = lambda v: [float(np.percentile(v[boot].mean(1), 2.5)), float(np.percentile(v[boot].mean(1), 97.5))]
rep = []
NM = S["n_masked"]
W_fp = edges(node_C(S["C/fp"], NM))
for K in [int(k) for k in args.K.split(",")]:
    p_fp = dp_K(W_fp, K)
    for o in opts:
        Cs = node_C(S[f"C/{o}"], NM)
        p_own = dp_K(edges(Cs), K)
        paths = dict(linear=linear_path(K), dp_fp=p_fp, dp_own=p_own, sqrt_law=sqrt_law_path(Cs, K))
        b = {k: bits(bound_blocks(E[f"C/{o}"], p)) for k, p in paths.items()}
        row = dict(K=K, option=o, n_eval=n_eval,
                   bound={k: float(v.mean()) for k, v in b.items()},
                   regret_fp=dict(v=float((b["dp_fp"] - b["dp_own"]).mean()), ci=ci(b["dp_fp"] - b["dp_own"])),
                   own_vs_linear=dict(v=float((b["dp_own"] - b["linear"]).mean()), ci=ci(b["dp_own"] - b["linear"])),
                   schedules={k: [float(nodes[i]) for i in p] for k, p in paths.items()})
        rep.append(row)
        print(f"K={K:3d} {o:14s} bits/token: linear {row['bound']['linear']:.4f}  dp_fp {row['bound']['dp_fp']:.4f}  "
              f"dp_own {row['bound']['dp_own']:.4f}  sqrt-law {row['bound']['sqrt_law']:.4f}   "
              f"regret_fp {row['regret_fp']['v']:+.4f} [{row['regret_fp']['ci'][0]:+.4f}, {row['regret_fp']['ci'][1]:+.4f}]")
sfx = "" if not args.table_dir else "_" + os.path.basename(os.path.normpath(args.table_dir))
json.dump(rep, open(os.path.join(ROOT, "results", f"mdlm_dp_{args.tag}{sfx}.json"), "w"), indent=1)
