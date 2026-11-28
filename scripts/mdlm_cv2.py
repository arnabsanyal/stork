"""Masked-diffusion schedule-transfer prediction (theory T18 iii) from the LLaDA forward tables, no sampling.

For masked diffusion the edge cost is rho(t, s) C(beta_t) and J(tau) = int f dbeta + 1/2 sum_i Delta_i^2 f'(beta_i) + ...
with f(beta) = C(beta) / beta, i.e. L times the per-token cross-entropy at mask rate beta. The schedule-sensitive
weight is the SLOPE f', so the ratio entering the reuse regret (T17, eq:t17) is the slope ratio

    r_eff(beta) = f'_o(beta) / f'_fp(beta),    mu ~ sqrt(f'_fp) dbeta,    regret = 1 + CV^2_mu(sqrt r_eff),

not the raw ratio C_o / C_fp (a constant added to f changes every schedule's cost by the same amount; a constant
factor rescales f' and leaves the optimal schedule unchanged). The raw-ratio value is printed for comparison only.

f is smoothed exactly as in mdlm_dp.py (weighted polynomial fit of the per-token CE in beta, weights sqrt(n_masked));
use the same --smooth-deg as the DP run (the quick run in mdlm_quick_local.sh used 5). T18(iii) assumes f' > 0;
grid points where f'_fp or f'_o is not positive are excluded from the integrals and their share is reported.
  python scripts/mdlm_cv2.py --table-dir tables/mdlm_quick --smooth-deg 5
Output: results/mdlm_cv2_<tag>[_<table-dir>].json
"""
import argparse
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="llada-8b-base")
ap.add_argument("--split", default="select", help="table split the schedules are chosen on (as in mdlm_dp.py)")
ap.add_argument("--smooth-deg", type=int, default=5, help="polynomial degree of the per-token CE fit (0 = raw table)")
ap.add_argument("--table-dir", default=None, help="default: tables/mdlm")
args = ap.parse_args()

tdir = args.table_dir or os.path.join(ROOT, "tables", "mdlm")
T = {}
for f in sorted(glob.glob(os.path.join(tdir, f"{args.tag}_{args.split}_*.npz"))):
    z = np.load(f, allow_pickle=True)
    T[str(z["option"])] = (np.asarray(z["beta"], float), z["C"].astype(float), z["n_masked"].astype(float))
assert "fp" in T, "the fp option is needed"
beta = T["fp"][0]


def f_of(o):
    """Per-token CE at each mask rate (proportional to f = C / beta), smoothed as in mdlm_dp.node_C."""
    _, C, nm = T[o]
    ce = C.sum(0) / nm.sum(0)
    if args.smooth_deg <= 0:
        return ce
    coef = np.polynomial.polynomial.polyfit(beta, ce, args.smooth_deg, w=np.sqrt(nm.sum(0)))
    return np.polynomial.polynomial.polyval(beta, coef)


def cv2(r, mu):
    mu = mu / np.trapezoid(mu, beta)
    return float(np.trapezoid(mu * r, beta) / np.trapezoid(mu * np.sqrt(r), beta) ** 2 - 1)


f_fp = f_of("fp")
d_fp = np.gradient(f_fp, beta)
rep = []
for o in sorted(k for k in T if k != "fp"):
    f_o = f_of(o)
    d_o = np.gradient(f_o, beta)
    ok = (d_fp > 0) & (d_o > 0)
    mu = np.sqrt(np.clip(d_fp, 0, None)) * ok
    r_eff = np.where(ok, d_o / np.where(ok, d_fp, 1.0), 1.0)
    r_raw = np.where(ok, f_o / f_fp, 1.0)
    row = dict(option=o, cv2=cv2(r_eff, mu), regret=1 + cv2(r_eff, mu), cv2_raw_ratio=cv2(r_raw, mu),
               slope_pos_frac=float(ok.mean()), excluded_beta=[float(b) for b in beta[~ok]],
               smooth_deg=args.smooth_deg, split=args.split)
    rep.append(row)
    print(f"{o:10s} CV^2(sqrt r_eff) = {row['cv2']:.1e}   (raw C-ratio, for comparison only: {row['cv2_raw_ratio']:.1e})"
          f"   f' > 0 on {row['slope_pos_frac']:.0%} of the grid")
sfx = "" if not args.table_dir else "_" + os.path.basename(os.path.normpath(args.table_dir))
json.dump(rep, open(os.path.join(ROOT, "results", f"mdlm_cv2_{args.tag}{sfx}.json"), "w"), indent=1)
