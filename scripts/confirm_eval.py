"""Confirmation run for option 1 (pre-registered, 2026-11-21).

Per (backbone, K, option O) six arms on fresh eval prompts (offsets 500-999):
    {S}q = O on schedule S,  {S}f = FP on schedule S,  S in dp (trajectory-matching DP chosen with the FP model),
    uni (uniform log-SNR), lin (linear in t, the DDIM default; dense at high noise)
Arm names: <bb>_w8_conf_<S>_<O>_K<K> and fpsame_<bb>_w8_conf_<S>_mxfp6_K<K> (written by oss_dp.py --conf).
Contrasts (paired bootstrap over prompts, all six arms resampled jointly):
    gap_S = Sq - Sf;  gapdiff_dp_uni = gap_dp - gap_uni;  gapdiff_dp_lin = gap_dp - gap_lin
    q_dp_uni = dpq - uniq;  q_dp_lin = dpq - linq;  f_dp_uni = dpf - unif;  f_lin_uni = linf - unif
  stages: feats (all arms with images), report -> results/confirm_report.json
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import chi_eval as C  # noqa: E402
import q1_eval as Q  # noqa: E402

SCHED = ("dp", "uni", "lin")
CELLS = list(itertools.product(("pixart_alpha", "sdxl"), (10, 16), ("mxfp6", "mxfp4")))


def arms(bb, K, O):
    d = {f"{S}q": f"{bb}_w8_conf_{S}_{O}_K{K}" for S in SCHED}
    d.update({f"{S}f": f"fpsame_{bb}_w8_conf_{S}_mxfp6_K{K}" for S in SCHED})
    return d


def stage_feats(_):
    done = set()
    for bb, K, O in CELLS:
        A = arms(bb, K, O)
        for S in SCHED:     # FP arms first (they are the LPIPS pairs)
            for k, pair in ((f"{S}f", None), (f"{S}q", A[f"{S}f"])):
                if A[k] not in done and Q.seeds_of(A[k]):
                    C.feats(A[k], pair)
                    done.add(A[k])


def stage_report(args):
    R = Q.RefStats()
    gen = torch.Generator(device="cuda").manual_seed(0)
    con = {f"gap_{S}": [(f"{S}q", 1), (f"{S}f", -1)] for S in SCHED}
    con.update(gapdiff_dp_uni=[("dpq", 1), ("dpf", -1), ("uniq", -1), ("unif", 1)],
               gapdiff_dp_lin=[("dpq", 1), ("dpf", -1), ("linq", -1), ("linf", 1)],
               q_dp_uni=[("dpq", 1), ("uniq", -1)], q_dp_lin=[("dpq", 1), ("linq", -1)],
               f_dp_uni=[("dpf", 1), ("unif", -1)], f_lin_uni=[("linf", 1), ("unif", -1)])
    rep = []
    for bb, K, O in CELLS:
        names = arms(bb, K, O)
        D = {k: C.load(v) for k, v in names.items()}
        if any(v is None for v in D.values()):
            print(f"{bb} K={K} {O}: missing {[k for k, v in D.items() if v is None]}")
            continue
        common = sorted(set.intersection(*[set(D[k]["seeds"].tolist()) for k in D]))
        if len(common) < args.min_n:
            print(f"{bb} K={K} {O}: only {len(common)} common seeds")
            continue
        X, S = {}, {}
        for k in D:
            pos = {s: i for i, s in enumerate(D[k]["seeds"].tolist())}
            ix = np.array([pos[s] for s in common])
            X[k] = torch.from_numpy(D[k]["incep"][ix]).cuda().double()
            S[k] = {m: torch.from_numpy(D[k][m][ix]).cuda().double() for m in ("clip", "pick", "lpips_fp")}
        kc = {k: Q.KidCache(X[k], R) for k in D}
        fn = {"FID": lambda k, c: Q.fid_w(X[k], c, R), "KID": lambda k, c: kc[k].kid(c) * 1e3,
              "CLIP": lambda k, c: float((c * S[k]["clip"]).sum() / c.sum()),
              "Pick": lambda k, c: float((c * S[k]["pick"]).sum() / c.sum())}
        n = len(common)
        one = torch.ones(n, device="cuda", dtype=torch.float64)
        boots = [torch.bincount(torch.randint(0, n, (n,), generator=gen, device="cuda"), minlength=n).double()
                 for _ in range(args.boot)]
        row = dict(backbone=bb, K=K, option=O, n=n, arms=names, metrics={}, contrasts={}, lpips={})
        for m, f in fn.items():
            per = {k: [f(k, c) for c in boots] for k in D}
            row["metrics"][m] = {k: dict(v=f(k, one), lo=float(np.percentile(per[k], 2.5)),
                                         hi=float(np.percentile(per[k], 97.5))) for k in D}
            for cname, terms in con.items():
                pt = sum(s * row["metrics"][m][k]["v"] for k, s in terms)
                bv = [sum(s * per[k][i] for k, s in terms) for i in range(len(boots))]
                row["contrasts"].setdefault(cname, {})[m] = dict(v=pt, lo=float(np.percentile(bv, 2.5)),
                                                                  hi=float(np.percentile(bv, 97.5)))
        for Sn in SCHED:
            lp = S[f"{Sn}q"]["lpips_fp"].cpu().numpy()
            lp = lp[np.isfinite(lp)]
            row["lpips"][Sn] = dict(mean=float(lp.mean()) if len(lp) else None, n=int(len(lp)))
        rep.append(row)
        kid, c = row["metrics"]["KID"], row["contrasts"]
        f = lambda x: f"{x['v']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"
        print(f"{bb} K={K} {O} n={n}  KID q: dp {kid['dpq']['v']:.2f} uni {kid['uniq']['v']:.2f} lin {kid['linq']['v']:.2f}"
              f" | fp: dp {kid['dpf']['v']:.2f} uni {kid['unif']['v']:.2f} lin {kid['linf']['v']:.2f}\n"
              f"   gapdiff_dp_uni {f(c['gapdiff_dp_uni']['KID'])}  gapdiff_dp_lin {f(c['gapdiff_dp_lin']['KID'])}"
              f"  q_dp_lin {f(c['q_dp_lin']['KID'])}  q_dp_uni {f(c['q_dp_uni']['KID'])}", flush=True)
    json.dump(rep, open(os.path.join(ROOT, "results", "confirm_report.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["feats", "report"])
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--min-n", type=int, default=50)
    a = ap.parse_args()
    stage_feats(a) if a.stage == "feats" else stage_report(a)
