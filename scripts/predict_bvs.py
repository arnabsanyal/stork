"""Option A predictors P1/P2 (pre-registered, 2026-11-23): sampling-free
bits-vs-steps prediction from the forward tables.

For each case (backbone, W, option o) at budget B: J = exact strided weighted ELBO (T1, eps form) of the linear-t
schedule with K steps, J = sum_k 1/2 expm1(2 h_k) * wbar_k * D_eps(t_k), h_k = lam(t_{k+1}) - lam(t_k), lam =
log(alpha/sigma); D_eps interpolated linearly in lam from the 100-point forward grid; the final edge ends at the
smallest forward-grid t. dJ_o = J_o(lin K_o) - J_fp(lin K_fp); predict "o beats FP16" iff dJ_o < 0.
P1: weight one (ELBO). P2: sigmoid(b - 2 lam), b = 2 (Kingma-Gao log-SNR convention).
Also writes the linear-t allocation files for step 2 (allocations/<bb>_w<W>_bvs_<o>_B<B>.json).
Output: results/predict_bvs.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.cost import LayerStat, ModelStat, option_costs  # noqa: E402
from bos.solvers import VPDiscrete  # noqa: E402

B = 40
SCHED = {"pixart_alpha": VPDiscrete.linear(0.0001, 0.02, 1000),        # diffusers config of PixArt-XL-2-1024-MS
         "sdxl": VPDiscrete.scaled_linear(0.00085, 0.012, 1000)}       # SDXL base
for _bb in ("sd15", "sd21b", "ds8", "rv51"):                              # SD1.x/2.x-base (option A, more backbones)
    SCHED[_bb] = VPDiscrete.scaled_linear(0.00085, 0.012, 1000)
BBS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["pixart_alpha", "sdxl"]
OUT = sys.argv[2] if len(sys.argv) > 2 else "predict_bvs.json"
OPTS = ["chameleon_a8", "mxfp6", "mxfp4"]
sp = lambda z: np.logaddexp(0.0, z)


def lin_t(K):
    return [999.0 * (1 - k / K) for k in range(K)]


def J(sched, F, o, ts, weight, b=2.0):
    gt = np.asarray(F["grid_t"], float)
    lam_g = np.asarray(sched.logsnr(gt), float)
    order = np.argsort(lam_g)
    D = np.asarray(F[f"Deps/{o}"], float)
    lam = np.asarray(sched.logsnr(np.array(ts + [gt.min()])), float)
    Dk = np.interp(lam[:-1], lam_g[order], D[order])
    h = np.diff(lam)
    if weight == "one":
        wbar = np.ones_like(h)
    else:
        wbar = (sp(b - 2 * lam[:-1]) - sp(b - 2 * lam[1:])) / (2 * h)
    return float(np.sum(0.5 * np.expm1(2 * h) * wbar * Dk))


def costs(bb, w):
    ms = json.load(open(os.path.join(ROOT, "tables", f"{bb}_modelstat.json")))
    st = ModelStat([LayerStat(**{k: l[k] for k in ("name", "macs", "act_in", "params", "quantized")}) for l in ms["layers"]],
                   ms.get("other_flops", 0.0), ms.get("other_bytes", 0.0))
    oc = option_costs(st, ["fp16"] + OPTS, w, "b200", resolution=4)
    return {("fp" if k == "fp16" else k): v["int"] for k, v in oc.items()}


rep = []
for bb in BBS:
    S = SCHED[bb]
    for w in (4, 8):
        F = np.load(os.path.join(ROOT, "tables", f"{bb}_chameleon_w{w}_forward.npz"))
        C = costs(bb, w)
        Kfp = B // C["fp"]
        for o in OPTS:
            K = B // C[o]
            row = dict(backbone=bb, wbits=w, option=o, K=K, K_fp=Kfp)
            for name, wt in (("P1", "one"), ("P2", "sigmoid")):
                jo, jf = J(S, F, o, lin_t(K), wt), J(S, F, "fp", lin_t(Kfp), wt)
                row[name] = dict(J_o=jo, J_fp=jf, dJ=jo - jf, rel=(jo - jf) / jf, predict_o_wins=bool(jo < jf))
            gt = np.asarray(F["grid_t"], float); i = int(np.argmax(gt))
            r = float(F[f"Deps/{o}"][i] / F["Deps/fp"][i]); sc = C[o] * r / C["fp"]
            row["P4"] = dict(r_tmax=r, t=float(gt[i]), score=sc, predict_o_wins=bool(sc <= 1.0))
            rep.append(row)
            print(f"{bb:12s} W{w} {o:12s} K={K:2d} vs FP K={Kfp}:  P1 dJ/J={row['P1']['rel']:+.3f} "
                  f"({'o' if row['P1']['predict_o_wins'] else 'FP'})   P2 dJ/J={row['P2']['rel']:+.3f} "
                  f"({'o' if row['P2']['predict_o_wins'] else 'FP'})   P4 r={r:.3f} score={sc:.3f} "
                  f"({'o' if row['P4']['predict_o_wins'] else 'FP'})")
            json.dump(dict(schedule_t=lin_t(K) + [-1.0], options_per_step=[o] * K, options_per_bucket=[o] * 10,
                           solver="ddim", budget=B, cost=K * C[o], method=f"bvs_lin_{o}"),
                      open(os.path.join(ROOT, "allocations", f"{bb}_w{w}_bvs_{o}_B{B}.json"), "w"), indent=1)
        json.dump(dict(schedule_t=lin_t(Kfp) + [-1.0], options_per_step=["fp"] * Kfp, options_per_bucket=["fp"] * 10,
                       solver="ddim", budget=B, cost=Kfp * C["fp"], method="bvs_lin_fp"),
                  open(os.path.join(ROOT, "allocations", f"{bb}_w{w}_bvs_fp_B{B}.json"), "w"), indent=1)
json.dump(rep, open(os.path.join(ROOT, "results", OUT), "w"), indent=1)
