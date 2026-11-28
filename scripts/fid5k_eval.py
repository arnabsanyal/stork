"""FID-5k evaluation (H8, pre-registered 2026-11-24 ~14:00 CST).

Arms: PixArt-alpha / SDXL, W4, B=40: FP16 (K6), A8 (K10), MXFP6 (K10), MXFP4 (K13); prompts 1000-5999.
Contrasts (6): option - FP16 per backbone, on the common seeds of the pair, with a paired prompt bootstrap
(same resample for both arms). FID and KID x1e3 vs COCO val2014 (the same reference as every other KID here).
H8 as registered: "FID gives the same winner as KID in all 6 option-vs-FP16 contrasts". Scored on the point
estimates (winner = sign of the difference); decisiveness (95% CI excludes 0) is reported alongside.
usage: python scripts/fid5k_eval.py feats <arm>...   |   python scripts/fid5k_eval.py report [--boot 200]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import chi_eval as C  # noqa: E402
import q1_eval as Q  # noqa: E402

ARMS = {"pixart_alpha": {"fp": "pixart_alpha_w4_jdp_lin_fp_B40", "chameleon_a8": "pixart_alpha_w4_bvs_chameleon_a8_B40",
                         "mxfp6": "pixart_alpha_w4_jdp_lin_mxfp6_B40", "mxfp4": "pixart_alpha_w4_bvs_mxfp4_B40"},
        "sdxl": {"fp": "sdxl_w4_bvs_fp_B40", "chameleon_a8": "sdxl_w4_bvs_chameleon_a8_B40",
                 "mxfp6": "sdxl_w4_jdp_lin_mxfp6_B40", "mxfp4": "sdxl_w4_bvs_mxfp4_B40"}}
LO, HI = 1000, 6000


def stage_feats(a):
    for arm in a.arms:
        C.feats(arm, None)


def stage_report(a):
    R = Q.RefStats()
    gen = torch.Generator(device="cuda").manual_seed(0)
    rep, arms = [], {}
    for bb, opts in ARMS.items():
        D = {o: C.load(v) for o, v in opts.items()}
        for o, v in opts.items():
            s = D[o]["seeds"]
            arms[v] = int(((s >= LO) & (s < HI)).sum())
        for o in ("chameleon_a8", "mxfp6", "mxfp4"):
            common = sorted(set(D[o]["seeds"].tolist()) & set(D["fp"]["seeds"].tolist()))
            common = [s for s in common if LO <= s < HI]
            n = len(common)
            X = {}
            for k in (o, "fp"):
                pos = {s: i for i, s in enumerate(D[k]["seeds"].tolist())}
                X[k] = torch.from_numpy(D[k]["incep"][np.array([pos[s] for s in common])]).cuda().double()
            kc = {k: Q.KidCache(X[k], R) for k in X}
            one = torch.ones(n, device="cuda", dtype=torch.float64)
            fid = {k: Q.fid_w(X[k], one, R) for k in X}
            kid = {k: kc[k].kid(one) * 1e3 for k in X}
            dF, dK = [], []
            for _ in range(a.boot):
                c = torch.bincount(torch.randint(0, n, (n,), generator=gen, device="cuda"), minlength=n).double()
                dF.append(Q.fid_w(X[o], c, R) - Q.fid_w(X["fp"], c, R))
                dK.append((kc[o].kid(c) - kc["fp"].kid(c)) * 1e3)
            del kc
            torch.cuda.empty_cache()

            def summ(v, b):
                lo, hi = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
                return dict(v=v, lo=lo, hi=hi, decisive=bool(hi < 0 or lo > 0), winner="o" if v < 0 else "fp")
            r = dict(backbone=bb, option=o, n=n, arms=dict(o=opts[o], fp=opts["fp"]), FID=fid, KID=kid,
                     dFID=summ(fid[o] - fid["fp"], dF), dKID=summ(kid[o] - kid["fp"], dK))
            r["agree"] = r["dFID"]["winner"] == r["dKID"]["winner"]
            rep.append(r)
            print(f"{bb:12s} {o:12s} n={n} FID o {fid[o]:6.2f} fp {fid['fp']:6.2f} dFID {r['dFID']['v']:+6.2f} "
                  f"[{r['dFID']['lo']:+.2f},{r['dFID']['hi']:+.2f}]  dKID {r['dKID']['v']:+6.2f} "
                  f"[{r['dKID']['lo']:+.2f},{r['dKID']['hi']:+.2f}]  {'agree' if r['agree'] else 'DISAGREE'}",
                  flush=True)
    h8 = all(r["agree"] for r in rep) and len(rep) == 6
    print(f"H8: {sum(r['agree'] for r in rep)}/{len(rep)} same winner -> {'HOLDS' if h8 else 'FAILS'}")
    out = os.path.join(ROOT, "results", "fid5k_report.json")
    json.dump(dict(cases=rep, arm_n=arms, H8=dict(agree=sum(r["agree"] for r in rep), cases=len(rep), holds=h8),
                   boot=a.boot, seeds=[LO, HI]), open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["feats", "report"])
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--gen", default="data/gen")
    ap.add_argument("--feat", default="data/q1_feats")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    Q.GEN, Q.FEAT = a.gen, a.feat
    {"feats": stage_feats, "report": stage_report}[a.stage](a)
