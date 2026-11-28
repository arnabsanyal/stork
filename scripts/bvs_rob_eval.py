"""Robustness evaluation (pre-registered 2026-11-23 22:43 CST).

Cases: (backbone, W, option, B) vs the FP16 arm at the same B. dKID = KID(o) - KID(FP16), paired bootstrap.
  H4: mxfp8 beats FP16 at B40 (PixArt/SDXL x W4/W8).
  H5: int8s does not beat FP16 on PixArt; beats FP16 on SDXL (B40, W4/W8).
  H6: B28, W4: A8 wins; MXFP4 loses; MXFP6 loses on PixArt, wins on SDXL.
  B60: exploratory.
A hypothesis holds iff every decisive case has the predicted sign and no case is decisive against it.
usage: python scripts/bvs_rob_eval.py feats|report [--gen ROOT]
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

BBS = ["pixart_alpha", "sdxl"]
# predicted "o wins" (True), "o does not win" (False), or None (exploratory)
CASES = []
MODE = os.environ.get("EVAL_MODE", "rob")
for bb in (BBS if MODE == "rob" else []):
    for w in (4, 8):
        CASES.append((bb, w, "mxfp8", 40, "H4", True))
        CASES.append((bb, w, "int8s", 40, "H5", bb == "sdxl"))
    for B, h in ((28, "H6"), (60, "B60")):
        CASES.append((bb, 4, "chameleon_a8", B, h, True if h == "H6" else None))
        CASES.append((bb, 4, "mxfp4", B, h, False if h == "H6" else None))
        CASES.append((bb, 4, "mxfp6", B, h, (bb == "sdxl") if h == "H6" else None))
if MODE == "dpm":   # H7: DDIM signs hold under DPM-Solver++(2M)
    for bb in BBS:
        CASES.append((bb, 4, "dpm_chameleon_a8", 40, "H7", True))
        CASES.append((bb, 4, "dpm_mxfp4", 40, "H7", False))
if MODE == "diag":  # confound diagnostic: contrasts vs FP16 K=6, plus 8-bit vs FP16 at equal K=10 (exploratory)
    CASES += [("pixart_alpha", 4, "diag_fp_K10", 40, "D", None), ("pixart_alpha", 4, "diag_a16_K10", 40, "D", None),
              ("pixart_alpha", 4, "chameleon_a8", 40, "D", None), ("pixart_alpha", 4, "int8s", 40, "D", None),
              ("pixart_alpha", 4, "mxfp8", 40, "D", None)]
REUSE = {"pixart_alpha_w4_bvs_fp_B40": "pixart_alpha_w4_jdp_lin_fp_B40",
         "pixart_alpha_w4_bvs_fp_B60": "pixart_alpha_w4_jdp_lin_fp_B60",
         "pixart_alpha_w4_bvs_mxfp6_B28": "pixart_alpha_w4_jdp_lin_mxfp6_B28",
         "pixart_alpha_w4_bvs_mxfp6_B60": "pixart_alpha_w4_jdp_lin_mxfp6_B60"}


def arm(bb, w, o, B):
    if o.startswith("diag_"):
        return f"{bb}_w4_{o}"
    if o.startswith("dpm_"):
        return f"{bb}_w4_{o}_B{B}"
    if o == "fp":
        w = 4
        if MODE == "dpm":
            return f"{bb}_w4_dpm_fp_B{B}"
    n = f"{bb}_w{w}_bvs_{o}_B{B}"
    return REUSE.get(n, n)


def stage_feats(a):
    done = set()
    for bb, w, o, B, *_ in CASES:
        for v in (arm(bb, w, "fp", B), arm(bb, w, o, B)):
            if v not in done and Q.seeds_of(v):
                C.feats(v, None)
                done.add(v)


def stage_report(a):
    R = Q.RefStats()
    gen = torch.Generator(device="cuda").manual_seed(0)
    rep = []
    for bb, w, o, B, h, pred in CASES:
        names = {"o": arm(bb, w, o, B), "fp": arm(bb, w, "fp", B)}
        D = {k: C.load(v) for k, v in names.items()}
        if any(v is None for v in D.values()):
            print(f"{bb} W{w} {o} B{B}: missing {[names[k] for k, v in D.items() if v is None]}")
            continue
        common = sorted(set(D["o"]["seeds"].tolist()) & set(D["fp"]["seeds"].tolist()))
        X = {}
        for k in D:
            pos = {s: i for i, s in enumerate(D[k]["seeds"].tolist())}
            X[k] = torch.from_numpy(D[k]["incep"][np.array([pos[s] for s in common])]).cuda().double()
        kc = {k: Q.KidCache(X[k], R) for k in D}
        n = len(common)
        one = torch.ones(n, device="cuda", dtype=torch.float64)
        boots = [torch.bincount(torch.randint(0, n, (n,), generator=gen, device="cuda"), minlength=n).double()
                 for _ in range(a.boot)]
        kid = {k: kc[k].kid(one) * 1e3 for k in D}
        diff = [(kc["o"].kid(c) - kc["fp"].kid(c)) * 1e3 for c in boots]
        d = dict(v=kid["o"] - kid["fp"], lo=float(np.percentile(diff, 2.5)), hi=float(np.percentile(diff, 97.5)))
        sign = "o" if d["hi"] < 0 else ("fp" if d["lo"] > 0 else None)
        ok = None if pred is None else (sign is None or (sign == "o") == pred)
        rep.append(dict(backbone=bb, wbits=w, option=o, B=B, hyp=h, predict_o_wins=pred, n=n, arms=names, KID=kid,
                        dKID=d, decisive_winner=sign, consistent=ok))
        print(f"{h:4s} {bb:12s} W{w} B{B} {o:12s} KID o {kid['o']:7.2f} fp {kid['fp']:6.2f}  dKID {d['v']:+7.2f} "
              f"[{d['lo']:+.2f}, {d['hi']:+.2f}] {sign or '-':2s}  pred {'-' if pred is None else ('o' if pred else 'FP')}"
              f"  {'' if ok is None else ('ok' if ok else 'AGAINST')}", flush=True)
    summ = {}
    for h in {"rob": ("H4", "H5", "H6"), "dpm": ("H7",), "diag": ()}[MODE]:
        rs = [r for r in rep if r["hyp"] == h]
        summ[h] = dict(cases=len(rs), decisive=sum(r["decisive_winner"] is not None for r in rs),
                       holds=bool(rs) and all(r["consistent"] for r in rs))
        print(f"{h}: {summ[h]['decisive']}/{len(rs)} decisive -> {'HOLDS' if summ[h]['holds'] else 'FAILS'}")
    json.dump(dict(cases=rep, summary=summ), open(os.path.join(ROOT, "results", f"bvs_report_{MODE}.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["feats", "report"])
    ap.add_argument("--gen", default="data/gen")
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    Q.GEN = a.gen
    {"feats": stage_feats, "report": stage_report}[a.stage](a)
