"""Option A step 2 evaluation: bits vs steps at budget B=40 (pre-registered).

Per case (backbone, W, option o): contrast dKID = KID(o, lin K_o) - KID(FP16, lin K_fp) on the shared eval prompts
1000-1499 (paired bootstrap over prompts, both arms resampled jointly). FP16 does not depend on W, so one FP arm per
backbone serves both W. Decisive case = 95% CI of dKID excludes 0. Prediction P4 (results/predict_bvs*.json):
o wins iff dKID < 0. Success iff >= 6 decisive cases and >= 80% of decisive cases have the predicted sign.
  sets: orig = PixArt/SDXL (12 cases; P1/P2 already killed, P4 post hoc), sd = sd15/sd21b/ds8/rv51 (24 cases, P4 frozen
  before generation).
  stages: feats, report -> results/bvs_report_<set>.json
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

OPTS = ["chameleon_a8", "mxfp6", "mxfp4"]
SETS = {"orig": (["pixart_alpha", "sdxl"], "predict_bvs.json"),
        "sd": (["sd15", "sd21b", "ds8", "rv51"], "predict_bvs_newbb.json")}
FP_ARM = {"pixart_alpha": "pixart_alpha_w4_jdp_lin_fp_B40"}          # same arm: FP16 lin-t K=6, B=40


def arm(bb, w, o):
    if o == "fp":
        return FP_ARM.get(bb, f"{bb}_w4_bvs_fp_B40")
    if bb in ("pixart_alpha", "sdxl") and w == 4 and o == "mxfp6":
        return f"{bb}_w4_jdp_lin_mxfp6_B40"
    return f"{bb}_w{w}_bvs_{o}_B40"


def cases(s):
    return [(bb, w, o) for bb in SETS[s][0] for w in (4, 8) for o in OPTS]


def stage_feats(a):
    done = set()
    for bb, w, o in cases(a.set):
        for v in (arm(bb, w, "fp"), arm(bb, w, o)):
            if v not in done and Q.seeds_of(v):
                C.feats(v, None)
                done.add(v)


def stage_report(a):
    pred = {(r["backbone"], r["wbits"], r["option"]): r for r in json.load(open(os.path.join(ROOT, "results", SETS[a.set][1])))}
    R = Q.RefStats()
    gen = torch.Generator(device="cuda").manual_seed(0)
    rep = []
    for bb, w, o in cases(a.set):
        names = {"o": arm(bb, w, o), "fp": arm(bb, w, "fp")}
        D = {k: C.load(v) for k, v in names.items()}
        if any(v is None for v in D.values()):
            print(f"{bb} W{w} {o}: missing {[names[k] for k, v in D.items() if v is None]}")
            continue
        common = sorted(set(D["o"]["seeds"].tolist()) & set(D["fp"]["seeds"].tolist()))
        if len(common) < a.min_n:
            print(f"{bb} W{w} {o}: only {len(common)} common seeds")
            continue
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
        decisive = d["lo"] > 0 or d["hi"] < 0
        p = pred[(bb, w, o)]
        row = dict(backbone=bb, wbits=w, option=o, n=n, arms=names, KID=kid, dKID=d, decisive=decisive,
                   observed_o_wins=bool(d["v"] < 0), K=p["K"], K_fp=p["K_fp"],
                   predictions={k: p[k]["predict_o_wins"] for k in ("P1", "P2", "P4") if k in p})
        row["correct"] = {k: (v == row["observed_o_wins"]) for k, v in row["predictions"].items()}
        rep.append(row)
        print(f"{bb:12s} W{w} {o:12s} K={p['K']:2d}/{p['K_fp']}  KID o {kid['o']:6.2f} fp {kid['fp']:6.2f}  "
              f"dKID {d['v']:+6.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] {'DEC' if decisive else '   '}  "
              f"obs {'o ' if row['observed_o_wins'] else 'FP'}  P4 {'o ' if row['predictions']['P4'] else 'FP'} "
              f"{'ok' if row['correct']['P4'] else 'WRONG'}", flush=True)
    dec = [r for r in rep if r["decisive"]]
    summ = {}
    for k in ("P1", "P2", "P4"):
        ok = sum(r["correct"][k] for r in dec if k in r["correct"])
        summ[k] = dict(decisive=len(dec), correct=ok, success=bool(len(dec) >= 6 and ok >= 0.8 * len(dec)))
        print(f"{k}: {ok}/{len(dec)} decisive cases correct -> {'SUCCESS' if summ[k]['success'] else 'FAIL'}")
    json.dump(dict(cases=rep, summary=summ), open(os.path.join(ROOT, "results", f"bvs_report_{a.set}.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["feats", "report"])
    ap.add_argument("--set", choices=list(SETS), default="orig")
    ap.add_argument("--gen", default="data/gen", help="image root (read in place)")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--min-n", type=int, default=50)
    a = ap.parse_args()
    Q.GEN = a.gen
    {"feats": stage_feats, "report": stage_report}[a.stage](a)
