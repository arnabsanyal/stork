"""Joint time x precision DP evaluation (pre-registered, 2026-11-22).

Cells (backbone, budget B) with arms chosen before generation: joint, lin_mxfp6, and the two best baselines by
held-out trajectory L2 (results/joint_dp_<bb>_w4.json). Fresh eval prompts 1000-1499 (configs/joint_jobs.txt).
Arm names: <bb>_w4_jdp_<method>_B<B>. Contrasts: joint - baseline (paired bootstrap over prompts, all arms of a
cell resampled jointly). Primary: PixArt B=40, joint must beat every baseline on KID with the 95% CI excluding 0.
  stages: feats (all arms with images), report -> results/joint_report.json
Images are read in place from data/gen.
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

REMOTE = "data/gen"
Q.GEN = REMOTE   # read images in place (the NAS does not allow symlinks)
CELLS = [("pixart_alpha", 40, ["lin_mxfp6", "dpT_fp", "linfp"]),
         ("sdxl", 40, ["lin_mxfp6", "dpT_mxfp6", "dpT_fp"]),
         ("pixart_alpha", 28, ["lin_mxfp6", "dpT_fp", "dpT_mxfp6"]),
         ("pixart_alpha", 60, ["lin_mxfp6", "dpT_fp", "lin_fp"])]
# post-hoc robustness (decided 2026-11-22 after the primary result): PixArt B=40 against every baseline incl. the
# two not selected by held-out L2 (lin_fp, dpT_mxfp6). Reported separately: results/joint_report_robust.json.
ROBUST = [("pixart_alpha", 40, ["lin_mxfp6", "dpT_fp", "linfp", "lin_fp", "dpT_mxfp6"])]


def arms(bb, B, base):
    return {m: f"{bb}_w4_jdp_{m}_B{B}" for m in ["joint"] + base}


def stage_feats(a):
    done = set()
    for bb, B, base in CELLS + ROBUST:
        for v in arms(bb, B, base).values():
            if v not in done and Q.seeds_of(v):
                C.feats(v, None)
                done.add(v)


def stage_report(args):
    R = Q.RefStats()
    gen = torch.Generator(device="cuda").manual_seed(0)
    rep = []
    f = lambda x: f"{x['v']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"
    for bb, B, base in (ROBUST if args.robust else CELLS):
        names = arms(bb, B, base)
        D = {k: C.load(v) for k, v in names.items()}
        if any(v is None for v in D.values()):
            print(f"{bb} B={B}: missing {[k for k, v in D.items() if v is None]}")
            continue
        common = sorted(set.intersection(*[set(D[k]["seeds"].tolist()) for k in D]))
        if len(common) < args.min_n:
            print(f"{bb} B={B}: only {len(common)} common seeds")
            continue
        X, S = {}, {}
        for k in D:
            pos = {s: i for i, s in enumerate(D[k]["seeds"].tolist())}
            ix = np.array([pos[s] for s in common])
            X[k] = torch.from_numpy(D[k]["incep"][ix]).cuda().double()
            S[k] = {m: torch.from_numpy(D[k][m][ix]).cuda().double() for m in ("clip", "pick")}
        kc = {k: Q.KidCache(X[k], R) for k in D}
        fn = {"FID": lambda k, c: Q.fid_w(X[k], c, R), "KID": lambda k, c: kc[k].kid(c) * 1e3,
              "CLIP": lambda k, c: float((c * S[k]["clip"]).sum() / c.sum()),
              "Pick": lambda k, c: float((c * S[k]["pick"]).sum() / c.sum())}
        n = len(common)
        one = torch.ones(n, device="cuda", dtype=torch.float64)
        boots = [torch.bincount(torch.randint(0, n, (n,), generator=gen, device="cuda"), minlength=n).double()
                 for _ in range(args.boot)]
        row = dict(backbone=bb, budget=B, n=n, arms=names, metrics={}, contrasts={})
        for m, fm in fn.items():
            per = {k: [fm(k, c) for c in boots] for k in D}
            row["metrics"][m] = {k: dict(v=fm(k, one), lo=float(np.percentile(per[k], 2.5)),
                                         hi=float(np.percentile(per[k], 97.5))) for k in D}
            for b in base:
                bv = [per["joint"][i] - per[b][i] for i in range(len(boots))]
                row["contrasts"].setdefault(f"joint-{b}", {})[m] = dict(
                    v=row["metrics"][m]["joint"]["v"] - row["metrics"][m][b]["v"],
                    lo=float(np.percentile(bv, 2.5)), hi=float(np.percentile(bv, 97.5)))
        kid = row["metrics"]["KID"]
        row["joint_beats_all_KID"] = all(row["contrasts"][f"joint-{b}"]["KID"]["hi"] < 0 for b in base)
        rep.append(row)
        print(f"{bb} B={B} n={n}  KID: " + "  ".join(f"{k} {kid[k]['v']:.2f}" for k in names)
              + "\n   " + "  ".join(f"joint-{b} {f(row['contrasts'][f'joint-{b}']['KID'])}" for b in base)
              + f"\n   joint beats all (KID, CI<0): {row['joint_beats_all_KID']}", flush=True)
    json.dump(rep, open(os.path.join(ROOT, "results", "joint_report_robust.json" if args.robust else "joint_report.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["feats", "report"])
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--robust", action="store_true")
    a = ap.parse_args()
    {"feats": stage_feats, "report": stage_report}[a.stage](a)
