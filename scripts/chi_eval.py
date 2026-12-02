"""chi-schedule evaluation: does the format-aware ELBO-DP schedule shrink the quantization gap?

For each (K, sigmoid bias b, option O) the 2x2 design is
    Qf = O on the FP-optimal schedule      Qq = O on its own (format-optimal) schedule
    Ff = FP on the FP-optimal schedule     Fq = FP on O's schedule
plus the log-SNR-uniform Q1 arms (Uq = O, Uf = FP) as the hand-crafted baseline.

Stages
  feats  --arm A [--pair B]   Inception / CLIP / PickScore features (+ same-seed LPIPS to arm B), cached in
                              data/q1_feats/<A>.npz in the Q1 format (reuses scripts/q1_eval.py)
  feats-all                   feats for every arm in configs/chi_jobs.txt (Q arms paired with FP on the same schedule)
  report                      FID / KID / CLIP / PickScore per arm, and the contrasts below with paired bootstrap 95% CIs
                              (prompts resampled jointly across all arms of a cell) -> results/chi_report.json
Contrasts (lower FID/KID is better; a negative interaction means the format-aware schedule helps O more than FP):
  sched_Q     = m(Qq) - m(Qf)          sched_FP = m(Fq) - m(Ff)
  interaction = (m(Qq) - m(Fq)) - (m(Qf) - m(Ff))
  vs_uniform  = m(Qq) - m(Uq)
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import q1_eval as Q  # noqa: E402

# --family elbo: ELBO-DP schedules (sigmoid bias b in the name); --family oss: trajectory-matching DP (oss_dp.py)
FAMILY = {"elbo": ("pixart_alpha_chameleon_w8_ddim_elbo_dp", (0, 2)), "oss": ("pixart_alpha_chameleon_w8_ddim_oss", (None,)),
          "sdxl_elbo": ("sdxl_chameleon_w8_ddim_elbo_dp", (2,))}   # SDXL own-schedule test (docs/prereg_sdxl_own_schedule.md)
P, BIASES = FAMILY["elbo"]
OPTS = ["chameleon_a8", "mxfp6", "mxfp4"]   # cells with missing arms are skipped


def cell(K, b, O):
    sb = "" if b is None else f"_sig{b}"
    return dict(Qf=f"{P}_mfp_{O}{sb}_K{K}", Qq=f"{P}_m{O}_{O}{sb}_K{K}",
                Ff=f"fpsame_{P}_mfp_chameleon_a8{sb}_K{K}", Fq=f"fpsame_{P}_m{O}_{O}{sb}_K{K}",
                Uq=f"{P.split('_chameleon')[0]}_w8_ddim_grid_{O}_K{K}", Uf=f"{P.split('_chameleon')[0]}_w8_ddim_grid_fp_K{K}",
                # post hoc (docs/posthoc_sdxl_own_schedule.md): hand-designed linear-t on the same prompts
                Lq=f"{P.split('_chameleon')[0]}_w8_ddim_lin_{O}_K{K}", Lf=f"fpsame_{P.split('_chameleon')[0]}_w8_ddim_lin_chameleon_a8_K{K}")


def feats(arm, pair=None):
    path = os.path.join(Q.FEAT, f"{arm}.npz")
    old = dict(np.load(path)) if os.path.exists(path) else {"seeds": np.zeros(0, int)}
    have = set(old["seeds"].tolist())
    new = [s for s in Q.seeds_of(arm) if s not in have]
    if not new:
        print(arm, "up to date", len(have))
        return
    caps = Q._all_captions()
    files = [os.path.join(Q.GEN, arm, "png", f"{s}.png") for s in new]
    rec = dict(seeds=np.array(new), incep=Q.inception_feats(files).astype(np.float32),
               clip=Q.clip_scores(files, [caps[s] for s in new]), pick=Q.pick_scores(files, [caps[s] for s in new]))
    lp = np.full(len(new), np.nan)
    if pair:
        ok = [i for i, s in enumerate(new) if os.path.exists(os.path.join(Q.GEN, pair, "png", f"{s}.png"))]
        if ok:
            lp[ok] = Q.lpips_pairs([files[i] for i in ok], [os.path.join(Q.GEN, pair, "png", f"{new[i]}.png") for i in ok])
    rec["lpips_fp"] = lp
    if have:
        rec = {k: np.concatenate([old[k], rec[k]]) for k in rec}
    np.savez(path, **rec)
    print(arm, "features for", len(rec["seeds"]), "seeds")


def stage_feats_all(args):
    arms = {}
    for line in open(os.path.join(ROOT, args.jobs)):
        kind, alloc = line.split()[:2]   # job lines may carry backbone and weight-bits fields
        name = os.path.splitext(os.path.basename(alloc))[0]
        if kind == "fp":
            arms["fpsame_" + name] = None
        else:  # pair each quantized arm with FP on the same schedule
            m = re.search(r"_m(fp|chameleon_a8|mxfp6|mxfp4)_(chameleon_a8|mxfp6|mxfp4)(_sig-?[\d.]+)?_K(\d+)$", name)
            E, _, sb, K = m.groups()
            sb = sb or ""
            fp_alloc = f"{P}_mfp_chameleon_a8{sb}_K{K}" if E == "fp" else f"{P}_m{E}_{E}{sb}_K{K}"
            arms[name] = "fpsame_" + fp_alloc
    for a, pair in sorted(arms.items(), key=lambda kv: kv[1] is not None):  # FP arms first
        if Q.seeds_of(a):
            feats(a, pair)


def load(arm):
    p = os.path.join(Q.FEAT, f"{arm}.npz")
    return dict(np.load(p)) if os.path.exists(p) else None


def stage_report(args):
    R = Q.RefStats()
    gen = torch.Generator(device="cuda").manual_seed(0)
    rep = []
    for K in (10, 20):
        for b in BIASES:
            for O in OPTS:
                names = cell(K, b, O)
                D = {k: load(v) for k, v in names.items()}
                core = [k for k in ("Qf", "Qq", "Ff", "Fq") if D[k] is not None]
                if len(core) < 4:
                    print(f"K={K} b={b} {O}: missing {[k for k in ('Qf','Qq','Ff','Fq') if D[k] is None]}")
                    continue
                use = [k for k in D if D[k] is not None]
                common = sorted(set.intersection(*[set(D[k]["seeds"].tolist()) for k in use]))
                if len(common) < args.min_n:
                    print(f"K={K} b={b} {O}: only {len(common)} common seeds")
                    continue
                X, S = {}, {}
                for k in use:
                    pos = {s: i for i, s in enumerate(D[k]["seeds"].tolist())}
                    ix = np.array([pos[s] for s in common])
                    X[k] = torch.from_numpy(D[k]["incep"][ix]).cuda().double()
                    S[k] = {m: torch.from_numpy(D[k][m][ix]).cuda().double() for m in ("clip", "pick", "lpips_fp")}
                kc = {k: Q.KidCache(X[k], R) for k in use}
                fn = {"FID": lambda k, c: Q.fid_w(X[k], c, R), "KID": lambda k, c: kc[k].kid(c) * 1e3,
                      "CLIP": lambda k, c: float((c * S[k]["clip"]).sum() / c.sum()),
                      "Pick": lambda k, c: float((c * S[k]["pick"]).sum() / c.sum())}
                con = {"sched_Q": [("Qq", 1), ("Qf", -1)], "sched_FP": [("Fq", 1), ("Ff", -1)],
                       "interaction": [("Qq", 1), ("Fq", -1), ("Qf", -1), ("Ff", 1)]}
                if "Uq" in use:
                    con["vs_uniform"] = [("Qq", 1), ("Uq", -1)]
                if "Lq" in use:  # post hoc: own ELBO schedule (and FP-chosen) against linear-t, quantized model
                    con["vs_linear"] = [("Qq", 1), ("Lq", -1)]
                    con["fpchosen_vs_linear"] = [("Qf", 1), ("Lq", -1)]
                if "Lf" in use:
                    con["fp_vs_linear"] = [("Ff", 1), ("Lf", -1)]
                if "Uq" in use and "Uf" in use:  # quantization gap on the DP (FP-chosen) schedule minus gap on uniform
                    con["gap_dp_minus_uniform"] = [("Qf", 1), ("Ff", -1), ("Uq", -1), ("Uf", 1)]
                    con["gap_uniform"] = [("Uq", 1), ("Uf", -1)]
                    con["gap_dp"] = [("Qf", 1), ("Ff", -1)]
                n = len(common)
                one = torch.ones(n, device="cuda", dtype=torch.float64)
                boots = []
                for _ in range(args.boot):
                    idx = torch.randint(0, n, (n,), generator=gen, device="cuda")
                    boots.append(torch.bincount(idx, minlength=n).double())
                row = dict(K=K, b=b, option=O, n=n, arms=names, metrics={}, contrasts={}, lpips={})
                for m, f in fn.items():
                    per = {k: [f(k, c) for c in boots] for k in use}
                    row["metrics"][m] = {k: dict(v=f(k, one), lo=float(np.percentile(per[k], 2.5)),
                                                 hi=float(np.percentile(per[k], 97.5))) for k in use}
                    for cname, terms in con.items():
                        pt = sum(s * row["metrics"][m][k]["v"] for k, s in terms)
                        bv = [sum(s * per[k][i] for k, s in terms) for i in range(len(boots))]
                        row["contrasts"].setdefault(cname, {})[m] = dict(v=pt, lo=float(np.percentile(bv, 2.5)),
                                                                          hi=float(np.percentile(bv, 97.5)))
                for k in ("Qf", "Qq"):
                    lp = S[k]["lpips_fp"].cpu().numpy()
                    lp = lp[np.isfinite(lp)]
                    row["lpips"][k] = dict(mean=float(lp.mean()) if len(lp) else None, n=int(len(lp)),
                                           switch04=float((lp > 0.4).mean()) if len(lp) else None)
                rep.append(row)
                c = row["contrasts"]
                print(f"K={K:2d} b={b} {O:12s} n={n}  FID Qf={row['metrics']['FID']['Qf']['v']:.1f} "
                      f"Qq={row['metrics']['FID']['Qq']['v']:.1f} Ff={row['metrics']['FID']['Ff']['v']:.1f} "
                      f"Fq={row['metrics']['FID']['Fq']['v']:.1f}  interaction dFID={c['interaction']['FID']['v']:.2f} "
                      f"[{c['interaction']['FID']['lo']:.2f}, {c['interaction']['FID']['hi']:.2f}]", flush=True)
    json.dump(rep, open(os.path.join(ROOT, "results", f"chi_report{'' if args.family == 'elbo' else '_' + args.family}.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["feats", "feats-all", "report"])
    ap.add_argument("--arm")
    ap.add_argument("--pair")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--family", default="elbo", choices=list(FAMILY))
    ap.add_argument("--jobs", default="configs/chi_jobs.txt")
    a = ap.parse_args()
    P, BIASES = FAMILY[a.family]
    if a.stage == "feats":
        feats(a.arm, a.pair)
    elif a.stage == "feats-all":
        stage_feats_all(a)
    else:
        stage_report(a)
