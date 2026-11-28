"""Q1 evaluation: does the quality gap from quantization shrink with K?

Stages
  ref                         Inception (clean-fid, mode=clean) features of COCO-2014 val -> data/q1_feats/ref_val2014.npy
  feats --arm <arm>           per-seed Inception features, CLIP-L/14 score, PickScore, and LPIPS to the same-seed FP
                              image at the same K (incremental cache: data/q1_feats/<arm>.npz)
  report                      gaps Delta_m(K) = m(q,K) - m(FP,K) for FID, KID, CLIP, PickScore with paired bootstrap
                              95% CIs (prompts resampled jointly across the two arms), same-seed LPIPS, sample-switch
                              rates (LPIPS > 0.3/0.4/0.5) and gaps with switched prompts removed -> results/q1_report.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.eval.prompts import _all_captions  # noqa: E402

GEN = os.path.join(ROOT, "data", "gen")
FEAT = os.path.join(ROOT, "data", "q1_feats")
os.makedirs(FEAT, exist_ok=True)
OPTS = ["chameleon_a8", "mxfp6", "mxfp4"]
KS = [10, 20, 50]
BBS = ["sdxl", "pixart_alpha"]
THRS = [0.3, 0.4, 0.5]


def arm_name(bb, opt, K):
    return f"{bb}_w8_ddim_grid_{opt}_K{K}"


def seeds_of(arm):
    d = os.path.join(GEN, arm, "png")
    return sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(os.path.join(d, "*.png"))) if os.path.isdir(d) else []


# ------------------------------------------------------------------ feature extractors
def inception_feats(files):
    from cleanfid import fid
    from cleanfid.features import build_feature_extractor
    model = build_feature_extractor("clean", torch.device("cuda"), use_dataparallel=False)
    return fid.get_files_features(files, model, num_workers=8, batch_size=64, mode="clean", verbose=False)


def clip_scores(files, caps, name="openai/clip-vit-large-patch14"):
    from transformers import CLIPModel, CLIPProcessor
    m = CLIPModel.from_pretrained(name).cuda().eval().half()
    p = CLIPProcessor.from_pretrained(name)
    out = []
    for b in range(0, len(files), 64):
        ims = [Image.open(f).convert("RGB") for f in files[b:b + 64]]
        inp = p(text=caps[b:b + 64], images=ims, return_tensors="pt", padding=True, truncation=True).to("cuda")
        with torch.no_grad():
            o = m(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"], pixel_values=inp["pixel_values"].half())
        ie, te = o.image_embeds, o.text_embeds  # projected and L2-normalized by CLIPModel.forward
        out += (100 * (ie * te).sum(-1)).clamp(min=0).float().tolist()
    return np.array(out)


def pick_scores(files, caps):
    from transformers import AutoModel, AutoProcessor
    p = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    m = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").cuda().eval().half()
    out = []
    for b in range(0, len(files), 32):
        ims = [Image.open(f).convert("RGB") for f in files[b:b + 32]]
        ii = p(images=ims, return_tensors="pt").to("cuda")
        tt = p(text=caps[b:b + 32], padding=True, truncation=True, max_length=77, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = m(input_ids=tt["input_ids"], attention_mask=tt["attention_mask"], pixel_values=ii["pixel_values"].half())
        ie, te = o.image_embeds, o.text_embeds
        out += (m.logit_scale.exp() * (ie * te).sum(-1)).float().tolist()
    return np.array(out)


def lpips_pairs(fa, fb):
    import lpips
    net = lpips.LPIPS(net="alex", verbose=False).cuda()
    load = lambda f: torch.from_numpy(np.asarray(Image.open(f).convert("RGB"))).permute(2, 0, 1).float() / 127.5 - 1
    out = []
    for b in range(0, len(fa), 32):
        A = torch.stack([load(f) for f in fa[b:b + 32]]).cuda()
        B = torch.stack([load(f) for f in fb[b:b + 32]]).cuda()
        with torch.no_grad():
            out += net(A, B).flatten().tolist()
    return np.array(out)


def stage_ref(args):
    out = os.path.join(FEAT, "ref_val2014.npy")
    if os.path.exists(out):
        return
    files = sorted(glob.glob(os.path.join(args.coco_ref, "*.jpg")))
    np.save(out, inception_feats(files).astype(np.float32))
    print("ref", len(files))


def stage_feats(args):
    arm = args.arm
    path = os.path.join(FEAT, f"{arm}.npz")
    old = dict(np.load(path)) if os.path.exists(path) else {"seeds": np.zeros(0, int)}
    have = set(old["seeds"].tolist())
    new = [s for s in seeds_of(arm) if s not in have]
    if not new:
        print(arm, "up to date", len(have)); return
    caps = _all_captions()
    files = [os.path.join(GEN, arm, "png", f"{s}.png") for s in new]
    rec = dict(seeds=np.array(new), incep=inception_feats(files).astype(np.float32),
               clip=clip_scores(files, [caps[s] for s in new]), pick=pick_scores(files, [caps[s] for s in new]))
    bb, rest = arm.split("_w8_")
    K = int(arm.rsplit("_K", 1)[1])
    fp_arm = arm_name(bb, "fp", K)
    lp = np.full(len(new), np.nan)
    if fp_arm != arm:
        ok = [i for i, s in enumerate(new) if os.path.exists(os.path.join(GEN, fp_arm, "png", f"{s}.png"))]
        if ok:
            lp[ok] = lpips_pairs([files[i] for i in ok], [os.path.join(GEN, fp_arm, "png", f"{new[i]}.png") for i in ok])
    rec["lpips_fp"] = lp
    if len(have):
        rec = {k: np.concatenate([old[k], rec[k]]) for k in rec}
    np.savez(path, **rec)
    print(arm, "features for", len(rec["seeds"]), "seeds")


# ------------------------------------------------------------------ metrics with paired bootstrap
class RefStats:
    def __init__(self):
        Y = torch.from_numpy(np.load(os.path.join(FEAT, "ref_val2014.npy"))).cuda().double()
        self.mu = Y.mean(0)
        S = torch.cov(Y.T)
        w, V = torch.linalg.eigh(S)
        self.sqrtS = (V * w.clamp(min=0).sqrt()) @ V.T
        self.trS = torch.trace(S)
        self.Y = Y
        d = Y.shape[1]
        # mean off-diagonal ref kernel for KID (polynomial kernel, as clean-fid)
        tot, diag = 0.0, 0.0
        for a in range(0, len(Y), 4096):
            Ka = (Y[a:a + 4096] @ Y.T / d + 1) ** 3
            tot += Ka.sum().item()
            diag += torch.diagonal(Ka, offset=a).sum().item()
        m = len(Y)
        self.kyy = (tot - diag) / (m * (m - 1))


def fid_w(X, c, R):
    """FID of features X (n,d) with bootstrap counts c (n,) against the reference."""
    n = c.sum()
    mu = (c[:, None] * X).sum(0) / n
    Xc = (X - mu) * c.sqrt()[:, None]
    S1 = Xc.T @ Xc / (n - 1)
    M = R.sqrtS @ S1 @ R.sqrtS
    tr = torch.linalg.eigvalsh((M + M.T) / 2).clamp(min=0).sqrt().sum()
    return float(((mu - R.mu) ** 2).sum() + torch.trace(S1) + R.trS - 2 * tr)


class KidCache:
    def __init__(self, X, R):
        d = X.shape[1]
        self.Kxx = (X @ X.T / d + 1) ** 3
        self.r = torch.cat([((X[a:a + 1024] @ R.Y.T / d + 1) ** 3).mean(1) for a in range(0, len(X), 1024)])
        self.R = R

    def kid(self, c):
        n = c.sum()
        xx = (c @ self.Kxx @ c - (c * torch.diagonal(self.Kxx)).sum()) / (n * (n - 1))
        return float(xx + self.R.kyy - 2 * (c * self.r).sum() / n)


def boot_gap(fn_q, fn_f, n, B, gen):
    """Point estimate and 95% CI of fn(q) - fn(fp) with prompts resampled jointly."""
    one = torch.ones(n, device="cuda", dtype=torch.float64)
    pt = fn_q(one) - fn_f(one)
    vals = []
    for _ in range(B):
        idx = torch.randint(0, n, (n,), generator=gen, device="cuda")
        c = torch.bincount(idx, minlength=n).double()
        vals.append(fn_q(c) - fn_f(c))
    return dict(gap=pt, lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))


def stage_report(args):
    R = RefStats()
    gen = torch.Generator(device="cuda").manual_seed(0)
    rep = {}
    for bb in BBS:
        for K in KS:
            fpp = os.path.join(FEAT, f"{arm_name(bb, 'fp', K)}.npz")
            if not os.path.exists(fpp):
                continue
            F = dict(np.load(fpp))
            for opt in OPTS:
                qp = os.path.join(FEAT, f"{arm_name(bb, opt, K)}.npz")
                if not os.path.exists(qp):
                    continue
                Q = dict(np.load(qp))
                common = np.intersect1d(Q["seeds"], F["seeds"])
                iq = {s: i for i, s in enumerate(Q["seeds"])}
                jf = {s: i for i, s in enumerate(F["seeds"])}
                a = np.array([iq[s] for s in common]); b = np.array([jf[s] for s in common])
                lp = Q["lpips_fp"][a]
                row = dict(backbone=bb, K=K, option=opt, n=int(len(common)),
                           lpips_fp_mean=float(np.nanmean(lp)),
                           switch_rate={str(t): float(np.nanmean(lp > t)) for t in THRS})
                variants = {"all": np.ones(len(common), bool)}
                for t in THRS:
                    variants[f"no_switch_{t}"] = ~(lp > t)
                for vname, keep in variants.items():
                    if keep.sum() < 50:
                        continue
                    Xq = torch.from_numpy(Q["incep"][a][keep]).cuda().double()
                    Xf = torch.from_numpy(F["incep"][b][keep]).cuda().double()
                    n = len(Xq)
                    Bv = args.boot if vname == "all" else args.boot_filtered
                    kq, kf = KidCache(Xq, R), KidCache(Xf, R)
                    res = dict(n=int(n))
                    res["fid_q"], res["fid_fp"] = fid_w(Xq, torch.ones(n, device="cuda", dtype=torch.float64), R), \
                        fid_w(Xf, torch.ones(n, device="cuda", dtype=torch.float64), R)
                    res["dFID"] = boot_gap(lambda c: fid_w(Xq, c, R), lambda c: fid_w(Xf, c, R), n, Bv, gen)
                    res["dKID"] = boot_gap(kq.kid, kf.kid, n, Bv, gen)
                    for m in ("clip", "pick"):
                        vq = torch.from_numpy(Q[m][a][keep]).cuda().double()
                        vf = torch.from_numpy(F[m][b][keep]).cuda().double()
                        res[f"d{m.upper()}"] = boot_gap(lambda c: float((c * vq).sum() / c.sum()),
                                                        lambda c: float((c * vf).sum() / c.sum()), n, args.boot, gen)
                        res[f"{m}_fp"] = float(vf.mean())
                    row[vname] = res
                rep[f"{bb}_K{K}_{opt}"] = row
                if "all" not in row:  # fewer than 50 paired prompts so far
                    continue
                print(bb, K, opt, row["n"], "dFID %.3f [%.3f, %.3f]" % (row["all"]["dFID"]["gap"], row["all"]["dFID"]["lo"],
                      row["all"]["dFID"]["hi"]), "switch@0.4 %.3f" % row["switch_rate"]["0.4"], flush=True)
    json.dump(rep, open(os.path.join(ROOT, "results", "q1_report.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ref", "feats", "report"])
    ap.add_argument("--arm")
    ap.add_argument("--coco-ref", default="data/coco/val2014")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--boot-filtered", type=int, default=300)
    a = ap.parse_args()
    {"ref": stage_ref, "feats": stage_feats, "report": stage_report}[a.stage](a)
