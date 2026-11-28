"""Forward-marginal table for the ELBO-type baselines. Resumable per image.

M_o(t)        = E||x0 - x0_hat^o(x_t, t)||^2
D^fwd_eps,o(t) = E||eps - eps_hat^o(x_t, t)||^2
with x_t ~ q(x_t | x0) from VAE-encoded COCO-2014 val images (conditional output, no CFG).
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.models import ChameleonBackbone  # noqa: E402
from bos.solvers import make_grid, to_pred  # noqa: E402
from bos.utils import JsonlLogger, config_hash  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True)
ap.add_argument("--wbits", type=int, required=True)
ap.add_argument("--G", type=int, default=100)
ap.add_argument("--n-img", type=int, default=64)
ap.add_argument("--draws", type=int, default=4)
ap.add_argument("--options", default="fp,chameleon_a8,mxfp6,mxfp4")
ap.add_argument("--chunk", type=int, default=8)
args = ap.parse_args()

M = yaml.safe_load(open(os.path.join(ROOT, "configs", "paths.yaml")))
coco = M["COCO_ROOT"]
tag = f"{args.backbone}_chameleon_w{args.wbits}"
odir = os.path.join(ROOT, "data", "forward", tag)
os.makedirs(odir, exist_ok=True)
ann = json.load(open(os.path.join(coco, "annotations", "captions_val2014.json")))
id2file = {im["id"]: im["file_name"] for im in ann["images"]}
first_cap = {}
for a in sorted(ann["annotations"], key=lambda a: a["id"]):
    first_cap.setdefault(a["image_id"], a["caption"].strip())
ids = sorted(first_cap)
random.Random(7).shuffle(ids)
pairs = [(i, id2file[i], first_cap[i]) for i in ids[: args.n_img]]

bb = ChameleonBackbone(args.backbone, args.wbits, M["CHAMELEON_ARTIFACTS"][args.backbone][f"w{args.wbits}"],
                       chunk=args.chunk)
ts = make_grid(bb.sched, args.G)[:-1]
opts = args.options.split(",")
log = JsonlLogger(os.path.join(ROOT, "results", "forward_table.jsonl"),
                  dict(config_hash=config_hash(vars(args)), seed=None, backbone=args.backbone, experiment_id="M1-fwd",
                       quantizer="chameleon", wbits=args.wbits, budget=None, solver=None))
H = bb.latent_shape[1] * 8
vae = bb.pipe.vae
vae32 = vae.to(torch.float32) if args.backbone == "sdxl" else vae


@torch.no_grad()
def encode(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((H, H), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0).cuda()
    z = vae32.encode(x.to(vae32.dtype)).latent_dist.mean
    return z.float() * vae32.config.scaling_factor


for img_id, fn, cap in pairs:
    out = os.path.join(odir, f"{img_id}.npz")
    if os.path.exists(out):
        continue
    t0 = time.time()
    x0 = encode(os.path.join(coco, "val2014", fn))
    cond = bb.encode([cap])
    g = torch.Generator(device="cuda").manual_seed(img_id)
    eps = torch.randn((args.draws, *bb.latent_shape), generator=g, device="cuda")
    M_ = {o: np.zeros(len(ts)) for o in opts}
    De = {o: np.zeros(len(ts)) for o in opts}
    cc = bb.take(cond, [0] * args.draws)
    for k, t in enumerate(ts):
        a, s = float(bb.sched.alpha(t)), float(bb.sched.sigma(t))
        xt = a * x0 + s * eps
        for o in opts:
            nat = bb.f_cond(xt, float(t), cc, o)
            p = to_pred(nat, xt, float(t), bb.sched, bb.param)
            M_[o][k] = float(((x0 - p.x0) ** 2).sum((1, 2, 3)).mean())
            De[o][k] = float(((eps - p.eps) ** 2).sum((1, 2, 3)).mean())
    np.savez(out, **{f"M/{o}": M_[o] for o in opts}, **{f"Deps/{o}": De[o] for o in opts}, grid_t=ts)
    log.log(event="image", seed=img_id, seconds=time.time() - t0)

files = [np.load(os.path.join(odir, f)) for f in sorted(os.listdir(odir)) if f.endswith(".npz")]
T = {"grid_t": ts, "n_img": len(files)}
for o in opts:
    T[f"M/{o}"] = np.mean([f[f"M/{o}"] for f in files], 0)
    T[f"Deps/{o}"] = np.mean([f[f"Deps/{o}"] for f in files], 0)
np.savez(os.path.join(ROOT, "tables", f"{tag}_forward.npz"), **T)
log.log(event="aggregate", n_img=len(files))
print("done", len(files))
