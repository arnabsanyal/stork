"""Generate images for an arm (allocation JSON, FP reference, or default schedule). Resumable per batch.

Arms
  --alloc allocations/<name>.json          allocated schedule + per-bucket options (+ solver)
  --fp-ref 200                             FP, 200 steps uniform in log-SNR (DDIM)
  --fp-same allocations/<name>.json        FP on the allocation's schedule (paired Delta(tau) metrics)
  --default K [--option chameleon_a8]      sampler default schedule at K steps (Chameleon as published)
Outputs data/gen/<arm>/{latents/<idx>.npy (fp16), png/<idx>.png (512^2)} and results/generate.jsonl rows.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.baselines import default_schedule  # noqa: E402
from bos.eval.prompts import pool  # noqa: E402
from bos.eval.sampling import initial_noise, run  # noqa: E402
from bos.models import ChameleonBackbone  # noqa: E402
from bos.solvers import make_grid  # noqa: E402
from bos.utils import JsonlLogger, config_hash  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True)
ap.add_argument("--wbits", type=int, required=True)
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--alloc")
g.add_argument("--fp-ref", type=int)
g.add_argument("--fp-same")
g.add_argument("--default", type=int)
g.add_argument("--grid", type=int, help="K-step log-SNR-uniform schedule, DDIM, --option (or fp) in every bucket")
ap.add_argument("--option", default="chameleon_a8")
ap.add_argument("--solver", default=None)
ap.add_argument("--pool", default="eval")
ap.add_argument("--N", type=int, default=1000)
ap.add_argument("--offset", type=int, default=0)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--png-size", type=int, default=512)
ap.add_argument("--no-png", action="store_true")
ap.add_argument("--guidance", type=float, default=None)
ap.add_argument("--experiment", default="M4")
ap.add_argument("--min-free-gb", type=float, default=20)
args = ap.parse_args()

M = yaml.safe_load(open(os.path.join(ROOT, "configs", "paths.yaml")))
bb = ChameleonBackbone(args.backbone, args.wbits, M["CHAMELEON_ARTIFACTS"][args.backbone][f"w{args.wbits}"])
if args.guidance is not None:
    bb.cfg_scale = args.guidance
default_solver = {"sdxl": "ddim", "pixart_alpha": "dpmpp_2m", "sd35_medium": "rf_euler"}.get(args.backbone, "ddim")
prefix = f"{args.backbone}_w{args.wbits}"
budget = None
per_step = None
if args.alloc:
    A = json.load(open(args.alloc))
    sched_t, opts, solver = A["schedule_t"], A["options_per_bucket"], A["solver"]
    per_step = A.get("options_per_step")   # joint time x precision plans (joint_dp.py)
    arm = os.path.splitext(os.path.basename(args.alloc))[0]
    budget = A.get("budget")
elif args.fp_same:
    A = json.load(open(args.fp_same))
    sched_t, opts, solver = A["schedule_t"], None, A["solver"]
    arm = "fpsame_" + os.path.splitext(os.path.basename(args.fp_same))[0]
elif args.grid:
    sched_t, solver = make_grid(bb.sched, args.grid), args.solver or "ddim"
    opts = None if args.option == "fp" else [args.option] * 10
    arm = f"{prefix}_{solver}_grid_{args.option}_K{args.grid}"
elif args.fp_ref:
    sched_t, opts, solver = make_grid(bb.sched, args.fp_ref), None, "ddim"
    arm = f"{prefix}_fpref{args.fp_ref}"
else:
    solver = args.solver or default_solver
    sched_t, opts = default_schedule(args.backbone, args.default), [args.option] * 10
    arm = f"{prefix}_{solver}_default_{args.option}_K{args.default}"
if args.guidance is not None:
    arm += f"_cfg{args.guidance:g}"
odir = os.path.join(ROOT, "data", "gen", arm)
os.makedirs(os.path.join(odir, "latents"), exist_ok=True)
os.makedirs(os.path.join(odir, "png"), exist_ok=True)
json.dump(dict(schedule_t=list(map(float, sched_t)), options_per_bucket=opts, options_per_step=per_step,
               solver=solver, arm=arm,
               backbone=args.backbone, wbits=args.wbits, cfg=bb.cfg_scale), open(os.path.join(odir, "arm.json"), "w"))
log = JsonlLogger(os.path.join(ROOT, "results", "generate.jsonl"),
                  dict(config_hash=config_hash(vars(args)), seed=None, backbone=args.backbone,
                       experiment_id=args.experiment, quantizer="chameleon", wbits=args.wbits, budget=budget,
                       solver=solver, arm=arm))
prompts = pool(args.pool, args.N, args.offset)
import shutil  # noqa: E402
for b0 in range(0, len(prompts), args.batch):
    batch = prompts[b0:b0 + args.batch]
    if shutil.disk_usage(odir).free < args.min_free_gb * 2**30:
        log.log(event="disk_guard_stop", free_gb=shutil.disk_usage(odir).free / 2**30)
        sys.exit(f"stopping: less than {args.min_free_gb} GB free")
    if all(os.path.exists(os.path.join(odir, "latents", f"{p[0]}.npy")) for p in batch):
        continue
    t0 = time.time()
    seeds = [p[0] for p in batch]
    cond = bb.encode([p[1] for p in batch])
    xT = initial_noise(bb, seeds)
    z, rec = run(bb, cond, xT, sched_t, solver, options_per_bucket=opts, options_per_step=per_step,
                 option="fp" if (opts is None and per_step is None) else None,
                 noise_seed=1_000_003 * seeds[0] + len(seeds))
    for j, s in enumerate(seeds):
        np.save(os.path.join(odir, "latents", f"{s}.npy"), z[j].half().cpu().numpy())
    if not args.no_png:
        img = bb.decode(z)
        for j, s in enumerate(seeds):
            a = (img[j].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            Image.fromarray(a).resize((args.png_size, args.png_size), Image.BICUBIC).save(
                os.path.join(odir, "png", f"{s}.png"))
    log.log(event="batch", seeds=seeds, seconds=time.time() - t0, nfe=len(sched_t) - 1,
            evals=len(rec), options_used=sorted(set(o for _, o in rec)))
print("done", arm)
