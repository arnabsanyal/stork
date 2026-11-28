"""Masked-diffusion forward table (theory T18): C_o(beta) = E sum_{masked i} -log p_o(x0_i | x_t) for each option.

Data: C4 English validation (first shard), packed into length-L token blocks; split 'select' (schedules are
chosen on it) and 'eval' (held-out K-step likelihood bounds). At every grid mask rate beta and every block, one mask
is drawn from a seed that depends only on (split, block, beta), so every option sees the same masks (paired).
Options are bos.perturb specs (fp, w8, w4g128, a8mx, a6mx, a4mx, prune0.3, ... and '+' combinations).

  python scripts/mdlm_table.py --model GSAI-ML/LLaDA-8B-Base --options fp,w8,w4g128,a8mx,a4mx --split select
Output: one file per option, tables/mdlm/<model-tag>_<split>_<opt>.npz, with beta (G,), C (n, G) per-block sums,
n_masked (n, G), L, n; an option whose file exists is skipped (resumable, and several processes can share a split).
"""
import argparse
import gzip
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.perturb import Perturber  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="GSAI-ML/LLaDA-8B-Base")
ap.add_argument("--mask-id", type=int, default=126336)
ap.add_argument("--options", default="fp,w8,w4g128,a8mx,a4mx")
ap.add_argument("--split", default="select", choices=["select", "eval"])
ap.add_argument("--n", type=int, default=128, help="blocks per split")
ap.add_argument("--L", type=int, default=1024)
ap.add_argument("--G", type=int, default=64, help="grid size: beta = k/G, k = 1..G")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--out-dir", default=None)
args = ap.parse_args()

from huggingface_hub import hf_hub_download  # noqa: E402
from bos.llada import SKIP, load_llada, logits as llada_logits  # noqa: E402

tag = args.model.split("/")[-1].lower()
out_dir = args.out_dir or os.path.join(ROOT, "tables", "mdlm")
os.makedirs(out_dir, exist_ok=True)
model, tok = load_llada(args.model)

# ---------------------------------------------------------------- data: packed C4 validation blocks
path = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")
ids, need = [], 2 * args.n * args.L
eos = tok.eos_token_id if tok.eos_token_id is not None else 0
with gzip.open(path, "rt") as f:
    for line in f:
        ids += tok(json.loads(line)["text"], add_special_tokens=False)["input_ids"] + [eos]
        if len(ids) >= need:
            break
blocks = torch.tensor(ids[:need]).view(2 * args.n, args.L)
blocks = blocks[: args.n] if args.split == "select" else blocks[args.n:]
beta = np.arange(1, args.G + 1) / args.G
split_salt = 0 if args.split == "select" else 1


def masks_for(b_idx, g):
    gen = torch.Generator().manual_seed(1_000_003 * (2 * split_salt + 1) + 7919 * int(b_idx) + 104729 * g)
    return torch.rand(args.L, generator=gen) < beta[g]


# ---------------------------------------------------------------- model
P = Perturber(model, skip=SKIP)
print(f"perturbing {len(P.layers)} Linear layers; untouched: {[n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and any(s in n for s in SKIP)]}", flush=True)
n_masked = np.zeros((args.n, args.G), dtype=np.int32)
for b in range(args.n):
    for g in range(args.G):
        n_masked[b, g] = int(masks_for(b, g).sum())

for opt in args.options.split(","):
    out = os.path.join(out_dir, f"{tag}_{args.split}_{opt}.npz")
    if os.path.exists(out):
        print(opt, "exists, skipping", flush=True)
        continue
    t0 = time.time()
    P.apply(opt)
    C = np.zeros((args.n, args.G))
    with torch.no_grad():
        for g in range(args.G):
            for s in range(0, args.n, args.batch):
                idx = list(range(s, min(s + args.batch, args.n)))
                x0 = blocks[idx].cuda()
                M = torch.stack([masks_for(b, g) for b in idx]).cuda()
                xt = torch.where(M, torch.full_like(x0, args.mask_id), x0)
                logits = llada_logits(model, xt).float()
                lp = torch.log_softmax(logits, dim=-1).gather(-1, x0[..., None])[..., 0]
                C[idx, g] = (-(lp * M)).sum(1).double().cpu().numpy()
    P.restore()
    np.savez(out, beta=beta, L=args.L, n=args.n, model=args.model, option=opt, C=C, n_masked=n_masked)
    ce = C.sum(0) / n_masked.sum(0)
    print(f"{opt}: {time.time() - t0:.0f}s  per-token CE at beta=.25/.5/.75/1: "
          f"{ce[args.G // 4 - 1]:.3f} {ce[args.G // 2 - 1]:.3f} {ce[3 * args.G // 4 - 1]:.3f} {ce[-1]:.3f}", flush=True)
print("done", args.split, args.options)
