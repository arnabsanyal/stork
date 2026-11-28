"""Calibrate the static INT8 activation baseline ("int8s"): one per-tensor asymmetric min/max range per quantized
layer, shared by ALL timesteps (naive timestep-agnostic PTQ, as in the Q-Diffusion/PTQ4DM baselines). Ranges are
recorded with the W-bit quantized weights and unquantized activations, over N prompts from the "measure" pool
(disjoint from eval) sampled with DDIM, K=20 linear-t steps. Shortcut layers stay on Chameleon's path (pinned), as
for the MX options.
usage: python scripts/calib_int8s.py <backbone> <wbits> [N=32]
-> data/chameleon_artifacts/<bb>_w<W>_int8s.json
"""
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.eval.prompts import pool  # noqa: E402
from bos.eval.sampling import initial_noise, run  # noqa: E402
from bos.models import ChameleonBackbone  # noqa: E402

bbn, W = sys.argv[1], int(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 32
M = yaml.safe_load(open(os.path.join(ROOT, "configs", "paths.yaml")))
bb = ChameleonBackbone(bbn, W, M["CHAMELEON_ARTIFACTS"][bbn][f"w{W}"])
K = 20
sched_t = [999.0 * (1 - k / K) for k in range(K)] + [-1.0]
for b0 in range(0, N, 4):
    P = pool("measure", N)[b0:b0 + 4]
    run(bb, bb.encode([p[1] for p in P]), initial_noise(bb, [p[0] for p in P]), sched_t, "ddim", option="rec")
    print(f"{b0 + len(P)}/{N} prompts, {len(bb.state.rng)} layers recorded", flush=True)
out = os.path.join(ROOT, "data", "chameleon_artifacts", f"{bbn}_w{W}_int8s.json")
json.dump(dict(backbone=bbn, wbits=W, n_prompts=N, K=K, range={str(k): v for k, v in sorted(bb.state.rng.items())}),
          open(out, "w"), indent=0)
print("saved", out)
