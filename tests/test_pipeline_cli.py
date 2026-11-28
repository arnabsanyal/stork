"""allocate.py end to end on a synthetic table; evolutionary search on a synthetic fitness."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from bos.baselines.search import SearchSpace, evolve
from bos.dp.build import schedule_for
from bos.solvers import make_grid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fake_table(path, G=30):
    sched = schedule_for("sdxl")
    ts = make_grid(sched, G)
    rng = np.random.default_rng(0)
    T = {"grid_t": ts, "grid_logsnr": sched.logsnr(ts), "bucket": np.array([min(int(t) // 100, 9) for t in ts[:-1]]),
         "n_prompts": 4}
    base = np.exp(np.linspace(0, 3, G))
    for k, o in enumerate(["chameleon_a8", "mxfp6", "mxfp4"]):
        T[f"D_eps/{o}"] = base * [1.0, 0.5, 4.0][k]
        T[f"D_x0/{o}"] = T[f"D_eps/{o}"] * (sched.sigma(ts[:-1]) / sched.alpha(ts[:-1])) ** 2
        T[f"D_native/{o}"] = T[f"D_eps/{o}"]
        idx = np.arange(G)
        T[f"R/{o}"] = 0.6 ** (np.abs(idx[:, None] - idx[None]) / 2)
        T[f"rho_bar/{o}"] = 0.1
    T["Phi"] = 1 + rng.random(G + 1); T["Phi"][-1] = 1
    L = np.zeros((G + 1, G + 1))
    for i in range(G + 1):
        for j in range(i + 1, G + 1):
            L[i, j] = 5.0 * (j - i - 1) ** 2
    T["L_trunc"] = L
    T["L3_trunc"] = np.broadcast_to(L[None], (G + 2, G + 1, G + 1)) * 0.5
    np.savez(path, **T)


@pytest.mark.parametrize("extra", [
    ["--method", "ours", "--budget", "10"],
    ["--method", "ours", "--budget", "10", "--solver", "dpmpp_2m"],
    ["--method", "ours_sched", "--nfe", "8"],
    ["--method", "fp_dp", "--nfe", "8"],
    ["--method", "uniform", "--fixed-option", "mxfp4", "--budget", "10"],
    ["--method", "cheap_early", "--budget", "10"],
    ["--method", "default", "--nfe", "10"],
    ["--method", "ours", "--budget", "10", "--no-coherent", "--no-phi"],
])
def test_allocate_cli(tmp_path, extra):
    if not os.path.exists(os.path.join(ROOT, "tables", "sdxl_modelstat.json")):
        pytest.skip("needs tables/sdxl_modelstat.json")
    tp = str(tmp_path / "t.npz")
    fake_table(tp)
    out = "pytest_alloc_" + "_".join(e.strip("-") for e in extra)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "allocate.py"), "--backbone", "sdxl", "--wbits", "4",
                        "--table", tp, "--out", out, "--experiment", "pytest", *extra], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    A = json.load(open(os.path.join(ROOT, "allocations", out + ".json")))
    os.remove(os.path.join(ROOT, "allocations", out + ".json"))
    assert A["nodes"][-1] == 30 and (A["nodes"][0] == 0 or A["method"] == "default")  # SDXL default starts at t=901
    if "--budget" in extra and A["method"] != "default":
        assert A["terms"]["cost"] <= 10 * 10
    if "--nfe" in extra and A["method"] in ("ours_sched", "fp_dp"):
        assert A["terms"]["nfe"] == 8


def test_evolve_improves():
    G = 20
    space = SearchSpace(G=G, bucket=np.minimum(np.arange(G) // 2, 9), cost=np.array([4, 3, 2]), U=40, n_opt=3)
    target = set(range(0, G, 3))

    def fit(c):
        return len(set(c[0]) ^ target) + 0.1 * sum(c[1])
    seed = (tuple(range(0, G, 2)), tuple([0] * 10))
    best, F, st = evolve(space, fit, [space.repair(seed)], pop=16, gens=40)
    assert F < fit(space.repair(seed))
    assert space.cost_of(best) <= 40
    assert [h["best"] for h in st["history"]] == sorted([h["best"] for h in st["history"]], reverse=True)
