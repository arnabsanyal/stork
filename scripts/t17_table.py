"""T17 schedule-transfer prediction from the forward tables (tab:t17), no sampling.

For backbone bb, weights W and option o, on the 100-point forward grid (lambda = log(alpha/sigma)), with D the
epsilon-form forward error:
  elbo  weight 1: edge cost 1/2 expm1(2h) D(lambda_i) (T1); u = D and u_eff = u - u'/2 (Lemma 10).
  sig2  the weighting of the ELBO-DP test (scripts/allocate.py -> bos.dp.weighted_elbo_edges): omega(lambda) =
        sigmoid(b - 2 lambda), b = 2 (Kingma-Gao's argument is their log-SNR, 2 lambda), averaged over each step:
        edge cost 1/2 expm1(2h) omega_bar D(lambda_i). Step-averaged weights give u_eff = omega (D - D'/2)
        (paper, remark "Step-averaged weights" in the proofs of Theorem 4).
r = u_eff,o / u_eff,fp, mu ~ sqrt(u_eff,fp) d lambda. T17 (asymptotic): regret = 1 + CV^2_mu(sqrt r).
Exact (finite K): min-cost K-edge path over the grid nodes with the edge costs above (those the DP optimizes);
regret_K = S_o(path_fp) / S_o(path_o), S = J - integral(omega D) (the schedule-sensitive part, as in verify.check_T17).
Output: results/t17_table.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bos.dp import weighted_elbo_edges  # noqa: E402
from bos.solvers import VPDiscrete  # noqa: E402
from verify import dp_fixed_K  # noqa: E402

SCHED = {"pixart_alpha": VPDiscrete.linear(0.0001, 0.02, 1000), "sdxl": VPDiscrete.scaled_linear(0.00085, 0.012, 1000)}
OPTS = ("chameleon_a8", "mxfp6", "mxfp4")
B_SIG = 2.0   # sigmoid bias of the ELBO-DP test (allocate.py --elbo-b 2)


def tables(bb, w):
    """Sorted log-SNR grid (noise -> data) and the epsilon-form forward error of each option."""
    F = np.load(os.path.join(ROOT, "tables", f"{bb}_chameleon_w{w}_forward.npz"))
    lam = np.asarray(SCHED[bb].logsnr(np.asarray(F["grid_t"], float)), float)
    o = np.argsort(lam)
    return lam[o], {k: np.asarray(F[f"Deps/{k}"], float)[o] for k in ("fp",) + OPTS}


def weighting(lam, weight):
    """omega on the grid, the edge-cost matrix builder and u_eff for one forward table D."""
    if weight == "elbo":
        om = np.ones_like(lam)
        edges = lambda D: weighted_elbo_edges(lam, D, "one")
        ueff = lambda D: D - 0.5 * np.gradient(D, lam)
    else:
        om = 1.0 / (1.0 + np.exp(-(B_SIG - 2.0 * lam)))
        edges = lambda D: weighted_elbo_edges(lam, D, "sigmoid", b=B_SIG)
        ueff = lambda D: om * (D - 0.5 * np.gradient(D, lam))
    return om, edges, ueff


def t17(lam, e_fp, e_o):
    ok = (e_fp > 0) & (e_o > 0)
    integ = lambda f: np.trapezoid(np.where(ok, f, 0.0), lam)
    mu = np.sqrt(np.clip(e_fp, 0, None))
    mu = mu / integ(mu)
    r = np.where(ok, e_o / np.where(ok, e_fp, 1), 1.0)
    return float(integ(mu * r) / integ(mu * np.sqrt(r)) ** 2 - 1), float(ok.mean())


def exact(Wf, Wo, S0, K):
    p_fp, _ = dp_fixed_K(Wf, K)
    p_o, J_oo = dp_fixed_K(Wo, K)
    J_of = sum(Wo[i, j] for i, j in zip(p_fp[:-1], p_fp[1:]))
    return float((J_of - S0) / (J_oo - S0)), bool(list(p_fp) == list(p_o))


def main():
    out = []
    for bb in SCHED:
        for w in (4, 8):
            lam, D = tables(bb, w)
            for weight in ("elbo", "sig2"):
                om, edges, ueff = weighting(lam, weight)
                Wf = edges(D["fp"])
                for o in OPTS:
                    cv2, frac = t17(lam, ueff(D["fp"]), ueff(D[o]))
                    Wo, S0 = edges(D[o]), np.trapezoid(om * D[o], lam)
                    ex = {K: exact(Wf, Wo, S0, K) for K in (10, 20)}
                    row = dict(backbone=bb, w=w, weight=weight, option=o, cv2=cv2, ueff_pos_frac=frac,
                               regret_dp={K: v[0] for K, v in ex.items()}, same_path={K: v[1] for K, v in ex.items()})
                    out.append(row)
                    print(f"{bb:12s} W{w} {weight:4s} {o:12s} CV2 {cv2:9.2e} (u_eff>0 on {frac:.0%})  "
                          f"DP regret K10 {ex[10][0]:.3f}{' same' if ex[10][1] else ''}  "
                          f"K20 {ex[20][0]:.3f}{' same' if ex[20][1] else ''}", flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", "t17_table.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
