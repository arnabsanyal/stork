"""Synthetic Delta injected into an exact FP model (Gaussian data): predicted J vs measured error.

The FP model is the Bayes-optimal eps-predictor for x0 ~ N(0, c^2 I). We inject Delta_i with
controlled E||Delta_i||^2 = D(t_i) and step-correlation rho, measure the same-seed error
E||y_K - z_K||^2, and compare it with the allocator's prediction from *measured* Phi
(perturbation along Delta, as in measure.py) and the x-space coefficients.
"""
import numpy as np
import pytest
import torch

from bos.dp import AllocProblem
from bos.solvers import Pred, VPCosine, RectifiedFlow, delta_eps_to_x0, delta_to_eps, sample, to_pred, xcoef

C2 = 0.25


def fp_eps(x, t, sched):
    a, s = float(sched.alpha(t)), float(sched.sigma(t))
    return s * x / (a * a * C2 + s * s)


def run(ts, sched, x, deltas=None):
    def f(xx, tt, i):
        e = fp_eps(xx, tt, sched)
        if deltas is not None:
            e = e + deltas[i]
        return to_pred(e, xx, tt, sched, "eps")
    out, _ = sample(x, ts, f, "ddim", sched)
    return out


def measure_phi(ts, sched, xs, delta_dirs, eta=1e-2):
    """Phi_x at node k+1 = ||dx_0|| / ||dx|| for a perturbation along the injected error."""
    K = len(ts) - 1
    Phi = np.ones(K + 1)
    # FP states along the trajectory
    states = [xs]
    x = xs
    for i in range(K):
        x = run(ts[i:i + 2], sched, x)
        states.append(x)
    z_end = states[-1]
    for k in range(1, K):
        d = delta_dirs[k - 1]
        dx = eta * states[k].norm(dim=1, keepdim=True) * d / d.norm(dim=1, keepdim=True)
        out = run(ts[k:], sched, states[k] + dx)
        Phi[k] = float(((out - z_end).norm(dim=1) / dx.norm(dim=1)).mean())
    return Phi


@pytest.mark.parametrize("seed", [0])
def test_injection_R2(seed):
    sched = VPCosine()
    d, M = 64, 4000
    g = torch.Generator().manual_seed(seed)
    preds, meas = [], []
    for K in (5, 10, 20, 40):
        ts = np.concatenate([np.linspace(0.98, 0.02, K), [0.0]])
        for rho in (0.0, 0.5, 1.0):
            for shape in ("flat", "late", "early"):
                tt = ts[:-1]
                D = {"flat": np.full(K, 1e-2), "late": 1e-2 * (1 + 4 * (1 - tt)), "early": 1e-2 * (1 + 4 * tt)}[shape] * d
                xc = torch.randn(M, d, generator=g, dtype=torch.float64)
                deltas = []
                for i in range(K):
                    xi = torch.randn(M, d, generator=g, dtype=torch.float64)
                    deltas.append(np.sqrt(D[i] / d) * (np.sqrt(rho) * xc + np.sqrt(1 - rho) * xi))
                x = torch.randn(M, d, generator=g, dtype=torch.float64)
                z = run(ts, sched, x)
                y = run(ts, sched, x, deltas)
                meas.append(float(((y - z) ** 2).sum(1).mean()))
                Phi = measure_phi(ts, sched, x[:256], [dd[:256] for dd in deltas[1:]])
                N = K + 1
                kx = np.zeros((N, N))
                for i in range(N - 1):
                    kx[i, i + 1:] = xcoef(sched, "eps", ts[i], ts[i + 1:])
                prob = AllocProblem(t=ts, logsnr=sched.logsnr(ts), bucket=np.zeros(K, int), options=["q"],
                                    D=D[None], rho=np.array([rho]), Phi=Phi, kx=kx, L=np.zeros((N, N)),
                                    cost=np.array([1]), num_buckets=1, phi_at="end")
                preds.append(prob.J(tuple(range(N)), (0,)))
    p, m = np.log(np.array(preds)), np.log(np.array(meas))
    r2_log = 1 - ((m - p) ** 2).sum() / ((m - m.mean()) ** 2).sum()
    P, Mm = np.array(preds), np.array(meas)
    r2_lin = 1 - ((Mm - P) ** 2).sum() / ((Mm - Mm.mean()) ** 2).sum()
    print(f"injection toy: R2(log) = {r2_log:.4f}, R2(lin) = {r2_lin:.4f}, max rel err = {np.max(np.abs(P / Mm - 1)):.3%}")
    assert r2_log >= 0.95 and r2_lin >= 0.95


def test_parameterization_conversions_rf():
    """Delta_v converted to eps (alpha_t Delta_v) and x0 reproduces the measured eps- and x0-errors."""
    sched = RectifiedFlow()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 16, 8, 8, generator=g, dtype=torch.float64)
    v = torch.randn(x.shape, generator=g, dtype=torch.float64)
    dv = 0.05 * torch.randn(x.shape, generator=g, dtype=torch.float64)
    for t in (0.97, 0.6, 0.1):
        p, q = to_pred(v, x, t, sched, "v"), to_pred(v + dv, x, t, sched, "v")
        de = delta_to_eps(dv, t, sched, "v")
        assert torch.allclose(q.eps - p.eps, de, atol=1e-12)
        assert torch.allclose(q.x0 - p.x0, delta_eps_to_x0(de, t, sched), atol=1e-12)


@pytest.mark.skip(reason="needs the SD3.5-Medium checkpoint (gated; awaiting HF_TOKEN) - run tests/test_sd35_param.py once available")
def test_parameterization_sd35():
    pass
