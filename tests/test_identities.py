"""Ports of verify.py (L1, T1, T4, T7, T11, T15a) plus checks against bos.solvers."""
import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar

from bos.solvers import (RectifiedFlow, VPCosine, VPDiscrete, Pred, ddim_step, dpmpp_2m_step,
                         rf_euler_step, to_pred)

rng = np.random.default_rng(0)


def vp_cosine(t, s=0.008):
    f = lambda u: np.cos((u + s) / (1 + s) * np.pi / 2) ** 2
    a2 = f(t) / f(0.0)
    return np.sqrt(a2), np.sqrt(1 - a2)


def snr(t):
    a, s = vp_cosine(t)
    return a**2 / s**2


# ------------------------------------------------------------------ L1
def test_L1_numpy():
    d = 4096
    x_t, v_hat = rng.standard_normal(d), rng.standard_normal(d)
    t, s = 0.73, 0.41
    x0_hat = x_t - t * v_hat
    eps_hat = x_t + (1 - t) * v_hat
    rf = x_t - (t - s) * v_hat
    sbar = lambda u: u / (1 - u)
    ddim_eps = (1 - s) * (x_t / (1 - t) - (sbar(t) - sbar(s)) * eps_hat)
    nu = lambda u: (1 - u) / u
    ddim_x0 = s * (x_t / t + (nu(s) - nu(t)) * x0_hat)
    assert max(np.abs(rf - ddim_eps).max(), np.abs(rf - ddim_x0).max()) < 1e-6


def test_L1_bos_solvers_fp32():
    """bos ddim_step on the RF schedule == bos rf_euler_step, fp32, max abs diff < 1e-6."""
    sched = RectifiedFlow()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 4, 16, 16, generator=g)
    v = torch.randn(2, 4, 16, 16, generator=g)
    for t, s in [(0.73, 0.41), (0.99, 0.5), (0.3, 0.0)]:
        f = lambda xx, tt: to_pred(v, xx, tt, sched, "v")
        a = ddim_step(x, t, s, f, {"preds": []}, sched)
        b = rf_euler_step(x, t, s, f, {"preds": []}, sched)
        assert (a - b).abs().max().item() < 1e-6


# ------------------------------------------------------------------ T1
def _kl_direct(a_t, s_t, a_s, s_s, x0, x0_hat):
    a_ts = a_t / a_s
    s2_ts = s_t**2 - a_ts**2 * s_s**2
    B = a_s * s2_ts / s_t**2
    var = s2_ts * s_s**2 / s_t**2
    return B**2 * np.sum((x0 - x0_hat) ** 2) / (2 * var)


def test_T1_vp_cosine():
    d = 512
    t, s = 0.62, 0.35
    a_t, s_t = vp_cosine(t); a_s, s_s = vp_cosine(s)
    x0 = rng.standard_normal(d); x0_hat = x0 + 0.3 * rng.standard_normal(d)
    kl = _kl_direct(a_t, s_t, a_s, s_s, x0, x0_hat)
    assert np.isclose(kl, 0.5 * (snr(s) - snr(t)) * np.sum((x0 - x0_hat) ** 2), rtol=1e-10)
    h = 0.5 * np.log(snr(s)) - 0.5 * np.log(snr(t))
    eps_err = (a_t / s_t) * (x0 - x0_hat)
    assert np.isclose(kl, 0.5 * np.expm1(2 * h) * np.sum(eps_err**2), rtol=1e-10)


def test_T1_ddpm_checkpoint():
    """T1 with real network predictions (google/ddpm-cifar10-32, linear-beta VP, from the HF cache)."""
    diffusers = pytest.importorskip("diffusers")
    try:
        unet = diffusers.UNet2DModel.from_pretrained("google/ddpm-cifar10-32", local_files_only=True)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"checkpoint unavailable: {e}")
    sched = VPDiscrete.linear()
    g = torch.Generator().manual_seed(0)
    x0 = torch.rand(4, 3, 32, 32, generator=g) * 2 - 1
    for t, s in [(600, 350), (900, 100), (50, 10)]:
        a_t, s_t, a_s, s_s = (float(v) for v in (sched.alpha(t), sched.sigma(t), sched.alpha(s), sched.sigma(s)))
        eps = torch.randn(x0.shape, generator=g)
        xt = a_t * x0 + s_t * eps
        with torch.no_grad():
            eps_hat = unet(xt, t).sample
        x0_hat = ((xt - s_t * eps_hat) / a_t).double().numpy()
        x0n = x0.double().numpy()
        kl = _kl_direct(a_t, s_t, a_s, s_s, x0n, x0_hat)
        form = 0.5 * (float(sched.snr(s)) - float(sched.snr(t))) * np.sum((x0n - x0_hat) ** 2)
        assert np.isclose(kl, form, rtol=1e-9), (t, s, kl, form)


# ------------------------------------------------------------------ T4
def test_T4():
    h = np.linspace(1e-4, 3, 3000)
    assert np.all(0.5 * (np.exp(2 * h) - 1 - 2 * h) >= h**2)


# ------------------------------------------------------------------ T7
def random_corr(n):
    A = rng.standard_normal((n, n + rng.integers(0, 4)))
    C = A @ A.T
    dd = np.sqrt(np.diag(C))
    return C / np.outer(dd, dd)


def test_T7_bounds():
    for _ in range(2000):
        n = int(rng.integers(2, 12))
        R = random_corr(n)
        v = rng.random(n)
        off = R[~np.eye(n, dtype=bool)]
        q = v @ R @ v
        S1, S2 = v.sum(), (v**2).sum()
        lo = (1 - off.min()) * S2 + off.min() * S1**2
        hi = (1 - off.max()) * S2 + off.max() * S1**2
        assert lo - 1e-10 <= q <= hi + 1e-10


def test_T7_identity_samples():
    n, m = 6, 200000
    Rm = random_corr(n)
    L = np.linalg.cholesky(Rm + 1e-12 * np.eye(n))
    z = rng.standard_normal((m, n)) @ L.T
    v = rng.random(n) + 0.1
    emp = np.mean((z * v).sum(1) ** 2)
    pred = v @ (L @ L.T) @ v
    assert abs(emp - pred) / pred < 0.02


# ------------------------------------------------------------------ T11
def test_T11_formula():
    for c in (0.25, 0.5, 1.0):
        for rho in (0.0, 0.5, 1.0):
            beta = np.array([1 + c, -c])
            R = np.array([[1, rho], [rho, 1]])
            assert np.isclose(beta @ R @ beta, 1 + 2 * c * (1 + c) * (1 - rho))


def test_T11_bos_2m_weights():
    """The bos 2M step injects (1+c) Delta_i - c Delta_{i-1} with c = 1/(2r): check against the solver."""
    sched = VPCosine()
    shape = (1, 64)
    g = torch.Generator().manual_seed(1)
    x0a = torch.randn(shape, generator=g, dtype=torch.float64)
    x0b = torch.randn(shape, generator=g, dtype=torch.float64)
    d1 = torch.randn(shape, generator=g, dtype=torch.float64)
    d0 = torch.randn(shape, generator=g, dtype=torch.float64)
    ts = [0.8, 0.6, 0.45]

    def run(deltas):
        x = torch.zeros(shape, dtype=torch.float64)
        st = {"preds": []}
        outs = [x0a, x0b]
        for k in range(2):
            out = outs[k] + deltas[k]
            f = lambda xx, tt, o=out: Pred(eps=(xx - float(sched.alpha(tt)) * o) / float(sched.sigma(tt)), x0=o, native=o)
            x = dpmpp_2m_step(x, ts[k], ts[k + 1], f, st, sched)
        return x

    base = run([0 * d0, 0 * d1])
    pert = run([d0, d1])
    lam = sched.logsnr(np.array(ts))
    h0, h1 = lam[1] - lam[0], lam[2] - lam[1]
    c = h1 / (2 * h0)
    # x-space coefficient of D in the second step, and propagation of the first step's error
    s0, s1, s2 = (float(sched.sigma(t)) for t in ts)
    a2 = float(sched.alpha(ts[2]))
    k2 = -a2 * np.expm1(-h1)
    k1 = -float(sched.alpha(ts[1])) * np.expm1(-h0)
    pred = (s2 / s1) * k1 * d0 + k2 * ((1 + c) * d1 - c * d0)
    assert torch.allclose(pert - base, pred, atol=1e-10)


# ------------------------------------------------------------------ T15a
def test_T15a():
    k, C = 1, 40.0
    D = lambda b: 2.0 ** (-2 * b)
    E = lambda b: (C / b) ** (-(2 * k + 1)) + D(b) / (C / b)
    b = minimize_scalar(E, bounds=(1, 16), method="bounded", options={"xatol": 1e-12}).x
    n = C / b
    Tt, Tq = n ** (-(2 * k + 1)), D(b) / n
    share = Tq / ((2 * k + 1) * Tt + Tq)
    assert np.isclose(share, (1 / b) / (2 * np.log(2)), rtol=1e-4)


def test_T15a_bos_elasticities():
    """bos.cost.elasticities recovers eps_c = p/b and eps_D = 2 ln 2 on a power-law menu."""
    from bos.cost import elasticities
    bits = [4.0, 4.001]
    out = elasticities(bits, [b**1 for b in bits], [2.0 ** (-2 * b) for b in bits])[0]
    assert np.isclose(out["eps_D"], 2 * np.log(2), rtol=1e-6)
    assert np.isclose(out["eps_c"], 1 / out["b_mid"], rtol=1e-4)
