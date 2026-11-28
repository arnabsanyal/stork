"""Measurer on a fake backbone (exact Gaussian denoiser): L, L3 (closed form) and Phi vs explicit computation."""
import numpy as np
import pytest
import torch

from bos.measure import Measurer, aggregate
from bos.solvers import Pred, VPDiscrete, dpmpp_2m_step, to_pred

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
C2 = 0.3


class FakeBackbone:
    param = "eps"
    latent_shape = (2, 4, 4)
    backbone = "fake"

    def __init__(self):
        self.sched = VPDiscrete.scaled_linear()

    def bucket(self, t):
        return min(int(t) // 100, 9)

    def encode(self, prompts):
        return {"c": torch.zeros(len(prompts), 1, device="cuda")}

    @staticmethod
    def take(cond, idx):
        return {k: v[idx] for k, v in cond.items()}

    def f(self, x, t, cond, option="fp"):
        a, s = float(self.sched.alpha(t)), float(self.sched.sigma(t))
        eps = s * x / (a * a * C2 + s * s) + 0.3 * torch.tanh(x)  # mildly nonlinear
        if option != "fp":
            k = {"chameleon_a8": 1.0, "mxfp6": 0.5, "mxfp4": 2.0}[option]
            eps = eps + 0.02 * k * torch.sin(3 * x + t / 100)
        return eps


def test_measurer_tables(tmp_path):
    bb = FakeBackbone()
    G = 10
    me = Measurer(bb, G=G, out_dir=str(tmp_path), phi_stride=3, n_rand_dirs=2)
    mp = me.main_pass([0, 1], ["a", "b"])
    out = me.sweep(0, 0, mp, do_lin=True, do_rand=True, do_optdir=True)
    ts, sched = me.ts, bb.sched
    X = mp["states"][:, 0].double()
    fp = lambda x, t: to_pred(bb.f(x.float().reshape(1, *bb.latent_shape), t, None, "fp").double(),
                              x.reshape(1, *bb.latent_shape).double(), t, sched, "eps")

    def ref_run(g, m):
        x = X[g].reshape(1, *bb.latent_shape)
        for k in range(g, m):
            p = fp(x, ts[k])
            s = ts[k + 1]
            x = p.x0 if float(sched.sigma(s)) == 0 else float(sched.alpha(s)) * p.x0 + float(sched.sigma(s)) * p.eps
        return x.reshape(-1)

    rng = np.random.default_rng(0)
    for _ in range(12):
        g = int(rng.integers(1, G - 1)); m = int(rng.integers(g + 1, G + 1)); p = int(rng.integers(0, g))
        r = ref_run(g, m)
        # Euler
        pg = fp(X[g], ts[g])
        s = ts[m]
        xe = pg.x0 if float(sched.sigma(s)) == 0 else float(sched.alpha(s)) * pg.x0 + float(sched.sigma(s)) * pg.eps
        assert np.isclose(np.sqrt(out["L2"][g, m]), float((xe.reshape(-1) - r).norm()), rtol=1e-4, atol=1e-6)
        # 2M with previous evaluation at the trajectory state X[p]
        pp = fp(X[p], ts[p])
        st = {"preds": [], "prev": (pp.x0, float(sched.logsnr(ts[g]) - sched.logsnr(ts[p])))}
        x2 = dpmpp_2m_step(X[g].reshape(1, *bb.latent_shape), ts[g], ts[m], lambda xx, tt: pg, st, sched)
        assert np.isclose(np.sqrt(out["L3"][p, g, m]), float((x2.reshape(-1) - r).norm()), rtol=1e-3, atol=1e-6), (p, g, m)
    assert np.allclose(np.diag(out["L2"][:, 1:]), 0, atol=1e-10)  # one-step reference == itself
    for k in ("phi/phi", "phi/lin", "phi/rand", "phi/opt:mxfp6"):
        assert np.all(np.isfinite(out[k])) and np.all(out[k] > 0)
    # the two etas agree for this smooth model (linearity)
    assert np.allclose(out["phi/phi"], out["phi/lin"], rtol=0.05)
    T = aggregate(str(tmp_path), me.options, ts, me.buckets, sched, str(tmp_path / "t.npz"))
    assert T["Phi"][-1] == 1.0 and T["L_trunc"].shape == (G + 1, G + 1)
    assert np.all(T["D_eps/mxfp4"] > T["D_eps/mxfp6"])
