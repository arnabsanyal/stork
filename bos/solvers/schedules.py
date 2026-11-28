"""Noise schedules: x_t = alpha(t) x0 + sigma(t) eps,.

All functions accept numpy arrays or floats and return float64 numpy values.
`t` is the model's native time: integer-valued index in [0, T-1] for discrete VP
models (SDXL, PixArt-alpha) and continuous t in [0, 1] for rectified flow (SD3.5).
The clean endpoint is represented by `t_clean` (alpha = 1, sigma = 0).
"""
from __future__ import annotations

import numpy as np


class Schedule:
    kind = "base"
    t_clean: float

    def logsnr(self, t):  # lambda = log(alpha / sigma)
        raise NotImplementedError

    def alpha(self, t):
        lam = np.asarray(self.logsnr(t), dtype=np.float64)
        return np.sqrt(_sigmoid(2 * lam))

    def sigma(self, t):
        lam = np.asarray(self.logsnr(t), dtype=np.float64)
        return np.sqrt(_sigmoid(-2 * lam))

    def sbar(self, t):  # sigma / alpha
        return np.exp(-np.asarray(self.logsnr(t), dtype=np.float64))

    def nu(self, t):  # alpha / sigma
        return np.exp(np.asarray(self.logsnr(t), dtype=np.float64))

    def snr(self, t):
        return np.exp(2 * np.asarray(self.logsnr(t), dtype=np.float64))

    def t_of_logsnr(self, lam):
        raise NotImplementedError


def _sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


class VPDiscrete(Schedule):
    """Discrete VP schedule from alphas_cumprod; log-SNR interpolated linearly in t."""
    kind = "vp"

    def __init__(self, alphas_cumprod):
        ac = np.asarray(alphas_cumprod, dtype=np.float64)
        self.T = len(ac)
        self._lam = 0.5 * (np.log(ac) - np.log1p(-ac))
        self.t_clean = -1.0  # sentinel: alpha=1, sigma=0
        self.t_max = float(self.T - 1)
        self.t_min = 0.0

    @classmethod
    def scaled_linear(cls, beta_start=0.00085, beta_end=0.012, T=1000):
        betas = np.linspace(beta_start**0.5, beta_end**0.5, T, dtype=np.float64) ** 2
        return cls(np.cumprod(1 - betas))

    @classmethod
    def linear(cls, beta_start=1e-4, beta_end=0.02, T=1000):
        betas = np.linspace(beta_start, beta_end, T, dtype=np.float64)
        return cls(np.cumprod(1 - betas))

    def logsnr(self, t):
        t = np.asarray(t, dtype=np.float64)
        out = np.interp(np.clip(t, 0, self.T - 1), np.arange(self.T), self._lam)
        return np.where(t < 0, np.inf, out)

    def t_of_logsnr(self, lam):
        # _lam is decreasing in t
        return np.interp(-np.asarray(lam, dtype=np.float64), -self._lam, np.arange(self.T, dtype=np.float64))


class VPCosine(Schedule):
    """Continuous VP cosine schedule on t in [0, 1] (tests and S2)."""
    kind = "vp"

    def __init__(self, s=0.008):
        self.s = s
        self.t_clean = 0.0
        self.t_max, self.t_min = 1.0, 0.0

    def _a2(self, t):
        f = lambda u: np.cos((u + self.s) / (1 + self.s) * np.pi / 2) ** 2
        return f(np.asarray(t, dtype=np.float64)) / f(0.0)

    def alpha(self, t):
        return np.sqrt(self._a2(t))

    def sigma(self, t):
        return np.sqrt(1 - self._a2(t))

    def logsnr(self, t):
        a2 = self._a2(t)
        with np.errstate(divide="ignore"):
            return 0.5 * (np.log(a2) - np.log1p(-a2))


class RectifiedFlow(Schedule):
    """x_t = (1 - t) x0 + t eps, t in [0, 1]; network time = 1000 t."""
    kind = "rf"

    def __init__(self):
        self.t_clean = 0.0
        self.t_max, self.t_min = 1.0, 0.0

    def alpha(self, t):
        return 1 - np.asarray(t, dtype=np.float64)

    def sigma(self, t):
        return np.asarray(t, dtype=np.float64) * 1.0

    def logsnr(self, t):
        t = np.asarray(t, dtype=np.float64)
        with np.errstate(divide="ignore"):
            return np.log1p(-t) - np.log(t)

    def sbar(self, t):
        t = np.asarray(t, dtype=np.float64)
        with np.errstate(divide="ignore"):
            return t / (1 - t)

    def t_of_logsnr(self, lam):
        return _sigmoid(-np.asarray(lam, dtype=np.float64))


def make_grid(sched: Schedule, G: int, lam_min=None, lam_max=None):
    """G evaluation points uniform in log-SNR, decreasing t, plus the clean terminal node.

    Returns t (G+1,) with t[G] = t_clean.
    """
    if lam_min is None:
        lam_min = float(sched.logsnr(sched.t_max))
    if lam_max is None:
        lam_max = float(sched.logsnr(sched.t_min))
    lam = np.linspace(lam_min, lam_max, G)
    t = sched.t_of_logsnr(lam)
    return np.concatenate([t, [sched.t_clean]])


def xcoef(sched: Schedule, param: str, t, s):
    """Exact x-space coefficient k with x_s(error) = k * Delta_param for a first-order step t -> s.

    eps-form (DDIM/Euler):   alpha_s * (sbar_t - sbar_s) = alpha_s sigma_t / alpha_t - sigma_s
    data form (x0):          sigma_s * (nu_s - nu_t)     = alpha_s - sigma_s alpha_t / sigma_t
    rectified-flow v:        t - s
    All three are finite at the clean endpoint, where the solver-coordinate stride is not.
    """
    if param == "v":
        assert sched.kind == "rf"
        return np.asarray(t, dtype=np.float64) - np.asarray(s, dtype=np.float64)
    a_t, s_t, a_s, s_s = sched.alpha(t), sched.sigma(t), sched.alpha(s), sched.sigma(s)
    if param == "eps":
        return a_s * s_t / a_t - s_s
    if param == "x0":
        return a_s - s_s * a_t / s_t
    raise ValueError(param)


def stride(sched: Schedule, form: str, t, s):
    """Step length a_i in the solver's own coordinate."""
    if form == "eps":
        return sched.sbar(t) - sched.sbar(s)
    if form == "x0":
        return sched.nu(s) - sched.nu(t)
    if form == "lambda":
        return sched.logsnr(s) - sched.logsnr(t)
    raise ValueError(form)
