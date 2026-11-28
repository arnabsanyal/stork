"""Deterministic and ancestral solvers.

Every solver step has the signature `step(x, t, s, f, state)`; `f(x, t)` returns a
`Pred` (eps, x0 and the native output). Steps never assume a 4-D latent.

Forms: ddim / rf_euler are the eps-form Euler step (identical by L1);
dpmpp_2m is the data-form multistep; dpm2 is the eps-form midpoint method;
ancestral is the DDPM posterior sampler (S2 only).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch

from .schedules import Schedule, VPDiscrete, VPCosine, RectifiedFlow, make_grid, xcoef, stride  # noqa: F401


@dataclass
class Pred:
    eps: torch.Tensor
    x0: torch.Tensor
    native: torch.Tensor


def to_pred(native: torch.Tensor, x: torch.Tensor, t: float, sched: Schedule, param: str) -> Pred:
    """Convert the network's native output (eps, x0 or rectified-flow v) to eps and x0."""
    xf, nf = x.double(), native.double()
    if param == "eps":
        a, s = float(sched.alpha(t)), float(sched.sigma(t))
        eps = nf
        x0 = (xf - s * eps) / a
    elif param == "x0":
        a, s = float(sched.alpha(t)), float(sched.sigma(t))
        x0 = nf
        eps = (xf - a * x0) / s
    elif param == "v":  # rectified flow: v = eps - x0
        x0 = xf - t * nf
        eps = xf + (1 - t) * nf
    else:
        raise ValueError(param)
    return Pred(eps=eps.to(x.dtype), x0=x0.to(x.dtype), native=native)


def delta_to_eps(delta_native, t, sched: Schedule, param: str):
    """Delta_eps from a native-parameterization Delta (eq. conv): Delta_eps = alpha_t Delta_v (RF)."""
    if param == "eps":
        return delta_native
    if param == "v":
        return float(sched.alpha(t)) * delta_native
    if param == "x0":
        return -float(sched.alpha(t) / sched.sigma(t)) * delta_native
    raise ValueError(param)


def delta_eps_to_x0(delta_eps, t, sched: Schedule):
    """Delta_x0 = -(sigma_t / alpha_t) Delta_eps."""
    return -float(sched.sigma(t) / sched.alpha(t)) * delta_eps


def _is_clean(sched, s):
    return float(sched.sigma(s)) == 0.0


# ------------------------------------------------------------------ steps
def ddim_step(x, t, s, f, state, sched: Schedule):
    p = f(x, t)
    state["preds"].append((t, p))
    if _is_clean(sched, s):
        return p.x0.to(x.dtype)
    a_s, s_s = float(sched.alpha(s)), float(sched.sigma(s))
    return (a_s * p.x0.double() + s_s * p.eps.double()).to(x.dtype)


def rf_euler_step(x, t, s, f, state, sched: Schedule):
    """x_s = x_t - (t - s) v. Equals DDIM by L1."""
    p = f(x, t)
    state["preds"].append((t, p))
    v = p.native.double()
    return (x.double() - (t - s) * v).to(x.dtype)


def dpmpp_2m_step(x, t, s, f, state, sched: Schedule):
    """DPM-Solver++(2M), data form. First step and the clean terminal step are first order."""
    p = f(x, t)
    state["preds"].append((t, p))
    if _is_clean(sched, s):
        return p.x0.to(x.dtype)
    lam_t, lam_s = float(sched.logsnr(t)), float(sched.logsnr(s))
    h = lam_s - lam_t
    prev = state.get("prev")  # (x0_prev, h_prev)
    if prev is None:
        D = p.x0.double()
    else:
        r = prev[1] / h
        c = 1.0 / (2 * r)
        D = (1 + c) * p.x0.double() - c * prev[0].double()
    state["prev"] = (p.x0, h)
    s_t, s_s, a_s = float(sched.sigma(t)), float(sched.sigma(s)), float(sched.alpha(s))
    return ((s_s / s_t) * x.double() - a_s * np.expm1(-h) * D).to(x.dtype)


def dpm2_step(x, t, s, f, state, sched: Schedule, t_mid: Optional[float] = None):
    """DPM-Solver-2 (midpoint in lambda), eps-form. Clean terminal step falls back to DDIM."""
    if _is_clean(sched, s):
        return ddim_step(x, t, s, f, state, sched)
    if t_mid is None:
        t_mid = float(sched.t_of_logsnr(0.5 * (sched.logsnr(t) + sched.logsnr(s))))
    p = f(x, t)
    state["preds"].append((t, p))
    a_m, s_m = float(sched.alpha(t_mid)), float(sched.sigma(t_mid))
    x_m = (a_m * p.x0.double() + s_m * p.eps.double()).to(x.dtype)
    pm = f(x_m, t_mid)
    state["preds"].append((t_mid, pm))
    a_t, a_s = float(sched.alpha(t)), float(sched.alpha(s))
    sb = float(sched.sbar(t) - sched.sbar(s))
    return (a_s * (x.double() / a_t - sb * pm.eps.double())).to(x.dtype)


def ancestral_step(x, t, s, f, state, sched: Schedule, generator=None):
    """DDPM posterior q(x_s | x_t, x0_hat) sample; deterministic posterior mean at the clean step."""
    p = f(x, t)
    state["preds"].append((t, p))
    if _is_clean(sched, s):
        return p.x0.to(x.dtype)
    a_t, s_t, a_s, s_s = (float(v) for v in (sched.alpha(t), sched.sigma(t), sched.alpha(s), sched.sigma(s)))
    a_ts = a_t / a_s
    s2_ts = s_t**2 - a_ts**2 * s_s**2
    A = a_ts * s_s**2 / s_t**2
    B = a_s * s2_ts / s_t**2
    var = s2_ts * s_s**2 / s_t**2
    z = torch.randn(x.shape, generator=generator, device=x.device, dtype=torch.float64)
    return (A * x.double() + B * p.x0.double() + var**0.5 * z).to(x.dtype)


STEPS = {"ddim": ddim_step, "euler": ddim_step, "rf_euler": rf_euler_step,
         "dpmpp_2m": dpmpp_2m_step, "dpm2": dpm2_step, "ancestral": ancestral_step}

# coordinate form and the parameterization whose Delta the solver consumes
SOLVER_FORM = {"ddim": ("eps", "eps"), "euler": ("eps", "eps"), "rf_euler": ("eps", "v"),
               "dpm2": ("eps", "eps"), "dpmpp_2m": ("x0", "x0"), "ancestral": ("lambda", "x0")}
EVALS_PER_STEP = {"ddim": 1, "euler": 1, "rf_euler": 1, "dpm2": 2, "dpmpp_2m": 1, "ancestral": 1}


def sample(x, ts, f, solver: str, sched: Schedule, callback: Optional[Callable] = None, **kw):
    """Run `solver` along decreasing times `ts` (last may be t_clean). Returns (x_final, state).

    `f(x, t, step_index)` is called with the step index so wrappers can switch options per call.
    `callback(i, t, s, x_t, x_s, state)` fires after each step.
    """
    step = STEPS[solver]
    state = {"preds": []}
    for i in range(len(ts) - 1):
        t, s = float(ts[i]), float(ts[i + 1])
        fi = lambda xx, tt, _i=i: f(xx, tt, _i)
        x_new = step(x, t, s, fi, state, sched, **kw)
        if callback is not None:
            callback(i, t, s, x, x_new, state)
        x = x_new
    return x, state
