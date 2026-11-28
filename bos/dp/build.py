"""Build an AllocProblem from a measured table (tables/{backbone}_{quantizer}_w{wbits}.npz)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from bos.dp import AllocProblem
from bos.solvers import SOLVER_FORM, EVALS_PER_STEP, RectifiedFlow, VPDiscrete, xcoef

SCHED = {"sdxl": lambda: VPDiscrete.scaled_linear(0.00085, 0.012, 1000),
         "pixart_alpha": lambda: VPDiscrete.linear(0.0001, 0.02, 1000),
         "sd35_medium": RectifiedFlow,
         **{k: (lambda: VPDiscrete.scaled_linear(0.00085, 0.012, 1000)) for k in ("sd15", "sd21b", "ds8", "rv51")}}

D_KEY = {"eps": "D_eps", "x0": "D_x0", "v": "D_native"}


def schedule_for(backbone: str):
    return SCHED[backbone]()


def solver_coord(sched, solver: str, ts):
    form = SOLVER_FORM[solver][0]
    if form == "eps":
        return -sched.sbar(ts)          # increasing along sampling (sbar(clean) = 0)
    if form == "x0":
        return sched.nu(ts)              # inf at the clean node; handled by mm_dp's init
    return sched.logsnr(ts)


def build_problem(T: dict, backbone: str, solver: str, options: Sequence[str], cost_int: Sequence[int],
                  phi_at: str = "end", rho_bar_mode: str = "max", D_override: Optional[np.ndarray] = None,
                  zero_quant: bool = False, use_phi: bool = True, use_trunc: bool = True,
                  rho_override: Optional[float] = None, Phi_key: str = "Phi") -> AllocProblem:
    sched = schedule_for(backbone)
    ts = np.asarray(T["grid_t"], dtype=float)
    N = len(ts)
    G = N - 1
    param = SOLVER_FORM[solver][1]
    if solver == "ancestral":
        param = "x0"
    kx = np.zeros((N, N))
    for i in range(N - 1):
        kx[i, i + 1:] = xcoef(sched, param, ts[i], ts[i + 1:])
    D = np.stack([np.asarray(T[f"{D_KEY[param]}/{o}"], dtype=float) for o in options])
    if D_override is not None:
        D = np.asarray(D_override, dtype=float)
    if zero_quant:
        D = np.zeros_like(D)
    rho = np.array([float(T[f"rho_bar/{o}"]) for o in options])
    if rho_override is not None:
        rho = np.full_like(rho, rho_override)
    R = np.stack([np.asarray(T[f"R/{o}"]) for o in options]) if f"R/{options[0]}" in T else None
    Phi = np.asarray(T[Phi_key], dtype=float) if (use_phi and Phi_key in T) else np.ones(N)
    L = np.asarray(T["L_trunc"], dtype=float) if (use_trunc and "L_trunc" in T) else np.zeros((N, N))
    L3 = np.asarray(T["L3_trunc"], dtype=float) if (use_trunc and "L3_trunc" in T and solver == "dpmpp_2m") else None
    return AllocProblem(t=ts, logsnr=sched.logsnr(ts), bucket=np.asarray(T["bucket"], dtype=int),
                        options=list(options), D=D, rho=rho, Phi=Phi, L=L, kx=kx,
                        cost=np.asarray(cost_int, dtype=int), solver=solver,
                        evals_per_step=EVALS_PER_STEP[solver], phi_at=phi_at, rho_bar_mode=rho_bar_mode,
                        R=R, L3=L3, num_buckets=10)


def load_table(path: str) -> dict:
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}
