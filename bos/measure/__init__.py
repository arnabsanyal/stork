"""Lockstep measurement pass: D, kurt4, bias, R, rho_adj, Phi, L_trunc (+ 2M L3).

Per prompt:
  main   : quantized (traj_option) dense trajectory on the grid; at every state x_g the FP
           network and every option are evaluated on the same input; Delta stored in eps and
           x0 (fp16, one file per prompt) plus per-prompt sufficient statistics.
  sweep  : (first n_phi prompts) FP reference runs from every trajectory state x_g through the
           dense grid (truncation tables), and FP runs from perturbed states x_g + dx with dx
           along the measured Delta (Phi). All runs that sit at the same grid time are batched.
Every quantity is in x-space; norms go through bos.utils.inner.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from bos.solvers import Pred, delta_eps_to_x0, delta_to_eps, make_grid, to_pred
from bos.utils import inner, sqnorm


def _ddim_jump(x, t, s, eps, x0, sched):
    """Deterministic first-order (DDIM == data-form Euler == RF Euler, L1) step t -> s."""
    a_s, s_s = float(sched.alpha(s)), float(sched.sigma(s))
    if s_s == 0.0:
        return x0.clone()
    return a_s * x0 + s_s * eps


class Measurer:
    def __init__(self, bb, G=100, options=("chameleon_a8", "mxfp6", "mxfp4"), traj_option="chameleon_a8",
                 out_dir="data/measure/x", phi_stride=4, etas=(1e-2, 1e-3), n_rand_dirs=8,
                 n_lin=4, n_rand=2, n_optdir=4, chunk=8, save_deltas=True, ts=None):
        self.bb, self.G = bb, G
        self.options = list(options)
        self.traj_option = traj_option
        self.out = out_dir
        self.phi_stride, self.etas = phi_stride, etas
        self.n_rand_dirs, self.n_lin, self.n_rand, self.n_optdir = n_rand_dirs, n_lin, n_rand, n_optdir
        self.chunk = chunk
        self.save_deltas = save_deltas
        self.sched = bb.sched
        # (G+1,), ts[G] = clean; `ts` overrides the grid with any schedule (S4: kernel across schedules)
        self.ts = make_grid(self.sched, G) if ts is None else np.asarray(ts, dtype=float)
        self.G = G = len(self.ts) - 1
        self.buckets = np.array([bb.bucket(t) for t in self.ts[:-1]])
        for d in ("deltas", "stats", "sweep"):
            os.makedirs(os.path.join(out_dir, d), exist_ok=True)

    def pred(self, x, t, cond, option):
        nat = self.bb.f(x, t, cond, option)
        return to_pred(nat.float(), x.float(), t, self.sched, self.bb.param)

    # ================================================================== main pass
    @torch.no_grad()
    def main_pass(self, idxs: List[int], prompts: List[str]):
        bb, G, ts, O = self.bb, self.G, self.ts, len(self.options)
        P = len(idxs)
        cond = bb.encode(prompts)
        x = torch.stack([torch.randn(bb.latent_shape, generator=torch.Generator(device="cuda").manual_seed(i),
                                     device="cuda") for i in idxs]).float()
        d = x[0].numel()
        states = torch.empty((G, P, d), device="cuda")
        eps_fp = torch.empty((G, P, d), device="cuda")
        x0_fp = torch.empty((G, P, d), device="cuda")
        De = torch.empty((O, G, P, d), device="cuda")            # Delta in eps
        Dn = torch.empty((O, G, P), device="cuda", dtype=torch.float64)  # ||Delta_native||^2
        for g in range(G):
            t, s = float(ts[g]), float(ts[g + 1])
            states[g] = x.reshape(P, -1)
            pf = self.pred(x, t, cond, "fp")
            eps_fp[g], x0_fp[g] = pf.eps.reshape(P, -1), pf.x0.reshape(P, -1)
            ptraj = None
            for k, o in enumerate(self.options):
                pq = self.pred(x, t, cond, o)
                dn = (pq.native.float() - pf.native.float())
                Dn[k, g] = sqnorm(dn)
                De[k, g] = delta_to_eps(dn, t, self.sched, bb.param).reshape(P, -1)
                if o == self.traj_option:
                    ptraj = pq
            if ptraj is None:
                ptraj = self.pred(x, t, cond, self.traj_option)
            x = _ddim_jump(x, t, s, ptraj.eps.float(), ptraj.x0.float(), self.sched)
        # ---------------- per-prompt statistics (float64)
        k0 = torch.tensor([float(self.sched.sigma(t) / self.sched.alpha(t)) for t in ts[:-1]],
                          device="cuda", dtype=torch.float64)    # |Delta_x0| = (sigma/alpha)|Delta_eps|
        for p, (i, cap) in enumerate(zip(idxs, prompts)):
            st = {}
            for k, o in enumerate(self.options):
                dp = De[k, :, p].double()                         # (G, d)
                sq = (dp * dp).sum(1)
                st[f"sq_eps/{o}"] = sq.cpu().numpy()
                st[f"sq_x0/{o}"] = (sq * k0**2).cpu().numpy()
                st[f"sq_native/{o}"] = Dn[k, :, p].cpu().numpy()
                st[f"gram/{o}"] = (dp @ dp.T).cpu().numpy()
            a8 = self.options.index(self.traj_option) if self.traj_option in self.options else 0
            for k, o in enumerate(self.options):
                if k == a8:
                    continue
                u, v = De[a8, :, p].double(), De[k, :, p].double()
                st[f"cos_vs_a8/{o}"] = ((u * v).sum(1) / (u.norm(dim=1) * v.norm(dim=1) + 1e-30)).cpu().numpy()
            st["state_sq"] = (states[:, p].double() ** 2).sum(1).cpu().numpy()
            np.savez(os.path.join(self.out, "stats", f"{i}.npz"), **st)
            if self.save_deltas:
                sh = (G, *bb.latent_shape)
                np.savez(os.path.join(self.out, "deltas", f"{i}.npz"),
                         eps=np.stack([De[k, :, p].reshape(sh).half().cpu().numpy() for k in range(O)]),
                         x0=np.stack([(De[k, :, p] * (-k0[:, None]).float()).reshape(sh).half().cpu().numpy()
                                      for k in range(O)]))
        return dict(states=states, eps_fp=eps_fp, x0_fp=x0_fp, De=De, cond=cond)

    # ================================================================== sweep (Phi, truncation)
    @torch.no_grad()
    def sweep(self, i: int, p: int, mp: dict, do_lin: bool, do_rand: bool, do_optdir: bool):
        """FP reference + perturbed runs for prompt slot p of the last main pass (global index i)."""
        bb, G, ts, sched = self.bb, self.G, self.ts, self.sched
        N = G + 1
        X = mp["states"][:, p].double()             # (G, d)
        EPS, X0 = mp["eps_fp"][:, p].double(), mp["x0_fp"][:, p].double()
        cond1 = bb.take(mp["cond"], [p])
        d = X.shape[1]
        a8 = self.options.index(self.traj_option)
        # --- runs: (start g, kind, direction index); kind 0 = reference (unperturbed)
        runs = [(g, "ref", -1, 0.0) for g in range(G)]
        starts = sorted(set(range(0, G, self.phi_stride)) | {G - 1})
        gen = torch.Generator(device="cuda").manual_seed(10_000_019 + i)
        dirs = {}
        for g in starts:
            runs.append((g, "phi", a8, self.etas[0]))
            if do_lin:
                for e in self.etas[1:]:
                    runs.append((g, "lin", a8, e))
            if do_optdir:
                for k, o in enumerate(self.options):
                    if k != a8:
                        runs.append((g, f"opt:{o}", k, self.etas[0]))
            if do_rand:
                for r in range(self.n_rand_dirs):
                    dirs[(g, r)] = torch.randn(d, generator=gen, device="cuda", dtype=torch.float64)
                    runs.append((g, "rand", r, self.etas[0]))
        R = len(runs)
        Y = torch.zeros((R, d), device="cuda", dtype=torch.float64)
        dx_norm = np.zeros(R)
        for r, (g, kind, k, eta) in enumerate(runs):
            if kind == "ref":
                Y[r] = X[g]
                continue
            v = dirs[(g, k)] if kind == "rand" else mp["De"][k, g, p].double()
            v = v / v.norm()
            dx = eta * X[g].norm() * v
            Y[r] = X[g] + dx
            dx_norm[r] = float(dx.norm())
        start = np.array([g for g, *_ in runs])
        ref_of = {g: r for r, (g, kind, *_) in enumerate(runs) if kind == "ref"}
        L2 = np.zeros((N, N))
        L3 = np.zeros((N + 1, N, N))
        lam = sched.logsnr(ts)
        gramX0 = (X0 @ X0.T)                          # (G, G)
        nX0 = torch.diagonal(gramX0)
        for m in range(G):                            # evaluate at time index m, step to m+1
            t, s = float(ts[m]), float(ts[m + 1])
            act = np.nonzero(start <= m)[0]
            if len(act) == 0:
                continue
            eps_m = torch.empty((len(act), d), device="cuda", dtype=torch.float64)
            x0_m = torch.empty_like(eps_m)
            need = []
            for j, r in enumerate(act):
                if runs[r][1] == "ref" and start[r] == m:   # FP pred at x_m is known from the main pass
                    eps_m[j], x0_m[j] = EPS[m], X0[m]
                else:
                    need.append(j)
            if need:
                yy = Y[act[need]].float().reshape(len(need), *bb.latent_shape)
                cc = bb.take(cond1, [0] * len(need))
                pr = self.pred(yy, t, cc, "fp")
                eps_m[need] = pr.eps.reshape(len(need), -1).double()
                x0_m[need] = pr.x0.reshape(len(need), -1).double()
            Y[act] = _ddim_jump(Y[act], t, s, eps_m, x0_m, sched)
            # ---- truncation: Euler jump from every earlier trajectory state to m+1 vs its reference
            gs = np.arange(0, m + 1)
            refr = torch.as_tensor([ref_of[g] for g in gs], device="cuda")
            a_s, s_s = float(sched.alpha(s)), float(sched.sigma(s))
            if s_s == 0.0:
                Xe = X0[gs]
            else:
                Xe = a_s * X0[gs] + s_s * EPS[gs]
            E1 = Xe - Y[refr]                          # (n_g, d)
            e1sq = (E1 * E1).sum(1)
            L2[gs, m + 1] += e1sq.cpu().numpy()
            # ---- 2M: x_2m - ref = E1 + c w (x0_g - x0_p),  c = h/(2 h_prev),  w = -alpha_s expm1(-h)
            if s_s == 0.0:
                L3[:, gs, m + 1] += e1sq.cpu().numpy()[None, :]   # clean step is first order
            else:
                IP = E1 @ X0.T                         # (n_g, G): <E1, x0_p>
                h = lam[m + 1] - lam[gs]               # (n_g,)
                w = -a_s * np.expm1(-h)
                L3[N, 0, m + 1] += float(e1sq[0])      # first step: no previous evaluation
                for jg, g in enumerate(gs):
                    if g == 0:
                        continue
                    ps = np.arange(g)
                    c = h[jg] / (2 * (lam[g] - lam[ps]))
                    ip_g = IP[jg, g]
                    dnorm = nX0[g] + nX0[ps] - 2 * gramX0[g, ps]
                    val = e1sq[jg] + 2 * torch.as_tensor(c * w[jg], device="cuda") * (ip_g - IP[jg, ps]) \
                        + torch.as_tensor((c * w[jg]) ** 2, device="cuda") * dnorm
                    L3[ps, g, m + 1] += val.clamp(min=0).cpu().numpy()
        # ---- Phi = ||dx_0|| / ||dx|| against the reference run from the same start
        phi = {}
        for r, (g, kind, k, eta) in enumerate(runs):
            if kind == "ref":
                continue
            gain = float((Y[r] - Y[ref_of[g]]).norm()) / dx_norm[r]
            phi.setdefault(kind, {}).setdefault(g, []).append(gain)
        out = dict(L2=L2, L3=L3, starts=np.array(starts))
        for kind, dct in phi.items():
            out[f"phi/{kind}"] = np.array([np.mean(dct[g]) if g in dct else np.nan for g in starts])
        np.savez(os.path.join(self.out, "sweep", f"{i}.npz"), **out)
        return out


# ====================================================================== aggregation
def aggregate(meas_dir: str, options: List[str], ts: np.ndarray, buckets: np.ndarray, sched, out_path: str,
              bias: bool = True):
    """Combine per-prompt files into tables/{...}.npz."""
    sdir = os.path.join(meas_dir, "stats")
    ids = sorted(int(f[:-4]) for f in os.listdir(sdir) if f.endswith(".npz"))
    G = len(ts) - 1
    N = G + 1
    T = {"grid_t": ts, "grid_logsnr": sched.logsnr(ts), "bucket": buckets, "options": np.array(options),
         "n_prompts": len(ids)}
    for o in options:
        sq = np.stack([np.load(os.path.join(sdir, f"{i}.npz"))[f"sq_eps/{o}"] for i in ids])   # (n, G)
        sqx = np.stack([np.load(os.path.join(sdir, f"{i}.npz"))[f"sq_x0/{o}"] for i in ids])
        sqn = np.stack([np.load(os.path.join(sdir, f"{i}.npz"))[f"sq_native/{o}"] for i in ids])
        T[f"D_eps/{o}"] = sq.mean(0)
        T[f"D_x0/{o}"] = sqx.mean(0)
        T[f"D_native/{o}"] = sqn.mean(0)
        T[f"kurt4/{o}"] = (sq**2).mean(0) / sq.mean(0) ** 2
        grams = [np.load(os.path.join(sdir, f"{i}.npz"))[f"gram/{o}"] for i in ids]
        Rs = []
        for Gm in grams:
            dg = np.sqrt(np.clip(np.diag(Gm), 1e-300, None))
            Rs.append(Gm / np.outer(dg, dg))
        T[f"R/{o}"] = np.mean(Rs, 0)                                 # per prompt, then averaged
        Gp = np.mean(grams, 0)
        dg = np.sqrt(np.diag(Gp))
        T[f"R_pooled/{o}"] = Gp / np.outer(dg, dg)
        T[f"rho_adj/{o}"] = np.array([T[f"R/{o}"][g, g + 1] for g in range(G - 1)] + [np.nan])
        off = ~np.eye(G, dtype=bool)
        T[f"rho_bar/{o}"] = float(T[f"R/{o}"][off].mean())
        cos = [np.load(os.path.join(sdir, f"{i}.npz")).get(f"cos_vs_a8/{o}") for i in ids]
        if cos[0] is not None:
            T[f"cos_vs_a8/{o}"] = np.mean(cos, 0)
    T["state_sq"] = np.mean([np.load(os.path.join(sdir, f"{i}.npz"))["state_sq"] for i in ids], 0)
    # bias from stored deltas: ||E Delta||^2 / E||Delta||^2 per grid point, per-bucket mean vectors
    ddir = os.path.join(meas_dir, "deltas")
    dids = [i for i in ids if os.path.exists(os.path.join(ddir, f"{i}.npz"))]
    if bias and dids:
        s1 = None
        for i in dids:
            e = np.load(os.path.join(ddir, f"{i}.npz"))["eps"].astype(np.float64)  # (O, G, C, H, W)
            s1 = e if s1 is None else s1 + e
        n = len(dids)
        mean = s1 / n
        for k, o in enumerate(options):
            # unbiased ||E Delta||^2: E||mean||^2 = ||mu||^2 + tr(Sigma)/n  (fp16-stored deltas)
            e2 = np.mean([np.load(os.path.join(sdir, f"{i}.npz"))[f"sq_eps/{o}"] for i in dids], 0)
            b2_plug = (mean[k].reshape(G, -1) ** 2).sum(1)
            b2 = (n * b2_plug - e2) / (n - 1) if n > 1 else b2_plug
            T[f"bias_sq_eps_plugin/{o}"] = b2_plug
            T[f"bias_sq_eps/{o}"] = b2
            T[f"bias_frac/{o}"] = b2 / T[f"D_eps/{o}"]
            T[f"bucket_bias_eps/{o}"] = np.stack([mean[k][buckets == b].mean(0) if (buckets == b).any()
                                                  else np.zeros(mean.shape[2:]) for b in range(10)]).astype(np.float32)
    # sweep tables
    wdir = os.path.join(meas_dir, "sweep")
    wids = sorted(int(f[:-4]) for f in os.listdir(wdir) if f.endswith(".npz")) if os.path.isdir(wdir) else []
    if wids:
        S = [np.load(os.path.join(wdir, f"{i}.npz")) for i in wids]
        T["n_sweep_prompts"] = len(wids)
        T["L_trunc"] = np.sqrt(np.mean([s["L2"] for s in S], 0))
        T["L3_trunc"] = np.sqrt(np.mean([s["L3"] for s in S], 0))
        starts = S[0]["starts"]
        T["phi_starts"] = starts
        for key in S[0].files:
            if key.startswith("phi/"):
                vals = np.array([s[key] for s in S if key in s.files])
                T[key + "_at_starts"] = np.nanmean(vals, 0)
                T[key + "_n"] = len(vals)
                # log-linear interpolation onto every grid node; Phi = 1 at the clean terminal
                xs = np.concatenate([starts, [G]])
                ys = np.concatenate([np.log(np.nanmean(vals, 0)), [0.0]])
                T[key.replace("phi/", "Phi_")] = np.exp(np.interp(np.arange(N), xs, ys))
        T["Phi"] = T["Phi_phi"]
    np.savez(out_path, **T)
    return T
