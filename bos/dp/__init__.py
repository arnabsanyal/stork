"""Allocation: exact (grid, budget) DP, 2M second-order DP, MM-DP (T13), option search, alternation (T14).

Conventions
-----------
Nodes 0..G-1 are evaluation grid points in decreasing t; node G (= N-1) is the clean
terminal. A path goes 0 -> N-1; each edge (g, g') is one solver step that evaluates the
network at g. Node resources r[g] (integer option cost times evaluations per step) are
charged when leaving g; the budget constraint is sum r <= U.

All edge quantities are in x-space at the output (see bos.solvers.schedules.xcoef):
    inc[g,g'] = P^2 [ L[g,g']^2 + (1 - rho_o) A * kx[g,g']^2 D_o[g] ]
    coh[g,g'] = P kx[g,g'] sqrt(D_o[g])
with P = Phi[g'] (phi_at="end", T6) or Phi[g] (phi_at="start", the brief's literal form).
J(path, o) = sum inc + rho_bar (sum coh)^2   (eq. 5.1 / Part III).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

INF = np.inf


# ======================================================================= DP cores
def dp_additive(w: np.ndarray, r: Optional[np.ndarray] = None, U: Optional[int] = None,
                exact: bool = False):
    """Shortest path 0 -> N-1 on a DAG with edge weights w[i, j] (i < j, inf = no edge).

    With resources r (N-1,) and budget U: exact resource-constrained DP, O(N^2 U) (T14).
    exact=True requires total resource == U (e.g. fixed NFE with r = 1).
    Returns (path tuple, cost).
    """
    N = w.shape[0]
    if r is None:
        best = np.full(N, INF); best[0] = 0.0; prev = np.full(N, -1)
        for j in range(1, N):
            c = best[:j] + w[:j, j]
            i = int(np.argmin(c))
            best[j], prev[j] = c[i], i
        path = [N - 1]
        while prev[path[-1]] != -1:
            path.append(int(prev[path[-1]]))
        return tuple(path[::-1]), float(best[N - 1])
    r = np.asarray(r, dtype=int)
    assert U is not None
    C = np.full((N, U + 1), INF); C[0, 0] = 0.0
    P_i = np.full((N, U + 1), -1, dtype=np.int64)
    for j in range(1, N):
        for rv in np.unique(r[:j]):
            idx = np.nonzero(r[:j] == rv)[0]
            if rv > U:
                continue
            cand = C[idx, : U + 1 - rv] + w[idx, j][:, None]  # (|idx|, U+1-rv)
            k = np.argmin(cand, axis=0)
            val = cand[k, np.arange(cand.shape[1])]
            tgt = C[j, rv:]
            better = val < tgt
            tgt[better] = val[better]
            P_i[j, rv:][better] = idx[k[better]]
    if exact:
        u = U
    else:
        u = int(np.argmin(C[N - 1]))
    if not np.isfinite(C[N - 1, u]):
        return None, INF
    cost = float(C[N - 1, u])
    path, j = [N - 1], N - 1
    while j != 0:
        i = int(P_i[j, u]); u -= int(r[i]); j = i; path.append(j)
    assert u == 0
    return tuple(path[::-1]), cost


def dp_second_order(w3: np.ndarray, r: Optional[np.ndarray] = None, U: Optional[int] = None,
                    exact: bool = False):
    """Shortest path where an edge (i, j)'s cost depends on the previous node p: w3[p, i, j].

    p = N (index N) denotes "no previous node" (the first edge out of node 0).
    State (p, i, u); O(N^3 U) time (T14, DPM-Solver++(2M)).
    """
    N = w3.shape[1]
    if r is None:
        r = np.ones(N - 1, dtype=int)
        U = N
        free = True
    else:
        free = False
    r = np.asarray(r, dtype=int)
    C = np.full((N + 1, N, U + 1), INF)  # C[p, i, u]: at node i having come from p
    back = {}
    C[N, 0, 0] = 0.0
    for i in range(N - 1):
        ps = np.nonzero(np.isfinite(C[:, i, :]).any(axis=1))[0]
        if len(ps) == 0:
            continue
        ri = int(r[i])
        if ri > U:
            continue
        sub = C[ps, i, : U + 1 - ri]  # (|ps|, U+1-ri)
        for j in range(i + 1, N):
            cand = sub + w3[ps, i, j][:, None]
            k = np.argmin(cand, axis=0)
            val = cand[k, np.arange(cand.shape[1])]
            tgt = C[i, j, ri:]
            better = val < tgt
            if better.any():
                tgt[better] = val[better]
                for u in np.nonzero(better)[0]:
                    back[(i, j, u + ri)] = int(ps[k[u]])
    finals = C[:, N - 1, :]
    if exact and not free:
        p_best = int(np.argmin(finals[:, U])); u = U
    else:
        flat_idx = int(np.argmin(finals)); p_best, u = np.unravel_index(flat_idx, finals.shape)
        p_best, u = int(p_best), int(u)
    cost = float(C[p_best, N - 1, u])
    if not np.isfinite(cost):
        return None, INF
    path = [N - 1, p_best]
    i, j = p_best, N - 1
    while i != 0:
        p = back[(i, j, u)]
        u -= int(r[i])
        j, i = i, p
        path.append(i)
    return tuple(path[::-1]), cost


# ======================================================================= problem
@dataclass
class AllocProblem:
    """Measured tables, reduced to what the allocator needs (numpy, x-space)."""
    t: np.ndarray                 # (N,) node times, t[N-1] = t_clean
    logsnr: np.ndarray            # (N,) lambda at nodes (inf at clean)
    bucket: np.ndarray            # (G,) Chameleon bucket of each evaluation node
    options: Sequence[str]
    D: np.ndarray                 # (O, G) E||Delta_o||^2 in the solver's parameterization
    rho: np.ndarray               # (O,) rho_bar per option
    Phi: np.ndarray               # (N,) x-space propagation gain from the state at node (Phi[N-1] = 1)
    L: np.ndarray                 # (N, N) x-space FP local truncation error of step g -> g'
    kx: np.ndarray                # (N, N) x-space coefficient of Delta for step g -> g'
    cost: np.ndarray              # (O,) integer per-evaluation option cost (budget units * resolution)
    solver: str = "ddim"
    evals_per_step: int = 1
    phi_at: str = "end"
    rho_bar_mode: str = "max"     # how the coherent rho_bar is formed from per-option rho
    R: Optional[np.ndarray] = None   # (O, G, G) correlation of Delta across grid points (2M)
    L3: Optional[np.ndarray] = None  # (N+1, N, N) truncation of a 2M step with previous node p
    num_buckets: int = 10

    @property
    def N(self):
        return len(self.t)

    @property
    def G(self):
        return self.N - 1

    def P(self):
        """(N, N) propagation gain applied to edge (g, g')."""
        N = self.N
        if self.phi_at == "end":
            return np.broadcast_to(self.Phi[None, :], (N, N))
        return np.broadcast_to(self.Phi[:, None], (N, N))

    def valid(self):
        N = self.N
        m = np.triu(np.ones((N, N), dtype=bool), 1)
        m[N - 1, :] = False
        return m

    def node_opts(self, opts: Sequence[int]) -> np.ndarray:
        """Option index at each evaluation node, from per-bucket options."""
        return np.asarray(opts)[self.bucket]

    def rho_bar(self, opts) -> float:
        rs = self.rho[np.unique(np.asarray(opts))]
        if self.rho_bar_mode == "max":
            return float(rs.max())
        if self.rho_bar_mode == "mean":
            return float(rs.mean())
        if self.rho_bar_mode == "zero":
            return 0.0
        raise ValueError(self.rho_bar_mode)

    # -------------------------------------------------- per-option edge tables
    def edge_tables(self, opts):
        """inc, coh (N, N) for the per-bucket option assignment `opts` (first-order solvers)."""
        N, G = self.N, self.G
        og = self.node_opts(opts)
        Dg = self.D[og, np.arange(G)]                 # (G,)
        rg = self.rho[og]
        P = self.P()
        valid = self.valid()
        inc = np.full((N, N), INF); coh = np.zeros((N, N))
        Dn = np.concatenate([Dg, [0.0]])[:, None]
        rn = np.concatenate([rg, [0.0]])[:, None]
        q = (1 - rn) * self.kx**2 * Dn
        inc_all = P**2 * (self.L**2 + q)
        coh_all = P * np.abs(self.kx) * np.sqrt(Dn)
        inc[valid] = inc_all[valid]
        coh[valid] = coh_all[valid]
        return inc, coh

    def amp_2m(self, opts):
        """(N+1, N, N) incoherent amplification A = 1 + 2c(1+c)(1-rho_{p,i}) of a 2M step (T11)."""
        N, G = self.N, self.G
        lam = self.logsnr
        A = np.ones((N + 1, N, N))
        og = self.node_opts(opts)
        for i in range(1, G):
            for p in range(i):
                hp = lam[i] - lam[p]
                rho_pi = 0.0 if self.R is None else float(self.R[og[i], p, i])
                for j in range(i + 1, N - 1):  # clean terminal step is first order
                    h = lam[j] - lam[i]
                    c = h / (2 * hp)  # c = 1/(2r), r = h_prev / h
                    A[p, i, j] = 1 + 2 * c * (1 + c) * (1 - rho_pi)
        return A

    def edge_tables_2m(self, opts):
        """inc3 (N+1, N, N) and coh (N, N) for DPM-Solver++(2M)."""
        N, G = self.N, self.G
        og = self.node_opts(opts)
        Dg = self.D[og, np.arange(G)]
        rg = self.rho[og]
        P = self.P()
        Dn = np.concatenate([Dg, [0.0]])[:, None]
        rn = np.concatenate([rg, [0.0]])[:, None]
        A = self.amp_2m(opts)
        L3 = self.L3 if self.L3 is not None else np.broadcast_to(self.L[None], (N + 1, N, N))
        inc3 = P[None] ** 2 * (L3**2 + (1 - rn)[None] * A * (self.kx**2 * Dn)[None])
        valid = self.valid()
        # p must precede i (or be the "none" index N, allowed only for i = 0)
        pm = np.zeros((N + 1, N), dtype=bool)
        pm[N, 0] = True
        for i in range(1, N):
            pm[:i, i] = True
        mask = pm[:, :, None] & valid[None]
        inc3 = np.where(mask, inc3, INF)
        coh = np.where(valid, P * np.abs(self.kx) * np.sqrt(Dn), 0.0)
        return inc3, coh

    def resources(self, opts):
        og = self.node_opts(opts)
        return (self.cost[og] * self.evals_per_step).astype(int)

    # -------------------------------------------------- objective
    def J(self, path, opts, terms=False):
        path = list(path)
        rb = self.rho_bar(opts)
        if self.solver == "dpmpp_2m":
            inc3, coh = self.edge_tables_2m(opts)
            prevs = [self.N] + path[:-2]
            inc_sum = sum(inc3[p, i, j] for p, i, j in zip(prevs, path[:-1], path[1:]))
        else:
            inc, coh = self.edge_tables(opts)
            inc_sum = sum(inc[i, j] for i, j in zip(path[:-1], path[1:]))
        xs = sum(coh[i, j] for i, j in zip(path[:-1], path[1:]))
        J = float(inc_sum + rb * xs**2)
        if not terms:
            return J
        P = self.P()
        trunc = float(sum(P[i, j] ** 2 * self.L[i, j] ** 2 for i, j in zip(path[:-1], path[1:])))
        return dict(J=J, incoherent=float(inc_sum), truncation=trunc,
                    quant_incoherent=float(inc_sum) - trunc, coherent=float(rb * xs**2),
                    coherent_sum=float(xs), rho_bar=rb,
                    cost=int(sum(self.resources(opts)[i] for i in path[:-1])), nfe=len(path) - 1)


# ======================================================================= MM-DP (T13)
def _cells_init(problem: AllocProblem, coord: np.ndarray):
    """Initial cell masses: uniform density in the solver coordinate (infinite cells -> mean)."""
    lens = np.abs(np.diff(coord))
    fin = np.isfinite(lens) & (lens > 0)
    if not fin.all():
        lens = np.where(fin, lens, lens[fin].mean() if fin.any() else 1.0)
    return lens / lens.sum()


def _edge_mass(m: np.ndarray):
    """P[i, j] = sum of cell masses between nodes i and j."""
    cs = np.concatenate([[0.0], np.cumsum(m)])
    return cs[None, :] - cs[:, None]


def mm_dp(problem: AllocProblem, opts, U: Optional[int] = None, exact: bool = False,
          coord: Optional[np.ndarray] = None, floor: float = 1e-6, iters: int = 20,
          use_budget: bool = True):
    """MM-DP: minimize J over paths for fixed options (T13), with optional budget (T14).

    Returns (path, J history). Asserts the true J is non-increasing up to the floor's O(floor) slack.
    """
    rb = problem.rho_bar(opts)
    second = problem.solver == "dpmpp_2m"
    if second:
        inc3, coh = problem.edge_tables_2m(opts)
    else:
        inc, coh = problem.edge_tables(opts)
    r = problem.resources(opts) if (use_budget and U is not None) else None
    if coord is None:
        coord = np.arange(problem.N, dtype=float)
    m = _cells_init(problem, coord)
    hist, path = [], None
    best = (None, INF)
    for k in range(iters):
        Pe = np.maximum(_edge_mass(m), floor)
        sur = rb * coh**2 / Pe
        if second:
            w3 = inc3 + sur[None]
            new, _ = dp_second_order(w3, r, U, exact)
        else:
            new, _ = dp_additive(inc + sur, r, U, exact)
        if new is None:
            raise RuntimeError("infeasible budget")
        Jn = problem.J(new, opts)
        if hist:
            # J(pi^{k+1}) <= surrogate(pi^{k+1}) <= surrogate(pi^k) = J(pi^k) / (1 - floor) at most
            assert Jn <= hist[-1] * (1 + 1e-4) + 1e-12, f"MM-DP not monotone: {hist[-1]} -> {Jn}"
        if Jn < best[1]:
            best = (new, Jn)
        if path == new or (hist and Jn >= hist[-1]) or rb == 0:
            hist.append(Jn)
            break
        path = new
        hist.append(Jn)
        # new density: P_e proportional to coh_e on the path, spread uniformly over its cells
        xs = np.array([coh[i, j] for i, j in zip(path[:-1], path[1:])])
        tot = xs.sum()
        m = np.zeros(problem.N - 1)
        for (i, j), x in zip(zip(path[:-1], path[1:]), xs):
            m[i:j] = (x / tot if tot > 0 else 1.0 / len(xs)) / (j - i)
        m = (1 - floor) * m + floor / len(m)
    return best[0], hist


# ======================================================================= option search
def all_assignments(nopt: int, B: int, allowed: Optional[Sequence[int]] = None):
    vals = np.arange(nopt) if allowed is None else np.asarray(allowed)
    return np.array(list(itertools.product(vals, repeat=B)), dtype=np.int16)


def best_options(problem: AllocProblem, path, U: Optional[int] = None, allowed=None, combos=None):
    """Exhaustive |O|^B option search for a fixed path, closed-form vectorized scoring (T14)."""
    O, B = len(problem.options), problem.num_buckets
    path = list(path)
    edges = list(zip(path[:-1], path[1:]))
    prevs = [problem.N] + path[:-2]
    A_bo = np.zeros((B, O)); S_bo = np.zeros((B, O)); C_bo = np.zeros((B, O))
    P = problem.P()
    const = 0.0
    for o in range(O):
        opts = [o] * B
        if problem.solver == "dpmpp_2m":
            inc3, coh = problem.edge_tables_2m(opts)
        else:
            inc, coh = problem.edge_tables(opts)
        for (i, j), p in zip(edges, prevs):
            b = problem.bucket[i]
            tr = P[i, j] ** 2 * problem.L[i, j] ** 2 if problem.solver != "dpmpp_2m" else \
                P[i, j] ** 2 * (problem.L3[p, i, j] ** 2 if problem.L3 is not None else problem.L[i, j] ** 2)
            e_inc = inc3[p, i, j] if problem.solver == "dpmpp_2m" else inc[i, j]
            A_bo[b, o] += e_inc - tr
            S_bo[b, o] += coh[i, j]
            C_bo[b, o] += problem.cost[o] * problem.evals_per_step
            if o == 0:
                const += tr
    if combos is None:
        combos = all_assignments(O, B, allowed)
    bi = np.arange(B)[None, :]
    inc_q = A_bo[bi, combos].sum(1)
    S = S_bo[bi, combos].sum(1)
    cost = C_bo[bi, combos].sum(1)
    rbs = problem.rho[combos]
    if problem.rho_bar_mode == "max":
        rb = rbs.max(1)
    elif problem.rho_bar_mode == "mean":
        rb = np.array([problem.rho[np.unique(c)].mean() for c in combos])
    else:
        rb = np.zeros(len(combos))
    J = const + inc_q + rb * S**2
    if U is not None:
        J = np.where(cost <= U, J, INF)
    k = int(np.argmin(J))
    return tuple(int(v) for v in combos[k]), float(J[k])


def alternate(problem: AllocProblem, U: Optional[int], opts0=None, exact=False, coord=None,
              rounds: int = 10, allowed=None, mm_iters: int = 20):
    """Options <-> schedule alternation until J stops decreasing (T14). Asserts monotone."""
    B = problem.num_buckets
    opts = tuple(opts0) if opts0 is not None else tuple([0] * B)
    combos = all_assignments(len(problem.options), B, allowed)
    hist = []
    path = None
    for _ in range(rounds):
        new_path, _ = mm_dp(problem, opts, U, exact, coord, iters=mm_iters)
        J1 = problem.J(new_path, opts)
        if hist:
            assert J1 <= hist[-1] * (1 + 1e-4) + 1e-12, f"alternation not monotone {hist[-1]} -> {J1}"
        new_opts, J2 = best_options(problem, new_path, U, combos=combos)
        if J2 > J1:  # keep current options if the search finds nothing better
            new_opts, J2 = opts, J1
        stop = hist and J2 >= hist[-1] - 1e-12 * abs(hist[-1])
        if not stop or path is None:
            path, opts = new_path, new_opts
        hist.append(min(J1, J2))
        if stop:
            break
    return path, opts, hist


# ======================================================================= ELBO-type baselines
def watson_edges(snr: np.ndarray, M: np.ndarray, terminal_snr_node: Optional[int] = None):
    """Watson et al. ELBO-DP edge costs c[g, g'] = 1/2 (SNR(g') - SNR(g)) M(g)  (T1).

    The clean terminal node has SNR = inf; we stand it in with SNR at the last grid node
    (the decoder edge is then a path-independent constant, Remark after T1).
    """
    N = len(snr)
    s = snr.copy()
    if not np.isfinite(s[-1]):
        s[-1] = s[-2] if terminal_snr_node is None else s[terminal_snr_node]
    w = np.full((N, N), INF)
    for i in range(N - 1):
        w[i, i + 1:] = 0.5 * (s[i + 1:] - s[i]) * M[i]
    return w


def weighted_elbo_edges(lam: np.ndarray, D_eps: np.ndarray, weight: str = "one", b: float = 0.0,
                        kg_lambda: bool = True):
    """Weighted-ELBO-DP: c = 1/2 (e^{2h} - 1) * wbar_e * D_eps(t), h = lam_s - lam_t (exact strided form).

    weight="one" reproduces Watson ELBO-DP exactly when M = D_eps / SNR (unit test).
    weight="sigmoid": w(l) = sigmoid(b - l); with kg_lambda the weight's argument is
    Kingma & Gao's log-SNR (= 2 lam), else the theory's lam = log(alpha/sigma).
    """
    N = len(lam)
    l = lam.copy()
    if not np.isfinite(l[-1]):
        l[-1] = l[-2]
    w = np.full((N, N), INF)
    sp = lambda z: np.logaddexp(0.0, z)  # softplus
    sc = 2.0 if kg_lambda else 1.0
    for i in range(N - 1):
        h = l[i + 1:] - l[i]
        if weight == "one":
            wbar = np.ones_like(h)
        elif weight == "sigmoid":
            # (1/h) * int_{l_i}^{l_j} sigmoid(b - sc*l) dl = [softplus(b - sc l_i) - softplus(b - sc l_j)] / (sc h)
            with np.errstate(invalid="ignore", divide="ignore"):
                wbar = np.where(h > 0, (sp(b - sc * l[i]) - sp(b - sc * l[i + 1:])) / (sc * h),
                                1 / (1 + np.exp(-(b - sc * l[i]))))
        else:
            raise ValueError(weight)
        w[i, i + 1:] = 0.5 * np.expm1(2 * h) * wbar * D_eps[i]
    return w
