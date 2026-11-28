"""Numerical checks of the key identities in bits_or_steps_theory.tex.

Run: python verify.py   (numpy + scipy only). Every check asserts; the script
prints one line per check. Port each check into tests/.

Instance-specific numbers (the T1 KL value, the T13 optimum, the T15a share)
depend on the random instance and need not equal the values quoted in the
theory appendix; what must hold is the identity each check asserts.
"""
import itertools
import numpy as np
from scipy.optimize import minimize_scalar

rng = np.random.default_rng(0)


# ---------------------------------------------------------------- schedules
def vp_cosine(t, s=0.008):
    """VP cosine schedule: alpha^2 + sigma^2 = 1."""
    f = lambda u: np.cos((u + s) / (1 + s) * np.pi / 2) ** 2
    a2 = f(t) / f(0.0)
    return np.sqrt(a2), np.sqrt(1 - a2)


def snr(t):
    a, s = vp_cosine(t)
    return a**2 / s**2


# ------------------------------------------------------------------- L1
def check_L1():
    d = 4096
    x_t = rng.standard_normal(d)
    v_hat = rng.standard_normal(d)
    t, s = 0.73, 0.41
    # rectified flow: x_t = (1-t) x0 + t eps, v = eps - x0
    x0_hat = x_t - t * v_hat
    eps_hat = x_t + (1 - t) * v_hat
    rf = x_t - (t - s) * v_hat
    # DDIM, eps-form Euler in sbar = sigma/alpha
    alpha_t, alpha_s = 1 - t, 1 - s
    sbar = lambda u: u / (1 - u)
    ddim_eps = alpha_s * (x_t / alpha_t - (sbar(t) - sbar(s)) * eps_hat)
    # DDIM, data-form Euler in nu = alpha/sigma
    nu = lambda u: (1 - u) / u
    ddim_x0 = s * (x_t / t + (nu(s) - nu(t)) * x0_hat)
    err = max(np.abs(rf - ddim_eps).max(), np.abs(rf - ddim_x0).max())
    assert err < 1e-6, err
    print(f"L1  : DDIM (eps- and data-form) vs RF-Euler, max |diff| = {err:.2e}")


# ------------------------------------------------------------------- T1
def check_T1():
    d = 512
    t, s = 0.62, 0.35
    a_t, s_t = vp_cosine(t)
    a_s, s_s = vp_cosine(s)
    x0 = rng.standard_normal(d)
    x0_hat = x0 + 0.3 * rng.standard_normal(d)
    a_ts = a_t / a_s
    s2_ts = s_t**2 - a_ts**2 * s_s**2
    B = a_s * s2_ts / s_t**2
    var = s2_ts * s_s**2 / s_t**2
    kl_direct = B**2 * np.sum((x0 - x0_hat) ** 2) / (2 * var)
    kl_formula = 0.5 * (snr(s) - snr(t)) * np.sum((x0 - x0_hat) ** 2)
    assert np.isclose(kl_direct, kl_formula, rtol=1e-10), (kl_direct, kl_formula)
    # eps-form: 1/2 (e^{2h} - 1) ||eps - eps_hat||^2, h = lambda_s - lambda_t
    h = 0.5 * np.log(snr(s)) - 0.5 * np.log(snr(t))
    eps_err = (a_t / s_t) * (x0 - x0_hat)  # x0 - x0_hat = -(sigma/alpha)(eps - eps_hat)
    kl_eps = 0.5 * (np.exp(2 * h) - 1) * np.sum(eps_err**2)
    assert np.isclose(kl_direct, kl_eps, rtol=1e-10), (kl_direct, kl_eps)
    print(f"T1  : strided KL {kl_direct:.12f} == x0-form {kl_formula:.12f} == eps-form {kl_eps:.12f}")


# ------------------------------------------------------------------- T4
def check_T4():
    h = np.linspace(1e-4, 3, 3000)
    g = 0.5 * (np.exp(2 * h) - 1 - 2 * h)
    assert np.all(g >= h**2)
    print("T4  : g(h) >= h^2 on (0, 3]")


# ------------------------------------------------------------------- T7
def random_corr(n):
    A = rng.standard_normal((n, n + rng.integers(0, 4)))
    C = A @ A.T
    dd = np.sqrt(np.diag(C))
    return C / np.outer(dd, dd)


def check_T7(trials=2000):
    for _ in range(trials):
        n = int(rng.integers(2, 12))
        R = random_corr(n)
        v = rng.random(n)
        off = R[~np.eye(n, dtype=bool)]
        lo_r, hi_r = off.min(), off.max()
        q = v @ R @ v
        S1, S2 = v.sum(), (v**2).sum()
        lo = (1 - lo_r) * S2 + lo_r * S1**2
        hi = (1 - hi_r) * S2 + hi_r * S1**2
        assert lo - 1e-10 <= q <= hi + 1e-10
    # linearized error identity E||sum w_i||^2 = v^T R v on samples
    n, d, m = 6, 64, 200000
    L = np.linalg.cholesky(random_corr(n) + 1e-12 * np.eye(n))
    z = rng.standard_normal((m, n)) @ L.T  # per-sample correlated scalars
    v = rng.random(n) + 0.1
    w = z * v  # w_i = v_i z_i, E w_i w_j = v_i v_j R_ij
    emp = np.mean(w.sum(1) ** 2)
    pred = v @ (L @ L.T) @ v
    assert abs(emp - pred) / pred < 0.02, (emp, pred)
    print(f"T7  : {trials} random correlation matrices, bounds never violated; E||sum w||^2 {emp:.4f} vs v'Rv {pred:.4f}")


# ------------------------------------------------------------------- T11
def check_T11():
    for c in (0.25, 0.5, 1.0):
        for rho in (0.0, 0.5, 1.0):
            beta = np.array([1 + c, -c])
            R = np.array([[1, rho], [rho, 1]])
            lhs = beta @ R @ beta
            rhs = 1 + 2 * c * (1 + c) * (1 - rho)
            assert np.isclose(lhs, rhs), (c, rho, lhs, rhs)
    print("T11 : beta' R beta == 1 + 2c(1+c)(1-rho) for c in {.25,.5,1}, rho in {0,.5,1}")


# ------------------------------------------------------------- T13 / T14
def make_instance(G=14):
    tau = np.sort(rng.random(G - 2))
    tau = np.concatenate([[0.0], tau, [1.0]])
    Phi = 1 + rng.random(G)
    D = 0.05 + rng.random(G)
    gam = 0.5 + rng.random(G)
    rho = 0.9
    cost = rng.integers(1, 3, G)  # option cost of an evaluation at the edge's start

    def edge(i, j):
        a = tau[j] - tau[i]
        ell = gam[i] * a**2
        inc = Phi[i] ** 2 * (ell**2 + (1 - rho) * a**2 * D[i])
        x = Phi[i] * a * np.sqrt(D[i])
        return inc, x

    return tau, edge, rho, cost


def J_path(path, edge, rho):
    inc = sum(edge(i, j)[0] for i, j in zip(path[:-1], path[1:]))
    xs = sum(edge(i, j)[1] for i, j in zip(path[:-1], path[1:]))
    return inc + rho * xs**2


def all_paths(G):
    for k in range(0, G - 1):
        for mid in itertools.combinations(range(1, G - 1), k):
            yield (0, *mid, G - 1)


def dp(G, w, cost=None, U=None):
    """Shortest path 0 -> G-1 with additive edge weight w(i,j); optional budget."""
    if cost is None:
        best = np.full(G, np.inf); best[0] = 0; prev = [-1] * G
        for j in range(1, G):
            for i in range(j):
                c = best[i] + w(i, j)
                if c < best[j]:
                    best[j], prev[j] = c, i
        path, j = [G - 1], G - 1
        while prev[j] != -1:
            j = prev[j]; path.append(j)
        return tuple(path[::-1])
    C = np.full((G, U + 1), np.inf); C[0, 0] = 0
    prev = {}
    for j in range(1, G):
        for i in range(j):
            for u in range(U + 1 - cost[i]):
                if np.isfinite(C[i, u]):
                    c = C[i, u] + w(i, j)
                    if c < C[j, u + cost[i]]:
                        C[j, u + cost[i]] = c; prev[(j, u + cost[i])] = (i, u)
    u = int(np.argmin(C[G - 1])); j = G - 1; path = [j]
    while (j, u) in prev:
        j, u = prev[(j, u)]; path.append(j)
    return tuple(path[::-1])


def mm_dp(G, edge, rho, cost=None, U=None, floor=1e-6, iters=20):
    # start from the uniform density: P_e = edge length (tau spans [0, 1])
    Pmap = None
    path = None
    Js = []
    for _ in range(iters):
        if Pmap is None:
            w = lambda i, j: edge(i, j)[0] + rho * edge(i, j)[1] ** 2 / max(TAU[j] - TAU[i], floor)
        else:
            w = lambda i, j: edge(i, j)[0] + rho * edge(i, j)[1] ** 2 / max(Pmap.get((i, j), floor), floor)
        new = dp(G, w, cost, U)
        Jn = J_path(new, edge, rho)
        if Js and Jn > Js[-1] + 1e-12:
            raise AssertionError("MM-DP not monotone")
        if path == new:
            break
        path = new; Js.append(Jn)
        xs = {(i, j): edge(i, j)[1] for i, j in zip(path[:-1], path[1:])}
        tot = sum(xs.values())
        # off-path edges get the density floor
        Pmap = {e: x / tot for e, x in xs.items()}
    return path, Js


def check_T13_T14(G=14):
    global TAU
    TAU, edge, rho, cost = make_instance(G)
    brute = min(all_paths(G), key=lambda p: J_path(p, edge, rho))
    Jb = J_path(brute, edge, rho)
    path, Js = mm_dp(G, edge, rho)
    assert all(b <= a + 1e-12 for a, b in zip(Js, Js[1:])), Js
    # exact DP on an additive cost equals brute force
    add = lambda p: sum(edge(i, j)[0] for i, j in zip(p[:-1], p[1:]))
    p_dp = dp(G, lambda i, j: edge(i, j)[0])
    assert np.isclose(add(p_dp), min(add(p) for p in all_paths(G)))
    # budgeted DP equals budgeted brute force
    U = int(cost.sum() // 2)
    feas = [p for p in all_paths(G) if sum(cost[i] for i in p[:-1]) <= U]
    p_b = dp(G, lambda i, j: edge(i, j)[0], cost, U)
    assert sum(cost[i] for i in p_b[:-1]) <= U
    assert np.isclose(add(p_b), min(add(p) for p in feas))
    gap = (Js[-1] - Jb) / Jb
    print(f"T13 : MM-DP monotone over {len(Js)} iters, J = {Js[-1]:.4f} vs brute force {Jb:.4f} (gap {gap:.2%})")
    print(f"T14 : DP == brute force on {G}-point grid, with and without budget")


# ------------------------------------------------------------------ T15a
def check_T15a():
    # one tau cell, k = 1 (Euler), rho = 0, Phi = gamma = 1, D = 2^{-2b}, c = b
    k, C = 1, 40.0
    D = lambda b: 2.0 ** (-2 * b)
    c = lambda b: b

    def E(b):
        n = C / c(b)
        return n ** (-(2 * k + 1)) + D(b) / n

    b = minimize_scalar(E, bounds=(1, 16), method="bounded", options={"xatol": 1e-12}).x
    n = C / c(b)
    Tt, Tq = n ** (-(2 * k + 1)), D(b) / n
    share = Tq / ((2 * k + 1) * Tt + Tq)
    pred = (1 / b) / (2 * np.log(2))
    assert np.isclose(share, pred, rtol=1e-4), (share, pred)
    print(f"T15a: numerical share {share:.6f} vs eps_c/eps_D {pred:.6f} (b* = {b:.4f})")


# --------------------------------------------------------------- T17 / T18
def dp_fixed_K(w, K):
    """Exact min-cost path 0 -> N-1 with exactly K edges on a DAG with edge costs w[i, j] (i < j)."""
    N = w.shape[0]
    C = np.full(N, np.inf); C[0] = 0.0
    back = np.zeros((K + 1, N), dtype=int)
    for k in range(1, K + 1):
        cand = C[:, None] + w                       # (i, j)
        back[k] = np.argmin(cand, axis=0)
        C = cand[back[k], np.arange(N)]
    path = [N - 1]
    for k in range(K, 0, -1):
        path.append(back[k][path[-1]])
    return path[::-1], float(C[N - 1])


def check_T17(N=1201, K=48):
    """Square-root density law and the closed-form regret of reusing the FP-optimal schedule (Gaussian)."""
    lam = np.linspace(-3.0, 3.0, N)
    u_fp = np.exp(0.6 * lam) * (1.2 + 0.3 * np.sin(1.3 * lam))     # smooth, u_eff > 0
    r = 1.0 + 4.0 / (1.0 + np.exp(3.0 * (lam + 1.0)))               # perturbation error ratio, large at low lambda
    u_q = r * u_fp
    def edges(u):
        h = lam[None, :] - lam[:, None]
        w = 0.5 * np.expm1(2 * h) * u[:, None]
        return np.where(h > 0, w, np.inf)
    def ueff(u):
        return u - 0.5 * np.gradient(u, lam)
    integ = lambda u: np.trapezoid(u, lam)
    W_fp, W_q = edges(u_fp), edges(u_q)
    p_fp, _ = dp_fixed_K(W_fp, K)
    p_q, J_qq = dp_fixed_K(W_q, K)
    J_qf = sum(W_q[i, j] for i, j in zip(p_fp[:-1], p_fp[1:]))
    S = lambda J, u: J - integ(u)
    regret_dp = S(J_qf, u_q) / S(J_qq, u_q)
    e_fp, e_q = ueff(u_fp), ueff(u_q)
    assert (e_fp > 0).all() and (e_q > 0).all()
    mu = np.sqrt(e_fp) / integ(np.sqrt(e_fp))
    rr = e_q / e_fp
    regret_th = integ(mu * rr) / integ(mu * np.sqrt(rr)) ** 2
    # predicted node locations: quantiles of sqrt(u_eff_q)
    F = np.concatenate([[0], np.cumsum(0.5 * (np.sqrt(e_q[1:]) + np.sqrt(e_q[:-1])) * np.diff(lam))]); F /= F[-1]
    pred = np.interp(np.arange(K + 1) / K, F, lam)
    dev = np.abs(lam[p_q] - pred).max() / (lam[-1] - lam[0])
    print(f"T17 : regret DP {regret_dp:.4f} vs closed form {regret_th:.4f}; node positions within {dev:.2%} of range")
    assert abs(regret_dp - regret_th) / (regret_th - 1) < 0.05 and dev < 0.02  # leading order: errors are O(1/K)


def check_T18_kl(L=3, V=3, trials=5):
    """Masked diffusion: strided KL == rho * E sum_masked -log p(x0_i | x_t), by brute-force enumeration."""
    M = V  # mask symbol index
    for _ in range(trials):
        p0 = rng.dirichlet(np.ones(V**L)).reshape([V] * L)               # data distribution
        bt, bs = sorted(rng.uniform(0.05, 0.95, 2))[::-1]
        rho = (bt - bs) / bt
        cache = {}
        def pth(xt):   # model conditionals p(v | x_t)_i, arbitrary function of x_t
            if xt not in cache:
                cache[xt] = rng.dirichlet(np.ones(V), size=L)
            return cache[xt]
        lhs = rhs = 0.0
        for x0 in itertools.product(range(V), repeat=L):
            for mask in itertools.product([0, 1], repeat=L):
                pm = np.prod([bt if m else 1 - bt for m in mask])
                xt = tuple(M if m else v for v, m in zip(x0, mask))
                P = pth(xt)
                w = p0[x0] * pm
                kl = 0.0  # enumerate x_s: masked positions either stay masked or get a value
                for xs in itertools.product(*[([M] + list(range(V))) if m else [v] for v, m in zip(x0, mask)]):
                    q = np.prod([(1 - rho if a == M else (rho if a == v else 0.0)) if m else 1.0
                                 for a, v, m in zip(xs, x0, mask)])
                    if q == 0:
                        continue
                    p = np.prod([(1 - rho if a == M else rho * P[i, a]) if m else 1.0
                                 for i, (a, m) in enumerate(zip(xs, mask))])
                    kl += q * np.log(q / p)
                lhs += w * kl
                rhs += w * rho * sum(-np.log(P[i, v]) for i, (v, m) in enumerate(zip(x0, mask)) if m)
        assert abs(lhs - rhs) < 1e-10 * max(1.0, abs(rhs)), (lhs, rhs)
    print(f"T18i: masked-diffusion strided KL == rho * C(t) on {trials} random instances (L={L}, V={V})")


def check_T18_density(N=1201, K=20):
    """Masked diffusion: optimal step density in beta proportional to sqrt(f'(beta))."""
    beta = np.linspace(1.0, 0.02, N)                    # decreasing along sampling
    f = 3.0 + 2.0 * beta**2 + 0.5 * np.sin(2.0 * beta)  # ~ L x per-token CE; f' > 0 on (0, 1]
    fp = 4.0 * beta + np.cos(2.0 * beta)
    d = beta[:, None] - beta[None, :]
    W = np.where(d > 0, d * f[:, None], np.inf)          # rho(t,s) C(t) = Delta * f(beta_t)
    path, J = dp_fixed_K(W, K)
    F = np.concatenate([[0], np.cumsum(0.5 * (np.sqrt(fp[1:]) + np.sqrt(fp[:-1])) * np.abs(np.diff(beta)))]); F /= F[-1]
    idx_pred = np.interp(np.arange(K + 1) / K, F, np.arange(N))
    dev = np.abs(np.array(path) - idx_pred).max() / N
    S_dp = J - abs(np.trapezoid(f, beta))
    S_th = 0.5 * (np.trapezoid(np.sqrt(fp), -beta)) ** 2 / K
    print(f"T18 : DP schedule-sensitive cost {S_dp:.5f} vs sqrt-law prediction {S_th:.5f}; nodes within {dev:.2%}")
    assert dev < 0.02 and abs(S_dp - S_th) / S_th < 0.1


def check_T19(N=601, C=60):
    """Joint time x option allocation: exact resource-constrained DP vs the continuum rule
    n* = sqrt(u_eff,o / (mu c_o)),  o* = argmin_o [u_o + 2 sqrt(mu c_o u_eff,o)]."""
    lam = np.linspace(-3.0, 3.0, N)
    u_fp = np.exp(0.6 * lam) * (1.2 + 0.3 * np.sin(1.3 * lam))
    r = 1.0 + 4.0 / (1.0 + np.exp(3.0 * (lam + 1.0)))              # cheap option bad at low lambda (high noise)
    U = {"fp": u_fp, "q": r * u_fp}
    c = {"fp": 2, "q": 1}
    h = lam[None, :] - lam[:, None]
    E = {o: np.where(h > 0, 0.5 * np.expm1(2 * h) * U[o][:, None], np.inf) for o in U}
    # exact DP over (node, spent)
    cost = np.full((N, C + 1), np.inf); cost[0, 0] = 0.0
    back = {}
    for j in range(1, N):
        for o in U:
            cand = cost[:j, :C + 1 - c[o]] + E[o][:j, j][:, None]       # (i, b - c_o)
            i_best = np.argmin(cand, axis=0)
            v = cand[i_best, np.arange(C + 1 - c[o])]
            for b in np.nonzero(v < cost[j, c[o]:])[0]:
                cost[j, b + c[o]] = v[b]; back[(j, b + c[o])] = (int(i_best[b]), o)
    b_end = int(np.argmin(cost[N - 1])); J_dp = float(cost[N - 1, b_end])
    path, key = [], (N - 1, b_end)
    while key in back:
        i, o = back[key]; path.append((i, key[0], o)); key = (i, key[1] - c[o])
    # continuum prediction (bisection on the multiplier)
    ue = {o: U[o] - 0.5 * np.gradient(U[o], lam) for o in U}
    integ = lambda f: np.trapezoid(f, lam)
    def solve(mu):
        val = np.stack([U[o] + 2 * np.sqrt(mu * c[o] * ue[o]) for o in U]); k = np.argmin(val, 0)
        names = list(U); oo = np.array(names)[k]
        e = np.choose(k, [ue[o] for o in names]); cc = np.choose(k, [np.full(N, c[o]) for o in names])
        n = np.sqrt(e / (mu * cc))
        return oo, integ(cc * n), integ(np.choose(k, [U[o] for o in names])) + integ(e / n)
    lo, hi = 1e-8, 1e4
    for _ in range(200):
        mid = np.sqrt(lo * hi); _, spent, _ = solve(mid)
        lo, hi = (lo, mid) if spent < C else (mid, hi)
    o_star, _, J_th = solve(np.sqrt(lo * hi))
    # option agreement, weighted by lambda length of the DP's steps
    agree = sum((lam[j] - lam[i]) * np.mean(o_star[i:j + 1] == o) for i, j, o in path) / (lam[-1] - lam[0])
    sw = lam[np.nonzero(o_star == "q")[0].min()]
    print(f"T19 : joint DP J {J_dp:.4f} vs continuum {J_th:.4f} ({len(path)} steps, budget {C}); "
          f"option map agrees on {agree:.1%} of the range; predicted switch FP->cheap at lambda={sw:.2f}")
    assert abs(J_dp - J_th) / J_th < 0.05 and agree > 0.9


if __name__ == "__main__":
    check_T19()
    check_L1(); check_T1(); check_T4(); check_T7(); check_T11(); check_T13_T14(); check_T15a()
    check_T17(); check_T18_kl(); check_T18_density()
    print("all checks passed")
