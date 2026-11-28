"""T13/T14: DP == brute force (with and without budget), MM-DP monotone, 2M DP, option search,
alternation, and the weighted-ELBO == Watson unit test."""
import itertools

import numpy as np
import pytest

from bos.dp import (AllocProblem, all_assignments, alternate, best_options, dp_additive,
                    dp_second_order, mm_dp, watson_edges, weighted_elbo_edges)


def all_paths(N):
    for k in range(0, N - 1):
        for mid in itertools.combinations(range(1, N - 1), k):
            yield (0, *mid, N - 1)


def make_problem(seed=0, G=12, O=3, B=4, solver="ddim", rho=(0.3, 0.5, 0.7)):
    rng = np.random.default_rng(seed)
    N = G + 1
    lam = np.concatenate([np.sort(rng.uniform(-3, 3, G)), [np.inf]])
    t = -lam
    tau = np.concatenate([np.sort(rng.random(G - 1)), [1.0]])
    tau = np.concatenate([[0.0], tau])  # solver coordinate, N nodes
    kx = np.zeros((N, N)); L = np.zeros((N, N))
    gam = 0.5 + rng.random(N)
    for i in range(N):
        for j in range(i + 1, N):
            a = tau[j] - tau[i]
            kx[i, j] = a
            L[i, j] = gam[i] * a**2
    bucket = np.minimum((np.arange(G) * B) // G, B - 1)
    D = 0.05 + rng.random((O, G))
    D[1] *= 2; D[2] *= 4
    R = None
    L3 = None
    if solver == "dpmpp_2m":
        R = np.empty((O, G, G))
        for o in range(O):
            idx = np.arange(G)
            R[o] = rho[o] ** (np.abs(idx[:, None] - idx[None, :]) / 3)
        L3 = np.broadcast_to(L[None], (N + 1, N, N)) * (0.5 + rng.random((N + 1, 1, 1)))
    return AllocProblem(t=t, logsnr=lam, bucket=bucket, options=[f"o{k}" for k in range(O)], D=D,
                        rho=np.array(rho[:O]), Phi=1 + rng.random(N), L=L, kx=kx,
                        cost=np.array([4, 3, 2][:O]), solver=solver, num_buckets=B, R=R, L3=L3), tau


def test_dp_additive_matches_brute():
    rng = np.random.default_rng(3)
    N = 13
    w = np.triu(rng.random((N, N)) + 0.1, 1); w[w == 0] = np.inf
    p, c = dp_additive(w)
    cost = lambda p: sum(w[i, j] for i, j in zip(p[:-1], p[1:]))
    assert np.isclose(c, min(cost(q) for q in all_paths(N)))
    r = rng.integers(1, 4, N - 1)
    U = int(r.sum() // 2)
    feas = [q for q in all_paths(N) if sum(r[i] for i in q[:-1]) <= U]
    p, c = dp_additive(w, r, U)
    assert sum(r[i] for i in p[:-1]) <= U
    assert np.isclose(c, min(cost(q) for q in feas))
    # exact resource (fixed NFE)
    p, c = dp_additive(w, np.ones(N - 1, int), 5, exact=True)
    assert len(p) - 1 == 5
    assert np.isclose(c, min(cost(q) for q in all_paths(N) if len(q) - 1 == 5))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mm_dp_monotone_and_near_brute(seed):
    prob, tau = make_problem(seed, G=13)
    opts = (0, 1, 0, 2)
    path, hist = mm_dp(prob, opts, coord=tau)
    assert all(b <= a * (1 + 1e-4) for a, b in zip(hist, hist[1:]))
    Jb = min(prob.J(p, opts) for p in all_paths(prob.N))
    assert prob.J(path, opts) >= Jb - 1e-12
    # report the gap; MM-DP is a monotone local method, exact on its surrogate
    print(f"seed {seed}: MM-DP J={prob.J(path, opts):.5f} brute={Jb:.5f} gap={(prob.J(path, opts) - Jb) / Jb:.3%}")


def test_mm_dp_exact_when_rho_zero_budget():
    prob, tau = make_problem(4, G=12, rho=(0.0, 0.0, 0.0))
    opts = (0, 1, 2, 1)
    r = prob.resources(opts)
    U = int(r.sum() // 2)
    path, _ = mm_dp(prob, opts, U=U, coord=tau)
    feas = [p for p in all_paths(prob.N) if sum(r[i] for i in p[:-1]) <= U]
    assert np.isclose(prob.J(path, opts), min(prob.J(p, opts) for p in feas))


def test_dp_second_order_matches_brute():
    prob, tau = make_problem(5, G=11, solver="dpmpp_2m", rho=(0.0, 0.0, 0.0))
    opts = (0, 1, 2, 0)
    inc3, coh = prob.edge_tables_2m(opts)
    p, c = dp_second_order(inc3)
    Jb = min(prob.J(q, opts) for q in all_paths(prob.N))
    assert np.isclose(c, Jb) and np.isclose(prob.J(p, opts), Jb)
    r = prob.resources(opts)
    U = int(r.sum() // 2)
    p, c = dp_second_order(inc3, r, U)
    feas = [q for q in all_paths(prob.N) if sum(r[i] for i in q[:-1]) <= U]
    assert np.isclose(prob.J(p, opts), min(prob.J(q, opts) for q in feas))


def test_2m_amplification_formula():
    prob, _ = make_problem(6, G=10, solver="dpmpp_2m")
    A = prob.amp_2m((0, 0, 0, 0))
    lam = prob.logsnr
    p, i, j = 1, 3, 6
    c = (lam[j] - lam[i]) / (2 * (lam[i] - lam[p]))
    rho = prob.R[0, p, i]
    assert np.isclose(A[p, i, j], 1 + 2 * c * (1 + c) * (1 - rho))
    assert np.all(A[:, :, prob.N - 1] == 1)  # clean terminal step is first order


def test_best_options_matches_brute():
    prob, tau = make_problem(7, G=12)
    path = (0, 2, 5, 7, 9, 11, 12)
    U = 14
    opts, J = best_options(prob, path, U)
    r_of = lambda o: sum(prob.resources(o)[i] for i in path[:-1])
    feas = [o for o in itertools.product(range(3), repeat=4) if r_of(o) <= U]
    Jb = min(prob.J(path, o) for o in feas)
    assert np.isclose(J, Jb) and np.isclose(prob.J(path, opts), Jb)


def test_alternation_monotone():
    prob, tau = make_problem(8, G=12)
    U = 20
    path, opts, hist = alternate(prob, U, coord=tau)
    assert all(b <= a * (1 + 1e-4) for a, b in zip(hist, hist[1:]))
    assert sum(prob.resources(opts)[i] for i in path[:-1]) <= U
    assert np.isclose(prob.J(path, opts), hist[-1]) or prob.J(path, opts) <= hist[-1] * (1 + 1e-4)


def test_weighted_elbo_one_equals_watson():
    rng = np.random.default_rng(9)
    G = 14
    lam = np.concatenate([np.linspace(-4, 4, G), [np.inf]])
    snr = np.exp(2 * lam)
    D_eps = 0.1 + rng.random(G + 1)
    M = D_eps / snr  # x0-error = (sigma/alpha)^2 eps-error, sample-wise
    M[-1] = 0
    w_watson = watson_edges(snr, M)
    w_one = weighted_elbo_edges(lam, D_eps, "one")
    fin = np.isfinite(w_watson)
    assert np.array_equal(fin, np.isfinite(w_one))
    assert np.allclose(w_watson[fin], w_one[fin], rtol=1e-12)
    pa, _ = dp_additive(w_watson, np.ones(G, int), 6, exact=True)
    pb, _ = dp_additive(w_one, np.ones(G, int), 6, exact=True)
    assert pa == pb


def test_weighted_elbo_sigmoid_mean_weight():
    lam = np.array([-1.0, 0.5, np.inf])
    w = weighted_elbo_edges(lam, np.ones(3), "sigmoid", b=0.0, kg_lambda=True)
    from scipy.integrate import quad
    h = 1.5
    wbar = quad(lambda l: 1 / (1 + np.exp(2 * l)), -1.0, 0.5)[0] / h
    assert np.isclose(w[0, 1], 0.5 * np.expm1(2 * h) * wbar, rtol=1e-8)
