import itertools
import math

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from bart_playground import GPBlockPGBART
from bart_playground.gp_block_pg import _KCache, build_guide, joint_leaf_draw
from bart_playground.priors import ComprehensivePrior
from bart_playground.samplers import GPBlockPGSampler
from bart_playground.util import Dataset

ALPHA, BETA = 0.95, 1.0


# --------------------------------------------------------------------------
# Dense checks on a small problem with a repeated threshold
# --------------------------------------------------------------------------

def _dense_problem():
    rng = np.random.default_rng(1)
    n, p = 30, 3
    X = rng.uniform(size=(n, p))
    grids = [np.quantile(X[:, v], [0.2, 0.4, 0.4, 0.7]) for v in range(p)]
    thr_len = np.array([len(g) for g in grids])
    thr_start = np.concatenate([[0], np.cumsum(thr_len)[:-1]])
    thr_vals = np.concatenate(grids)
    XB = np.stack([np.searchsorted(g, X[:, v], side="left") for v, g in enumerate(grids)], 1).astype(np.int32)
    log_s = np.array([-math.log(p) - math.log(length) for length in thr_len])
    r = np.sin(4 * X[:, 0]) + X[:, 1] + 0.1 * rng.standard_normal(n)
    return XB, thr_vals, thr_start, thr_len, log_s, r


def _dense_cov(s, guide, tau):
    n = s.kc.w.shape[0]
    M = np.diag(1.0 / s.kc.w)
    if s.kc.R:
        M += s.kc.k * tau * guide.F @ guide.F.T
    cols = [s.comp[:, t] == c for t in range(s.comp.shape[1]) for c in np.unique(s.comp[:, t])]
    for rows in s.cols:
        a = np.zeros(n, bool)
        a[rows] = True
        cols.append(a)
    for a in cols:
        a = a.astype(float)
        M += tau * np.outer(a, a)
    return M


def test_guide_is_a_valid_kernel_factor():
    XB, _, _, thr_len, _, _ = _dense_problem()
    g = build_guide(XB, thr_len, np.empty(0), 0.95, 2.0, n_draws=256, n_landmarks=12, rank=6, seed=5)
    K = g.F @ g.F.T + np.diag(g.e)
    assert g.F.shape[0] == XB.shape[0] and g.F.shape[1] <= 6
    assert np.all(g.e >= 0)
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-9)
    assert np.all(np.linalg.eigvalsh(K) > -1e-9)
    assert 0 < g.info["acceptance"] <= 1


@pytest.mark.parametrize("mode", ["guide", "plain", "interleaved"])
@pytest.mark.parametrize("sigma2", [0.05, 0.002])
def test_likelihoods_split_scores_and_root_factors_match_dense(mode, sigma2):
    XB, thr_vals, thr_start, thr_len, log_s, r = _dense_problem()
    alpha, beta, tau, b = 0.95, 2.0, 0.25 / 40, 3
    guide = build_guide(XB, thr_len, np.empty(0), alpha, beta, n_draws=256, n_landmarks=12,
                        rank=6, seed=5) if mode == "guide" else None
    order = "interleaved" if mode == "interleaved" else "treewise"
    from bart_playground.gp_block_pg import BlockCSMC
    sm = BlockCSMC(XB, thr_vals, thr_start, thr_len, log_s, alpha, beta, False, guide=guide,
                   n_particles=4, order=order)
    sm.tau = tau
    sm.kcache = {k: _KCache(k, r, sigma2, tau, guide) for k in range(b + 1)}
    rng = np.random.default_rng(0)

    def logN(M):
        return multivariate_normal(np.zeros(len(r)), M).logpdf(r)

    s = sm._initial_state(b)
    assert abs(logN(_dense_cov(s, guide, tau)) - s.loglik) < 1e-9
    for _ in range(b if order == "treewise" else 1):
        if order == "treewise":
            prev = s
            s, logH = sm._start_tree(s, b)
            assert abs(logN(_dense_cov(s, guide, tau)) - prev.loglik - logH) < 1e-9
        steps = 0
        while not s.done:
            Md = _dense_cov(s, guide, tau)
            l0 = logN(Md)
            assert abs(l0 - s.loglik) < 1e-9
            exp = sm._expand(s)
            _, _, depth, cur = s.queue[0]
            rows = s.cols[cur]
            if exp["scores"] is not None:
                a = np.zeros(len(r)); a[rows] = 1
                for v in range(XB.shape[1]):
                    for jb in range(thr_len[v]):
                        sc = exp["scores"][sm.flat_of[v] + jb]
                        left, right = rows[XB[rows, v] <= jb], rows[XB[rows, v] > jb]
                        if len(left) == 0 or len(right) == 0:
                            assert sc == -np.inf
                            continue
                        aL = np.zeros(len(r)); aL[left] = 1
                        aR = aL.copy() * 0; aR[right] = 1
                        Mu = Md + tau * (np.outer(aL, aL) + np.outer(aR, aR) - np.outer(a, a))
                        direct = math.log(alpha * (1 + depth) ** -beta) + log_s[v] + logN(Mu) - l0
                        assert abs(direct - sc) < 1e-9
            action = sm._sample_action(exp, rng) if steps < 4 * b ** (order != "treewise") else None
            s = sm._apply(s, action)
            steps += 1
    assert abs(logN(_dense_cov(s, guide, tau)) - s.loglik) < 1e-9
    assert len(s.trees) == b and s.comp.shape[1] == b


# --------------------------------------------------------------------------
# Enumerable toy: 4 rows, 2 binary covariates
# --------------------------------------------------------------------------

SIGMA2 = 0.05
X4 = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32)
Y4 = np.array([0.5, -0.1, 0.3, -0.6])
THR4 = {0: np.array([0.0], np.float32), 1: np.array([0.0], np.float32)}


def _trees(rows, depth, heap):
    ps = ALPHA / (1 + depth) ** BETA
    out = [(frozenset(), 1 - ps, [rows])]
    for v in range(2):
        left = tuple(i for i in rows if X4[i, v] <= 0)
        right = tuple(i for i in rows if X4[i, v] > 0)
        if not left or not right:
            continue
        for (sl, pl, ll), (sr, pr, lr) in itertools.product(_trees(left, depth + 1, 2 * heap + 1),
                                                            _trees(right, depth + 1, 2 * heap + 2)):
            out.append((sl | sr | {(heap, v)}, ps / 2 * pl * pr, ll + lr))
    return out


def _toy_sampler(b, N, guide, seed, order="treewise"):
    rng = np.random.default_rng(seed)
    prior = ComprehensivePrior(b, ALPHA, BETA, 2.0, 0.9, 3, "naive", rng, False, False, 1.0,
                               fixed_eps_sigma2=SIGMA2)
    s = GPBlockPGSampler(prior=prior, generator=rng, block_size=b, n_particles=N, guide=guide,
                         guide_seed=seed, order=order)
    s.add_data(Dataset(X4, Y4.astype(np.float32)))
    s.add_thresholds(THR4)
    s._setup(np.empty(0))
    return s, prior.tree_prior.f_sigma2, rng


def _heap_arrays(split):
    vars_ = np.full(16, -2, np.int64)
    thr = np.full(16, np.nan, np.float32)
    vars_[0] = -1
    for h, v in sorted(split):
        vars_[h] = v
        thr[h] = 0.0
        vars_[2 * h + 1] = -1
        vars_[2 * h + 2] = -1
    return vars_, thr


@pytest.mark.parametrize("guide,order", [(True, "treewise"), (False, "treewise"), (False, "interleaved")])
def test_unconditional_normaliser_is_unbiased(guide, order):
    s, tau, rng = _toy_sampler(2, 4, guide, seed=3, order=order)
    T = _trees(tuple(range(4)), 0, 0)
    Z = 0.0
    for (_, p1, l1), (_, p2, l2) in itertools.product(T, T):
        M = SIGMA2 * np.eye(4)
        for leaves in (l1, l2):
            for rows in leaves:
                a = np.zeros(4); a[list(rows)] = 1
                M += tau * np.outer(a, a)
        Z += p1 * p2 * multivariate_normal(np.zeros(4), M).pdf(Y4)
    logZ = np.array([s._csmc.run(Y4, SIGMA2, tau, None, rng, b=2)[1]["logZ"] for _ in range(3000)])
    ratio = np.exp(logZ) / Z
    assert abs(ratio.mean() - 1) < 4 * ratio.std() / math.sqrt(len(ratio)) + 1e-3


@pytest.mark.parametrize("guide,order", [(True, "treewise"), (False, "interleaved")])
def test_single_particle_returns_the_reference_block(guide, order):
    s, tau, rng = _toy_sampler(2, 1, guide, seed=4, order=order)
    ref = [frozenset({(0, 0), (1, 1)}), frozenset({(0, 1)})]
    state, diag = s._csmc.run(Y4, SIGMA2, tau, [_heap_arrays(sp) for sp in ref], rng)
    out = [frozenset((h, v) for h, (v, _) in t.split.items()) for t in state.trees]
    assert out == ref
    assert diag["selected_ref"]


def test_joint_leaf_draw_matches_conditional_moments():
    s, tau, rng = _toy_sampler(2, 1, False, seed=5)
    ref = [frozenset({(0, 0)}), frozenset({(0, 1)})]
    state, _ = s._csmc.run(Y4, SIGMA2, tau, [_heap_arrays(sp) for sp in ref], rng)
    A = np.zeros((4, state.n_comp))
    for t in range(state.comp.shape[1]):
        A[np.arange(4), state.comp[:, t]] = 1
    S = SIGMA2 * np.eye(4) + tau * A @ A.T
    mean = tau * A.T @ np.linalg.solve(S, Y4)
    cov = tau * np.eye(state.n_comp) - tau ** 2 * A.T @ np.linalg.solve(S, A)
    draws = np.array([joint_leaf_draw(state, Y4, SIGMA2, tau, rng) for _ in range(20000)])
    se = np.sqrt(np.diag(cov) / len(draws))
    assert np.all(np.abs(draws.mean(0) - mean) < 5 * se)
    np.testing.assert_allclose(np.cov(draws.T), cov, atol=0.05 * np.abs(cov).max())


# --------------------------------------------------------------------------
# Sampler
# --------------------------------------------------------------------------

@pytest.mark.parametrize("guide,order", [(True, "treewise"), (False, "treewise"), (False, "interleaved")])
def test_gp_block_pg_bart_runs(guide, order):
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(80, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1] + 0.1 * rng.standard_normal(80)
    model = GPBlockPGBART(ndpost=4, nskip=1, n_trees=6, block_size=3, n_particles=8,
                          guide=guide, order=order, random_state=0)
    model.fit(X, y, quietly=True)
    pred = model.predict(X)
    assert pred.shape == (80,) and np.all(np.isfinite(pred))
    assert all(len(st.trees) == 6 for st in model.trace)
    assert len(model.sampler.block_diagnostics) == 5 * 2
