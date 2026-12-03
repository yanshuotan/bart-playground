"""GP-guided block Particle Gibbs for BART.

One conditional SMC run redraws a block of b trees jointly. A particle is a
whole block: its trees are built one after another, each top-down in
breadth-first order, and the leaf values of every tree are integrated out.
While tree j is built, the b - j trees still to come are stood in for by a
Gaussian process with covariance tau * K per tree, K being a fixed low-rank
plus diagonal approximation of the prior co-membership kernel (the "guide").
When a tree starts, one GP term is replaced by its root; when the last tree is
finished no GP term is left and the weights target the exact collapsed block
posterior, so the update is a Particle Gibbs step for the BART posterior
whatever the quality of the guide. Without a guide the same code is plain
block PG: trees still to come contribute nothing.

Notation (one block). r is the residual of the other trees, sigma2 the noise
variance, tau the prior variance of a leaf value, k the number of GP terms.
With W = diag(w), w_i = 1 / (sigma2 + k tau e_i), and the basis
D = [sqrt(k tau) F, sqrt(tau) A], A holding one indicator column per current
leaf of the trees built so far, the intermediate covariance is
M = W^{-1} + D D^T and every likelihood is computed through the small matrix
J = I + D^T W D (Woodbury and the determinant lemma).

Node decisions use the one-step optimal proposal for these intermediate
targets: stop with mass 1 - p_d, split u with mass p_d s_v / |grid_v| times
the likelihood ratio of the split; the weight is multiplied by the total mass.
Split ratios of all thresholds of a node come from one weighted histogram
pass and one shared downdated factorisation. Resampling is conditional
multinomial, triggered when the ESS of the current weights is below
`ess_frac * N`.

Particles are immutable `_State` objects; an action applied to a state is
memoised, so particles that share a state share every computation after it.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit
from scipy.linalg import cho_solve, solve_triangular

from .pg_kernels import _split_prob

LOG2PI = math.log(2.0 * math.pi)


# --------------------------------------------------------------------------
# Guide: low-rank approximation of the prior co-membership kernel
# --------------------------------------------------------------------------

@njit(cache=True)
def _sample_prior_leaf_ids(XB, thr_len, var_cumsum, log_alpha, beta, quick_decay, M, seed):
    """Leaf ids of M trees drawn from the prior truncated to non-empty leaves.

    A draw that creates an empty child is rejected whole and restarted.
    Returns the (M, n) leaf ids and the number of attempts.
    """
    np.random.seed(seed)
    n, p = XB.shape
    out = np.empty((M, n), np.int32)
    rows = np.empty(n, np.int64)
    tmp = np.empty(n, np.int64)
    # Stack of pending nodes: (start, length, depth, id).
    st_start = np.empty(2 * n + 2, np.int64)
    st_len = np.empty(2 * n + 2, np.int64)
    st_depth = np.empty(2 * n + 2, np.int64)
    attempts = 0
    m = 0
    while m < M:
        attempts += 1
        for i in range(n):
            rows[i] = i
        top = 0
        st_start[0] = 0
        st_len[0] = n
        st_depth[0] = 0
        top = 1
        n_leaf = 0
        ok = True
        while top > 0:
            top -= 1
            s = st_start[top]
            ln = st_len[top]
            d = st_depth[top]
            ps = _split_prob(d, log_alpha, beta, quick_decay)
            if np.random.random() >= ps:
                for q in range(s, s + ln):
                    out[m, rows[q]] = n_leaf
                n_leaf += 1
                continue
            if var_cumsum.shape[0] == 0:
                v = np.random.randint(0, p)
            else:
                v = np.searchsorted(var_cumsum, np.random.random() * var_cumsum[-1])
            j = np.random.randint(0, thr_len[v])
            nl = 0
            nr = 0
            for q in range(s, s + ln):
                i = rows[q]
                if XB[i, v] <= j:
                    rows[s + nl] = i
                    nl += 1
                else:
                    tmp[nr] = i
                    nr += 1
            if nl == 0 or nr == 0:
                ok = False
                break
            for q in range(nr):
                rows[s + nl + q] = tmp[q]
            st_start[top] = s + nl
            st_len[top] = nr
            st_depth[top] = d + 1
            st_start[top + 1] = s
            st_len[top + 1] = nl
            st_depth[top + 1] = d + 1
            top += 2
        if ok:
            m += 1
    return out, attempts


@njit(cache=True)
def _comembership_counts(leaf, J):
    """C[i, a] = number of draws in which row i shares a leaf with row J[a]."""
    M, n = leaf.shape
    L = J.shape[0]
    C = np.zeros((n, L), np.int64)
    for m in range(M):
        for a in range(L):
            la = leaf[m, J[a]]
            for i in range(n):
                if leaf[m, i] == la:
                    C[i, a] += 1
    return C


@njit(cache=True)
def _pair_comembership(leaf, I1, I2):
    M = leaf.shape[0]
    out = np.zeros(I1.shape[0])
    for m in range(M):
        for q in range(I1.shape[0]):
            if leaf[m, I1[q]] == leaf[m, I2[q]]:
                out[q] += 1.0
    return out / M


class Guide:
    """K = F F^T + diag(e): rank-R Nystrom factor of the prior co-membership
    kernel with a diagonal correction that keeps K_ii = 1."""

    def __init__(self, F, e, landmarks, info):
        self.F = np.ascontiguousarray(F, dtype=np.float64)
        self.e = np.asarray(e, dtype=np.float64)
        self.landmarks = landmarks
        self.info = info

    @property
    def rank(self):
        return self.F.shape[1]


def build_guide(XB, thr_len, var_cumsum, alpha, beta, quick_decay=False, n_draws=1024,
                n_landmarks=64, rank=32, seed=271828, n_audit=2000, keep_draws=False):
    """The guide of one training split, from prior draws only (no responses)."""
    t0 = time.perf_counter()
    XB = np.ascontiguousarray(XB, dtype=np.int32)
    n = XB.shape[0]
    rng = np.random.default_rng(seed)
    L = min(n_landmarks, n)
    J = np.sort(rng.choice(n, size=L, replace=False)).astype(np.int64)
    leaf, attempts = _sample_prior_leaf_ids(
        XB, np.asarray(thr_len, np.int64), np.asarray(var_cumsum, np.float64),
        math.log(alpha), float(beta), bool(quick_decay), int(n_draws), int(rng.integers(0, 2**31 - 1)))
    counts = _comembership_counts(leaf, J)
    C = counts / n_draws
    H = C[J, :]
    H = 0.5 * (H + H.T)
    lam, V = np.linalg.eigh(H)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    keep = (lam > 1e-10 * lam[0]) & (lam > 0)
    keep[rank:] = False
    lam_r, V_r = lam[keep], V[:, keep]
    F = C @ V_r / np.sqrt(lam_r)
    e = 1.0 - np.sum(F * F, axis=1)
    if e.min() < -1e-9:
        raise ValueError(f"negative diagonal correction {e.min():.3g}: check the kernel")
    e = np.maximum(e, 0.0)
    info = {
        "n": n, "n_draws": n_draws, "attempts": int(attempts),
        "acceptance": n_draws / attempts, "n_landmarks": L, "rank": int(keep.sum()),
        "eigenvalues": lam.copy(), "e_mean": float(e.mean()),
        "e_quantiles": np.quantile(e, [0.0, 0.1, 0.5, 0.9, 1.0]),
        "seconds": time.perf_counter() - t0,
    }
    if n_audit and n > 1:
        I1 = rng.integers(0, n, size=n_audit)
        I2 = rng.integers(0, n, size=n_audit)
        same = I1 == I2
        I2[same] = (I2[same] + 1) % n
        emp = _pair_comembership(leaf, I1, I2)
        approx = np.sum(F[I1] * F[I2], axis=1)
        info["offdiag_rmse"] = float(np.sqrt(np.mean((approx - emp) ** 2)))
        info["offdiag_mean"] = float(emp.mean())
    if keep_draws:
        info["leaf"] = leaf
        info["counts"] = counts
    return Guide(F, e, J, info)


# --------------------------------------------------------------------------
# Histograms
# --------------------------------------------------------------------------

@njit(cache=True)
def _node_hist(XB, rows, w, wr, F, comp, hoff, H, R, n_comp):
    """Per (variable, bin) sums over a node's rows, one row per bin.

    Columns: 0 rows, 1 sum w, 2 sum w r, 3..3+R sum w F, then sum w over
    each completed-tree leaf column (comp[i, t] is row i's column in
    completed tree t).
    """
    p = XB.shape[1]
    T = comp.shape[1]
    out = np.zeros((H, 3 + R + n_comp))
    for q in range(rows.shape[0]):
        i = rows[q]
        wi = w[i]
        wri = wr[i]
        for v in range(p):
            b = hoff[v] + XB[i, v]
            out[b, 0] += 1.0
            out[b, 1] += wi
            out[b, 2] += wri
            for a in range(R):
                out[b, 3 + a] += wi * F[i, a]
            for t in range(T):
                out[b, 3 + R + comp[i, t]] += wi
    return out


@njit(cache=True)
def _rule_moments(hist, hoff, thr_len, flat_of, n_rules, R, nc, q, pc, sF, st, r2):
    """Left-child sums of every candidate rule, from a node histogram.

    Returns c = 2 m_L - m_I (rules x q), the rows / sum w / sum w r of each
    left child (rules x 3), the node totals (one histogram row's width), and
    m_I. Basis columns: R GP factors (scale sF), nc completed leaves (scale
    st), then current-tree leaves; only the node's own column pc (downdated,
    scale st r2) meets the node's rows.
    """
    ncol = hist.shape[1]
    tot = np.zeros(ncol)
    for b in range(hoff[0], hoff[0] + thr_len[0] + 1):
        for a in range(ncol):
            tot[a] += hist[b, a]
    mI = np.zeros(q)
    for a in range(R):
        mI[a] = sF * tot[3 + a]
    for a in range(nc):
        mI[R + a] = st * tot[3 + R + a]
    mI[pc] = st * r2 * tot[1]
    c = np.zeros((n_rules, q))
    left3 = np.empty((n_rules, 3))
    run = np.empty(ncol)
    for v in range(hoff.shape[0]):
        f0 = flat_of[v]
        if f0 < 0:
            continue
        for a in range(ncol):
            run[a] = 0.0
        for j in range(thr_len[v]):
            b = hoff[v] + j
            for a in range(ncol):
                run[a] += hist[b, a]
            f = f0 + j
            left3[f, 0] = run[0]
            left3[f, 1] = run[1]
            left3[f, 2] = run[2]
            for a in range(R):
                c[f, a] = 2.0 * sF * run[3 + a] - mI[a]
            for a in range(nc):
                c[f, R + a] = 2.0 * st * run[3 + R + a] - mI[R + a]
            c[f, pc] = 2.0 * st * r2 * run[1] - mI[pc]
    return c, left3, tot, mI


@njit(cache=True)
def _full_gram(w, wr, F, comp, n_comp, R):
    """Weighted cross products of the completed-tree columns and a root.

    Columns: completed-tree leaves 0..n_comp-1, then the root (all rows).
    Returns GA (n_comp+1)^2 of sum w over shared rows, GFA (R, n_comp+1) of
    sum w F, hA of sum w r.
    """
    n = w.shape[0]
    T = comp.shape[1]
    q = n_comp + 1
    GA = np.zeros((q, q))
    GFA = np.zeros((R, q))
    hA = np.zeros(q)
    for i in range(n):
        wi = w[i]
        for t in range(T):
            c = comp[i, t]
            hA[c] += wr[i]
            for a in range(R):
                GFA[a, c] += wi * F[i, a]
            GA[c, n_comp] += wi
            for t2 in range(T):
                GA[c, comp[i, t2]] += wi
        hA[n_comp] += wr[i]
        GA[n_comp, n_comp] += wi
        for a in range(R):
            GFA[a, n_comp] += wi * F[i, a]
    for c in range(n_comp):
        GA[n_comp, c] = GA[c, n_comp]
    return GA, GFA, hA


# --------------------------------------------------------------------------
# Block conditional SMC
# --------------------------------------------------------------------------

class _KCache:
    """Everything that depends on k (and the block's residual) only."""

    def __init__(self, k, r, sigma2, tau, guide):
        n = r.shape[0]
        if guide is None or k == 0:
            self.w = np.full(n, 1.0 / sigma2)
            self.R = 0
            self.Fs = np.zeros((n, 0))
        else:
            self.w = 1.0 / (sigma2 + k * tau * guide.e)
            self.R = guide.rank
            self.Fs = guide.F
        self.k = k
        self.wr = self.w * r
        self.rWr = float(r @ self.wr)
        self.sum_log_w = float(np.sum(np.log(self.w)))
        self.n = n
        if self.R:
            sF = math.sqrt(k * tau)
            WF = self.Fs * self.w[:, None]
            self.GFF = (k * tau) * (self.Fs.T @ WF)
            self.hF = sF * (WF.T @ r)
        else:
            self.GFF = np.zeros((0, 0))
            self.hF = np.zeros(0)


class _Tree:
    """A finished tree of a block: decisions in heap layout and row leaves."""
    __slots__ = ("split", "leaves", "leaf_rows")

    def __init__(self, split, leaves, leaf_rows):
        self.split = split          # heap -> (v, tau)
        self.leaves = leaves        # heap indices of leaves, increasing
        self.leaf_rows = leaf_rows  # list of row arrays, aligned with leaves


class _State:
    """One particle: completed trees, the tree being built, basis caches."""
    __slots__ = ("j", "trees", "comp", "n_comp", "kc", "cols", "G", "h", "loglik",
                 "queue", "split", "leaves", "done", "children", "expansion", "col_tree")

    def loglik_from(self, kc):
        """log N(r; 0, W^{-1} + D D^T) from J = I + G (Woodbury)."""
        q = self.G.shape[0]
        if q == 0:
            return -0.5 * (kc.n * LOG2PI - kc.sum_log_w + kc.rWr)
        try:
            Lc = np.linalg.cholesky(np.eye(q) + self.G)
        except np.linalg.LinAlgError:
            raise FloatingPointError("J is not positive definite")
        v = cho_solve((Lc, True), self.h)
        quad = kc.rWr - float(self.h @ v)
        logdet = 2.0 * float(np.sum(np.log(np.diag(Lc))))
        return -0.5 * (kc.n * LOG2PI - kc.sum_log_w + logdet + quad)


class BlockCSMC:
    """Conditional SMC for one block; see the module docstring."""

    def __init__(self, XB, thr_vals, thr_start, thr_len, log_s, alpha, beta, quick_decay,
                 guide=None, n_particles=32, ess_frac=0.5, order="treewise"):
        self.XB = np.ascontiguousarray(XB, dtype=np.int32)
        self.thr_vals = thr_vals
        self.thr_start = thr_start
        self.thr_len = np.asarray(thr_len, np.int64)
        self.log_s = log_s
        self.log_alpha = math.log(alpha)
        self.beta = float(beta)
        self.quick_decay = bool(quick_decay)
        self.guide = guide
        self.N = int(n_particles)
        self.ess_frac = float(ess_frac)
        if order not in ("treewise", "interleaved"):
            raise ValueError(f"unknown order {order!r}")
        if order == "interleaved" and guide is not None:
            raise ValueError("interleaved order has no GP guide")
        self.order = order
        p = self.XB.shape[1]
        self.hoff = np.zeros(p, np.int64)
        H = 0
        for v in range(p):
            self.hoff[v] = H
            H += self.thr_len[v] + 1
        self.H = H
        self.n = self.XB.shape[0]
        # Candidate rules, flattened: rule f splits variable t_var[f] at grid
        # index t_bin[f]. Its left child holds bins hoff[v]..hoff[v] + j, so
        # its sums are cum[t_hi[f]] - cum[t_lo[f]] of the cumulated
        # histogram (which has a leading zero row).
        t_var, t_bin = [], []
        self.flat_of = np.full(p, -1, np.int64)
        for v in range(p):
            if self.thr_len[v] == 0 or not np.isfinite(log_s[v]):
                continue
            self.flat_of[v] = len(t_var)
            t_var += [v] * int(self.thr_len[v])
            t_bin += list(range(int(self.thr_len[v])))
        self.t_var = np.asarray(t_var, np.int64)
        self.t_bin = np.asarray(t_bin, np.int64)
        self.t_lo = self.hoff[self.t_var]
        self.t_hi = self.t_lo + self.t_bin + 1
        self.t_logs = np.asarray(log_s, np.float64)[self.t_var]
        # Node totals: the whole segment of the first variable.
        self.tot_lo = int(self.hoff[0])
        self.tot_hi = int(self.hoff[0] + self.thr_len[0] + 1)

    # -- prior ------------------------------------------------------------
    def _p_split(self, depth):
        return _split_prob(depth, self.log_alpha, self.beta, self.quick_decay)

    def _bin_of(self, v, tau):
        g = self.thr_vals[self.thr_start[v]:self.thr_start[v] + self.thr_len[v]]
        j = int(np.searchsorted(g, tau, side="left"))
        if j >= len(g) or g[j] != tau:
            raise ValueError(f"threshold {tau} not on the grid of variable {v}")
        return j

    # -- states -----------------------------------------------------------
    def _initial_state(self, b):
        kc = self.kcache[b]
        s = _State()
        s.j = 0
        s.trees = ()
        s.comp = np.zeros((self.n, 0), np.int32)
        s.n_comp = 0
        s.kc = kc
        s.cols = []
        s.G = kc.GFF.copy()
        s.h = kc.hF.copy()
        s.queue = ()
        s.split = {}
        s.leaves = ()
        s.done = True
        s.children = {}
        s.expansion = None
        s.col_tree = ()
        if self.order == "interleaved":
            # All b roots at once; queue entries are (tree, heap, depth, col).
            st = math.sqrt(self.tau)
            s.j = b
            s.cols = [np.arange(self.n, dtype=np.int64)] * b
            s.G = np.full((b, b), self.tau * float(np.sum(kc.w)))
            s.h = np.full(b, st * float(np.sum(kc.wr)))
            s.queue = tuple((t, 0, 0, t) for t in range(b))
            s.col_tree = tuple(range(b))
            s.done = b == 0
        s.loglik = s.loglik_from(kc)
        return s

    def _start_tree(self, s, b):
        """Replace one GP term by an undecided root; returns (state, log H)."""
        key = ("root",)
        if key in s.children:
            t = s.children[key]
            return t, t.loglik - s.loglik
        j = s.j + 1
        kc = self.kcache[b - j]
        R = kc.R
        GA, GFA, hA = _full_gram(kc.w, kc.wr, kc.Fs, s.comp, s.n_comp, R)
        tau = self.tau
        sF = math.sqrt(kc.k * tau) if R else 0.0
        q = R + s.n_comp + 1
        G = np.empty((q, q))
        G[:R, :R] = kc.GFF
        G[:R, R:] = sF * math.sqrt(tau) * GFA
        G[R:, :R] = G[:R, R:].T
        G[R:, R:] = tau * GA
        h = np.empty(q)
        h[:R] = kc.hF
        h[R:] = math.sqrt(tau) * hA
        t = _State()
        t.j = j
        t.trees = s.trees
        t.comp = s.comp
        t.n_comp = s.n_comp
        t.kc = kc
        t.cols = [np.arange(self.n, dtype=np.int64)]   # current-tree columns
        t.G = G
        t.h = h
        t.queue = ((j - 1, 0, 0, 0),)                    # (tree, heap, depth, current col)
        t.col_tree = (j - 1,)                            # tree of each current col
        t.split = {}
        t.leaves = ()
        t.done = False
        t.children = {}
        t.expansion = None
        t.loglik = t.loglik_from(kc)
        s.children[key] = t
        return t, t.loglik - s.loglik

    def _col_index(self, s, cur):
        return s.kc.R + s.n_comp + cur

    def _overlap_columns(self, s):
        """Row -> basis column maps (offset by R) of every column that can
        share rows with the current node: completed leaves, and in the
        interleaved order the open leaves of the other trees."""
        if self.order == "treewise" or len(s.cols) == 0:
            return s.comp, s.n_comp
        tree = s.queue[0][0]
        others = sorted({y for y in s.col_tree if y != tree})
        memb = np.empty((self.n, s.comp.shape[1] + len(others)), np.int32)
        memb[:, :s.comp.shape[1]] = s.comp
        for a, y in enumerate(others):
            col = memb[:, s.comp.shape[1] + a]
            for c, yc in enumerate(s.col_tree):
                if yc == y:
                    col[s.cols[c]] = s.n_comp + c
        return memb, s.n_comp + len(s.cols)

    def _expand(self, s):
        """Scores of every decision at the state's current node.

        Returns a dict with stop (log mass of stopping), scores (log mass of
        each flattened rule, -inf if illegal; None if the node cannot
        split), logD (log total mass), and the left-child and node sums
        used to build the children.
        """
        if s.expansion is not None:
            return s.expansion
        kc = s.kc
        tau = self.tau
        R = kc.R
        nc = s.n_comp
        _, heap, depth, cur = s.queue[0]
        rows = s.cols[cur]
        nI = rows.shape[0]
        pc = self._col_index(s, cur)
        ps = self._p_split(depth)
        log_stop = math.log1p(-ps) if ps < 1.0 else -np.inf
        log_ps = math.log(ps) if ps > 0.0 else -np.inf
        exp = {"stop": log_stop, "scores": None, "logD": log_stop}
        if log_ps == -np.inf or nI < 2 or self.t_var.shape[0] == 0:
            s.expansion = exp
            return exp
        # Downdated basis: the parent column scaled by 1/sqrt(2).
        r2 = math.sqrt(0.5)
        G0 = s.G.copy()
        G0[pc, :] *= r2
        G0[:, pc] *= r2
        h0 = s.h.copy()
        h0[pc] *= r2
        q = G0.shape[0]
        L0 = np.linalg.cholesky(np.eye(q) + G0)
        v0 = cho_solve((L0, True), h0)
        loglik0 = -0.5 * (kc.n * LOG2PI - kc.sum_log_w + 2.0 * np.sum(np.log(np.diag(L0)))
                          + kc.rWr - float(h0 @ v0))
        delta0 = loglik0 - s.loglik
        comp, nc_all = self._overlap_columns(s)
        hist = _node_hist(self.XB, rows, kc.w, kc.wr, kc.Fs, comp, self.hoff, self.H, R, nc_all)
        sF = math.sqrt(kc.k * tau) if R else 0.0
        st = math.sqrt(tau)
        rho = 0.5 * tau
        c, left, tot, mI = _rule_moments(hist, self.hoff, self.thr_len, self.flat_of,
                                         self.t_var.shape[0], R, nc_all, q, pc, sF, st, r2)
        wI, SI = tot[1], tot[2]
        Y = solve_triangular(L0, c.T, lower=True, check_finite=False)
        U = wI - np.einsum("ij,ij->j", Y, Y)
        V = (2.0 * left[:, 2] - SI) - c @ v0
        nL = left[:, 0]
        legal = (nL > 0.5) & (nL < nI - 0.5)
        if np.any(U[legal] < -1e-8 * max(1.0, wI)):
            raise FloatingPointError(f"U < 0 at a split: {U[legal].min():.3g}")
        U = np.maximum(U, 0.0)
        scores = (log_ps + self.t_logs + delta0 - 0.5 * np.log1p(rho * U)
                  + rho * V * V / (2.0 * (1.0 + rho * U)))
        scores[~legal] = -np.inf
        mx = max(log_stop, float(scores.max()))
        exp["logD"] = mx + math.log(math.exp(log_stop - mx) + float(np.sum(np.exp(scores - mx))))
        exp["scores"] = scores
        exp["left"] = left
        exp["c"] = c
        exp["mI"] = mI
        exp["tot"] = tot
        s.expansion = exp
        return exp

    def _sample_action(self, exp, rng):
        """Stop (None) or a flattened rule index, with probability mass / D."""
        if exp["scores"] is None:
            return None
        logD = exp["logD"]
        u = rng.random()
        p_stop = math.exp(exp["stop"] - logD)
        if u < p_stop:
            return None
        pr = np.exp(exp["scores"] - logD)
        cs = p_stop + np.cumsum(pr)
        f = int(np.searchsorted(cs, u, side="right"))
        f = min(f, len(pr) - 1)   # rounding at the top end
        while pr[f] == 0.0:
            f -= 1
        return f

    def _apply(self, s, action):
        """The state after `action` at the current node (memoised)."""
        key = -1 if action is None else action
        if key in s.children:
            return s.children[key]
        tree, heap, depth, cur = s.queue[0]
        t = _State()
        t.j = s.j
        t.trees = s.trees
        t.comp = s.comp
        t.n_comp = s.n_comp
        t.kc = s.kc
        t.children = {}
        t.expansion = None
        t.col_tree = s.col_tree
        if action is None:
            t.cols = s.cols
            t.G = s.G
            t.h = s.h
            t.loglik = s.loglik
            t.queue = s.queue[1:]
            t.split = s.split
            t.leaves = s.leaves + ((tree, heap, cur),)
        else:
            v, jb = int(self.t_var[action]), int(self.t_bin[action])
            exp = self._expand(s)
            kc = s.kc
            R = kc.R
            nc = s.n_comp
            tau = self.tau
            st = math.sqrt(tau)
            sF = math.sqrt(kc.k * tau) if R else 0.0
            rows = s.cols[cur]
            go_left = self.XB[rows, v] <= jb
            rl, rr = rows[go_left], rows[~go_left]
            # Sums over the left child from the cumulated histogram; the
            # right child's are the node totals minus these.
            lft = exp["left"][action]
            tot = exp["tot"]
            wI, SI = tot[1], tot[2]
            wl, Sl = lft[1], lft[2]
            mL = 0.5 * (exp["c"][action] + exp["mI"])   # sF sum_L w F, st sum_L w per leaf
            pc = self._col_index(s, cur)
            new_cur = len(s.cols)
            q = s.G.shape[0]
            G = np.zeros((q + 1, q + 1))
            G[:q, :q] = s.G
            h = np.zeros(q + 1)
            h[:q] = s.h
            # Gram entries of a child column sqrt(tau) a_x: with the GP
            # columns sqrt(tau) sF sum_x w F, with a completed leaf c
            # tau sum_{x and c} w.
            nc_all = tot.shape[0] - 3 - R
            GF_L = st * mL[:R]
            GC_L = st * mL[R:R + nc_all]
            GF_R = st * sF * tot[3:3 + R] - GF_L
            GC_R = tau * tot[3 + R:] - GC_L
            if nc_all > nc:
                # Open leaves of the node's own tree are disjoint from it.
                own = [nc + c for c, y in enumerate(s.col_tree) if y == tree]
                GC_L[own] = 0.0
                GC_R[own] = 0.0
            # Left child takes the parent's column, the right child is new.
            for col, GF, GC, wx, Sx in ((pc, GF_L, GC_L, wl, Sl), (q, GF_R, GC_R, wI - wl, SI - Sl)):
                G[col, :] = 0.0
                G[:, col] = 0.0
                if R:
                    G[col, :R] = GF
                    G[:R, col] = GF
                if nc_all:
                    G[col, R:R + nc_all] = GC
                    G[R:R + nc_all, col] = GC
                G[col, col] = tau * wx
                h[col] = st * Sx
            t.G = G
            t.h = h
            t.cols = list(s.cols)
            t.cols[cur] = rl
            t.cols.append(rr)
            t.col_tree = s.col_tree + (tree,)
            t.queue = s.queue[1:] + ((tree, 2 * heap + 1, depth + 1, cur),
                                     (tree, 2 * heap + 2, depth + 1, new_cur))
            t.split = dict(s.split)
            t.split[(tree, heap)] = (v, self.thr_vals[self.thr_start[v] + jb])
            t.leaves = s.leaves
            t.loglik = t.loglik_from(kc)
        t.done = len(t.queue) == 0
        if t.done:
            t = self._finish_tree(t)
        s.children[key] = t
        return t

    def _finish_tree(self, t):
        """Close the current trees: record them and fold their leaves into comp.

        Leaves are (tree, heap, col); the current-tree columns are reordered
        to (tree, heap) order and become completed leaf columns.
        """
        leaves = sorted(t.leaves)
        tree_ids = sorted({tr for tr, _, _ in leaves})
        R = t.kc.R
        q_old = R + t.n_comp
        new_comp = np.empty((self.n, t.comp.shape[1] + len(tree_ids)), np.int32)
        new_comp[:, :t.comp.shape[1]] = t.comp
        trees = []
        col = t.n_comp
        for a, tr in enumerate(tree_ids):
            mine = [(h, c) for x, h, c in leaves if x == tr]
            rows = [t.cols[c] for _, c in mine]
            for rr in rows:
                new_comp[rr, t.comp.shape[1] + a] = col
                col += 1
            split = {h: vt for (x, h), vt in t.split.items() if x == tr}
            trees.append(_Tree(split, [h for h, _ in mine], rows))
        idx = list(range(q_old)) + [q_old + c for _, _, c in leaves]
        t.G = t.G[np.ix_(idx, idx)]
        t.h = t.h[idx]
        t.comp = new_comp
        t.n_comp = col
        t.trees = t.trees + tuple(trees)
        t.cols = []
        t.col_tree = ()
        t.split = {}
        t.leaves = ()
        t.queue = ()
        return t

    # -- one block --------------------------------------------------------
    def run(self, r, sigma2, tau, ref_trees, rng, b=None, diagnostics=None):
        """Conditional SMC update of one block.

        ref_trees: list of (vars, thresholds) heap arrays of the current
        block, in construction order, or None for an unconditional run
        (then b must be given). Returns the selected _State and a
        diagnostics dict, whose logZ is the SMC estimate of the block's
        normalising constant (unbiased only when unconditional).
        """
        conditional = ref_trees is not None
        b = len(ref_trees) if b is None else b
        r = np.asarray(r, dtype=np.float64)
        self.tau = float(tau)
        self.kcache = {k: _KCache(k, r, float(sigma2), self.tau, self.guide) for k in range(b + 1)}
        N = self.N
        root = self._initial_state(b)
        P = [root] * N
        logW = np.full(N, -math.log(N))
        logZ = root.loglik
        diag = {"resample": 0, "stages": 0, "min_ess": float(N), "logH_sd": [], "root_ess": []}
        treewise = self.order == "treewise"
        for j in (range(1, b + 1) if treewise else (b,)):
            first = treewise
            while True:
                if not first and all(s.done for s in P):
                    break
                w = np.exp(logW - logW.max())
                ess = w.sum() ** 2 / np.sum(w * w)
                diag["min_ess"] = min(diag["min_ess"], ess)
                if ess < self.ess_frac * N:
                    w /= w.sum()
                    anc = rng.choice(N, size=N, p=w)
                    if conditional:
                        anc[0] = 0
                    P = [P[a] for a in anc]
                    logW[:] = -math.log(N)
                    diag["resample"] += 1
                logG = np.zeros(N)
                newP = list(P)
                logH = np.zeros(N)
                for i in range(N):
                    s = P[i]
                    if first:
                        s, logH[i] = self._start_tree(s, b)
                    elif s.done:
                        continue
                    exp = self._expand(s)
                    logG[i] = logH[i] + exp["logD"]
                    if i == 0 and conditional:
                        tree, heap = s.queue[0][:2]
                        ref_vars, ref_thr = ref_trees[tree]
                        if heap < len(ref_vars) and ref_vars[heap] >= 0:
                            v = int(ref_vars[heap])
                            ok = self.flat_of[v] >= 0 and exp["scores"] is not None
                            action = int(self.flat_of[v]) + self._bin_of(v, ref_thr[heap])
                            ok = ok and np.isfinite(exp["scores"][action])
                        else:
                            action = None
                            ok = np.isfinite(exp["stop"])
                        if not ok:
                            raise ValueError("reference decision has zero proposal mass")
                    else:
                        action = self._sample_action(exp, rng)
                    newP[i] = self._apply(s, action)
                if first:
                    diag["logH_sd"].append(float(np.std(logH)))
                    wh = np.exp(logW + logH - np.max(logW + logH))
                    diag["root_ess"].append(float(wh.sum() ** 2 / np.sum(wh * wh)))
                P = newP
                logV = logW + logG
                inc = float(np.max(logV) + math.log(np.sum(np.exp(logV - np.max(logV)))))
                logZ += inc
                logW = logV - inc
                diag["stages"] += 1
                first = False
        assert all(s.j == b and s.done for s in P)
        w = np.exp(logW - logW.max())
        w /= w.sum()
        sel = int(rng.choice(N, p=w))
        diag["selected_ref"] = sel == 0 or P[sel] is P[0]
        diag["final_ess"] = float(1.0 / np.sum(w * w))
        diag["max_weight"] = float(w.max())
        diag["logZ"] = logZ
        diag["n_distinct"] = len({id(s) for s in P})
        return P[sel], diag


def tree_to_heap(tree, n_rows, dtype=np.float32):
    """Heap arrays (vars, thresholds, n, leaf_ids) of a finished _Tree."""
    max_h = max(list(tree.split) + list(tree.leaves))
    size = 8
    while size < max_h + 1:
        size *= 2
    vars_ = np.full(size, -2, np.int32)
    thr = np.full(size, np.nan, dtype)
    n = np.zeros(size, np.int32)
    leaf_ids = np.empty(n_rows, np.int32)
    for h, (v, tau) in tree.split.items():
        vars_[h] = v
        thr[h] = tau
    for h, rows in zip(tree.leaves, tree.leaf_rows):
        vars_[h] = -1
        n[h] = rows.shape[0]
        leaf_ids[rows] = h
    # Internal node counts: children sum to the parent.
    for h in sorted(tree.split, reverse=True):
        n[h] = n[2 * h + 1] + n[2 * h + 2]
    return vars_, thr, n, leaf_ids


def _leaf_posterior(state, r, sigma2, tau):
    """Cholesky factor of the precision I / tau + A^T A / sigma2 of all leaf
    values of a finished block, and their conditional mean."""
    comp = state.comp
    q = state.n_comp
    AtA = np.zeros((q, q))
    T = comp.shape[1]
    for t in range(T):
        for t2 in range(T):
            np.add.at(AtA, (comp[:, t], comp[:, t2]), 1.0)
    Atr = np.zeros(q)
    for t in range(T):
        np.add.at(Atr, comp[:, t], r)
    Q = np.eye(q) / tau + AtA / sigma2
    Lq = np.linalg.cholesky(Q)
    return Lq, cho_solve((Lq, True), Atr / sigma2)


def joint_leaf_draw(state, r, sigma2, tau, rng):
    """Leaf values of all trees of a finished block from their joint
    conditional: precision I / tau + A^T A / sigma2, shift A^T r / sigma2."""
    Lq, mean = _leaf_posterior(state, r, sigma2, tau)
    eps = rng.standard_normal(state.n_comp)
    return mean + solve_triangular(Lq.T, eps, lower=False)


def block_conditional_mean(state, r, sigma2, tau):
    """The block's fit at the training rows with every leaf value at its
    conditional mean given the block's structures."""
    _, mean = _leaf_posterior(state, r, sigma2, tau)
    return mean[state.comp].sum(axis=1)
