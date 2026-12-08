"""Robust modification of the Gioia–Lauro method: Huber and LTS (specification: notes/robust_method.md).

For each configuration z = (x, y) in the box, the estimate β̂ᴸ(z) minimizes Φᴸ(β; z) with residuals
rᵢ = yᵢ − β₀ − β₁·xᵢ (robust_method.md, sec. 2). The coefficient intervals and the corridor are
[inf, sup] over the box (sec. 3).
"""
import itertools
from functools import lru_cache

import numpy as np
from scipy.optimize import differential_evolution, minimize

from src import gioia_lauro as gl


class HuberError(RuntimeError):
    pass


# ---------------------------------------------------------------- Huber, single configuration (sec. 5.1)

def huber_objective(b0, b1, x, y, delta):
    """Φ(β; z) = Σ ρ_δᵢ(rᵢ), where ρ_δ(r) = r²/2 if |r| ≤ δ, else δ|r| − δ²/2 (robust_method.md, sec. 2)."""
    a = np.abs(y - b0 - b1 * x)
    return float(np.where(a <= delta, 0.5 * a * a, delta * a - 0.5 * delta * delta).sum())


def huber_fit(x, y, delta, max_iter=100, tol=1e-12):
    """Huber regression with thresholds δᵢ, by generalized Newton on the Q/L partition with step halving.

    Newton terminates exactly once the partition stabilizes. If the quadratic zone has fewer than two points
    with distinct x, or Newton stalls, _huber_nested is used.
    Returns (b0, b1, Q), where Q masks the points with |rᵢ| ≤ δᵢ at the solution.
    Raises HuberError if there is no convergence.
    """
    x, y, delta = (np.asarray(a, float) for a in (x, y, delta))
    b0, b1 = gl.ols(x, y)
    phi = huber_objective(b0, b1, x, y, delta)
    for _ in range(max_iter):
        r = y - b0 - b1 * x
        Q = np.abs(r) <= delta
        if _degenerate_q(x, Q):
            return _huber_nested(x, y, delta)
        L = ~Q
        sd = delta[L] * np.sign(r[L])
        xq = x[Q]
        M = np.array([[Q.sum(), xq.sum()], [xq.sum(), xq @ xq]])
        v = np.array([y[Q].sum() + sd.sum(), xq @ y[Q] + sd @ x[L]])
        try:
            nb0, nb1 = np.linalg.solve(M, v)
        except np.linalg.LinAlgError:
            # The x of the Q points differ by ~1e-9: _degenerate_q passed, but the matrix is exactly singular
            # in floating point. The fallback solver is exact in this case too.
            return _huber_nested(x, y, delta)
        nr = y - nb0 - nb1 * x
        # The partition is stable only if both the Q/L zones and the residual signs in L are unchanged.
        if np.array_equal(np.abs(nr) <= delta, Q) and np.array_equal(np.sign(nr[L]), np.sign(r[L])):
            _check_kkt(nb0, nb1, x, y, delta)
            return nb0, nb1, Q
        # Step halving guarantees that Φ decreases.
        t, nphi = 1.0, huber_objective(nb0, nb1, x, y, delta)
        while nphi > phi + 1e-15 * max(1.0, abs(phi)) and t > 1e-12:
            t /= 2
            nb0, nb1 = b0 + t * (nb0 - b0), b1 + t * (nb1 - b1)
            nphi = huber_objective(nb0, nb1, x, y, delta)
        if abs(nb0 - b0) + abs(nb1 - b1) <= tol * (1 + abs(b0) + abs(b1)):
            return _huber_nested(x, y, delta)
        b0, b1, phi = nb0, nb1, nphi
    return _huber_nested(x, y, delta)


def _huber_location(e, delta):
    """Exact argmin_c Σ ρ_δᵢ(eᵢ − c).

    S(c) = Σ clip(eᵢ − c, −δᵢ, δᵢ) is non-increasing and linear between the points eᵢ ± δᵢ, so its root
    is found exactly. If S = 0 on a whole segment, its midpoint is taken.
    """
    bp = np.sort(np.concatenate([e - delta, e + delta]))
    S = np.clip(e[None, :] - bp[:, None], -delta, delta).sum(axis=1)
    zeros = np.flatnonzero(np.abs(S) <= 1e-14 * delta.sum())
    if zeros.size:
        return 0.5 * (bp[zeros[0]] + bp[zeros[-1]])
    k = int(np.argmax(S < 0))
    return bp[k - 1] + S[k - 1] * (bp[k] - bp[k - 1]) / (S[k - 1] - S[k])


def _huber_nested(x, y, delta):
    """Fallback solver for < 2 points in the quadratic zone (a nearly L1 regime).

    g(b1) = min_b0 Φ(b0, b1) is convex. The inner minimum is found exactly (_huber_location), the outer one
    by Brent's method on [min, max] of the pairwise slopes. The Huber optimum is a weighted OLS
    with weights ψ(rᵢ)/rᵢ ∈ (0, 1], and the slope of such an OLS is a weighted average of the pairwise slopes,
    so it is guaranteed to lie in this segment.
    """
    from scipy.optimize import minimize_scalar

    i, j = np.triu_indices(len(x), 1)
    ok = x[j] != x[i]
    slopes = (y[j] - y[i])[ok] / (x[j] - x[i])[ok]
    lo, hi = slopes.min(), slopes.max()

    def g(b1):
        e = y - b1 * x
        b0 = _huber_location(e, delta)
        return huber_objective(b0, b1, x, y, delta)

    # The tolerance is relative to the scale of the OLS slope, not to the segment bounds: if two points have almost
    # equal x, their pairwise slope is huge (~10¹³), and a tolerance relative to the bounds would be too coarse.
    scale = max(1.0, abs(gl.ols(x, y)[1])) if np.ptp(x) > 0 else 1.0
    if hi - lo <= 1e-15 * max(1.0, abs(hi)):
        b1 = lo
    else:
        b1 = minimize_scalar(g, bounds=(lo, hi), method="bounded",
                             options={"xatol": 1e-12 * scale, "maxiter": 2000}).x
    b0 = _huber_location(y - b1 * x, delta)
    b0, b1 = _polish(b0, b1, x, y, delta)
    _check_kkt(b0, b1, x, y, delta, rtol=1e-6)
    return b0, b1, np.abs(y - b0 - b1 * x) <= delta


def _degenerate_q(x, Q):
    """Fewer than two points in the quadratic zone, or their x (almost) coincide: the system for β is singular."""
    return Q.sum() < 2 or np.ptp(x[Q]) <= 1e-9 * max(1.0, np.abs(x).max())


def _polish(b0, b1, x, y, delta):
    """Refines an approximate solution exactly by solving the linear system for its Q/L partition (sec. 5.1).

    The result is accepted only if the partition and the signs in L are unchanged, i.e. it is the exact optimum.
    Otherwise the input is returned.
    """
    r = y - b0 - b1 * x
    Q = np.abs(r) <= delta
    if _degenerate_q(x, Q):
        return b0, b1
    L = ~Q
    xq = x[Q]
    sd = delta[L] * np.sign(r[L])
    M = np.array([[Q.sum(), xq.sum()], [xq.sum(), xq @ xq]])
    try:
        nb0, nb1 = np.linalg.solve(M, [y[Q].sum() + sd.sum(), xq @ y[Q] + sd @ x[L]])
    except np.linalg.LinAlgError:  # numerically singular partition: keep the input solution
        return b0, b1
    nr = y - nb0 - nb1 * x
    if np.array_equal(np.abs(nr) <= delta, Q) and np.array_equal(np.sign(nr[L]), np.sign(r[L])):
        return nb0, nb1
    return b0, b1


def _check_kkt(b0, b1, x, y, delta, rtol=1e-7):
    """Optimality condition Σ ψ(rᵢ)·(1, xᵢ) = 0, where ψ(r) = clip(r, −δ, δ)."""
    psi = np.clip(y - b0 - b1 * x, -delta, delta)
    g = np.array([psi.sum(), psi @ x])
    scale = np.abs(delta).sum() * (1 + np.abs(x).max())
    if np.abs(g).max() > rtol * scale:
        raise HuberError(f"порушено умову оптимальності: {g}")


def huber_value_and_grad(z, n, delta, x0=None):
    """q = β̂₁ (x0=None) or β̂₀ + β̂₁·x0 for the Huber estimate of configuration z, and the gradient of q in z.

    The gradient is valid within the region where the Q/L partition is constant (robust_method.md, sec. 5.1):
      ∂β/∂y_k = M⁻¹(1, x_k) if k∈Q, and 0 if k∈L;
      ∂β/∂x_k = M⁻¹(−β₁, r_k − x_k·β₁) if k∈Q, and M⁻¹(0, δ_k·s_k) if k∈L.
    """
    x, y = z[:n], z[n:]
    b0, b1, Q = huber_fit(x, y, delta)
    c = np.array([0.0, 1.0]) if x0 is None else np.array([1.0, x0])
    val = float(c @ np.array([b0, b1]))
    if _degenerate_q(x, Q):
        return val, np.zeros(2 * n)
    r = y - b0 - b1 * x
    xq = x[Q]
    M = np.array([[Q.sum(), xq.sum()], [xq.sum(), xq @ xq]])
    try:
        u = np.linalg.solve(M.T, c)  # cᵀ M⁻¹
    except np.linalg.LinAlgError:  # numerically singular partition: same as the _degenerate_q case
        return val, np.zeros(2 * n)
    gy = np.where(Q, u[0] + u[1] * x, 0.0)
    ax = np.where(Q, -b1, 0.0)
    bx = np.where(Q, r - x * b1, delta * np.sign(r))
    gx = u[0] * ax + u[1] * bx
    return val, np.concatenate([gx, gy])


def huber_q(x, y, delta, x0=None):
    b0, b1, _ = huber_fit(x, y, delta)
    return b1 if x0 is None else b0 + b1 * x0


# ---------------------------------------------------------------- LTS, single configuration (sec. 5.3)

@lru_cache(maxsize=None)
def subsets(n, h):
    """All subsets of size h of {0..n−1}, in lexicographic order."""
    return np.array(list(itertools.combinations(range(n), h)), dtype=int)


def lts_fit(x, y, h):
    """LTS by exhaustive search over subsets: OLS on the best H (robust_method.md, sec. 5.3).

    Returns (b0, b1, H). If several H attain the minimum, the first one is taken.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    C = subsets(len(x), h)
    xs, ys = x[C], y[C]
    xm, ym = xs.mean(axis=1), ys.mean(axis=1)
    dx = xs - xm[:, None]
    sxx = (dx * dx).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        b1 = (dx * (ys - ym[:, None])).sum(axis=1) / sxx
    b0 = ym - b1 * xm
    rss = ((ys - b0[:, None] - b1[:, None] * xs) ** 2).sum(axis=1)
    rss[~(sxx > 0)] = np.inf
    k = int(np.argmin(rss))
    return b0[k], b1[k], C[k]


def lts_q(x, y, h, x0=None):
    b0, b1, _ = lts_fit(x, y, h)
    return b1 if x0 is None else b0 + b1 * x0


# ---------------------------------------------------------------- Huber thresholds (sec. 4)

def statistical_delta(x_center, y_center):
    """δ = 1.345·s, s = 1.4826·median|rᵢ|, with residuals from LTS with h = ⌊(n+p+1)/2⌋ at the center configuration.

    Returns an array of n equal thresholds.
    """
    x_center, y_center = np.asarray(x_center, float), np.asarray(y_center, float)
    n = len(x_center)
    b0, b1, _ = lts_fit(x_center, y_center, (n + 2 + 1) // 2)
    s = 1.4826 * np.median(np.abs(y_center - b0 - b1 * x_center))
    return np.full(n, 1.345 * s)


# ---------------------------------------------------------------- Huber: min/max over the box (sec. 5.2)

def _box(xlo, xhi, ylo, yhi):
    xlo, xhi, ylo, yhi = (np.asarray(a, float) for a in (xlo, xhi, ylo, yhi))
    return xlo, xhi, ylo, yhi, np.concatenate([xlo, ylo]), np.concatenate([xhi, yhi])


def huber_extremum(xlo, xhi, ylo, yhi, delta, x0=None, sense=1, n_random=40, top_k=10, seed=0):
    """Inner estimate of the max (sense=+1) or min (sense=−1) of q for Huber over the box.

    Candidates:
    - the optimum of the Gioia–Lauro OLS problem for the same quantity;
    - the best x vertices, with y optimal for OLS;
    - the center;
    - random vertices of the z box and random points.
    The candidates are ranked by the Huber estimate, then L-BFGS-B starts from the top_k best
    and from top_k/2 randomly chosen ones.
    Returns (value, z*, nonunique). nonunique=True means that fewer than two points of z* are in the quadratic zone,
    so the Huber estimate there may be non-unique (robust_method.md, sec. 6, item 4).
    """
    xlo, xhi, ylo, yhi, lo, hi = _box(xlo, xhi, ylo, yhi)
    delta = np.asarray(delta, float)
    n = len(xlo)
    rng = np.random.default_rng(seed)
    cands = []
    _, xs, ys, _ = gl.extremum(xlo, xhi, ylo, yhi, x0, sense, seed=seed)
    cands.append(np.concatenate([xs, ys]))
    X = gl.candidate_x(xlo, xhi, max_vertex_starts=256, n_random=0, seed=seed)
    order = np.argsort(-sense * gl.q_batch(X, ylo, yhi, x0, sense))[:8]
    for i in order:
        cands.append(np.concatenate([X[i], gl.best_y(X[i], ylo, yhi, x0, sense)]))
    cands.append((lo + hi) / 2)
    for _ in range(n_random):
        cands.append(np.where(rng.random(2 * n) < 0.5, lo, hi))
        cands.append(lo + rng.random(2 * n) * (hi - lo))

    vals = np.array([sense * huber_q(c[:n], c[n:], delta, x0) for c in cands])
    order = np.argsort(-vals)
    extra = rng.choice(order[top_k:], size=min(top_k // 2, len(order) - top_k), replace=False)
    best_v, best_z = vals[order[0]], cands[order[0]]
    fun = lambda z: tuple(-sense * t for t in huber_value_and_grad(z, n, delta, x0))
    bounds = list(zip(lo, hi))
    for i in np.concatenate([order[:top_k], extra]).astype(int):
        res = minimize(fun, cands[i], jac=True, method="L-BFGS-B", bounds=bounds)
        z = np.clip(res.x, lo, hi)
        v = sense * huber_q(z[:n], z[n:], delta, x0)
        if v > best_v:
            best_v, best_z = v, z
    nonunique = bool(_degenerate_q(best_z[:n], huber_fit(best_z[:n], best_z[n:], delta)[2]))
    return sense * best_v, best_z, nonunique


def de_check_z(q_fun, lo, hi, sense, seed=0, maxiter=300, popsize=15, polish=True):
    """Independent check: differential evolution over the free coordinates of z. q_fun(z) → q."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    free = np.flatnonzero(hi > lo)

    def f(u):
        z = lo.copy()
        z[free] = u
        return -sense * q_fun(z)

    res = differential_evolution(f, list(zip(lo[free], hi[free])), seed=seed, maxiter=maxiter,
                                 popsize=popsize, tol=1e-10, polish=polish)
    return -sense * res.fun


# ---------------------------------------------------------------- LTS: min/max over the box (sec. 5.4)

def lts_extremum(xlo, xhi, ylo, yhi, h, x0=None, sense=1, seed=0, max_corner_combos=64, de_when_gap=True,
                 gl_cache=None, cache_key=None, constrained_top=0):
    """Outer (guaranteed) and inner (attained) bounds of the sup (sense=+1) or inf (sense=−1) for LTS.

    Outer: max over H of the Gioia–Lauro optimum on the subsample H (robust_method.md, sec. 5.4).
    Inner: the subsets H are visited in decreasing order of their Gioia–Lauro optimum. The points of H are put
    into the optimal configuration, and for the points outside H the corner combinations of their rectangles
    are enumerated (all 4^(n−h), or a random sample of max_corner_combos). The LTS value at each such
    configuration is attainable. The search stops as soon as the attained bound is no less than the optimum
    of the next H: the remaining subsets cannot give a larger value. The result is exact only if the attained
    bound equals the outer one (see the gap check below).
    If the bounds still differ after the search:
    - constrained_top > 0: for that many best H, solve the smooth problem "maximize the Gioia–Lauro estimate
      on H subject to H remaining the optimal LTS subset" (SLSQP, _lts_constrained);
    - de_when_gap=True: the inner bound is improved by DE.
    Every value found is recomputed with exact LTS, so the inner bound stays attainable.
    gl_cache (dict) and cache_key(H) allow reusing Gioia–Lauro extrema on subsets with identical data
    (stage 5); the computations are deterministic, so the result does not depend on the cache.
    Returns (inner, outer, z_inner, H_outer).
    """
    xlo, xhi, ylo, yhi, lo, hi = _box(xlo, xhi, ylo, yhi)
    n = len(xlo)
    rng = np.random.default_rng(seed)
    per_H = []
    for H in subsets(n, h):
        key = None if gl_cache is None else (h, x0, sense, seed, cache_key(H))
        if key is not None and key in gl_cache:
            v, xs, ys = gl_cache[key]
        else:
            v, xs, ys, _ = gl.extremum(xlo[H], xhi[H], ylo[H], yhi[H], x0, sense, seed=seed, max_vertex_starts=2 ** h)
            if key is not None:
                gl_cache[key] = (v, xs, ys)
        per_H.append((sense * v, H, xs, ys))
    per_H.sort(key=lambda t: -t[0])
    outer, H_outer = per_H[0][0], per_H[0][1]

    inner, z_inner = -np.inf, None
    for val, H, xs, ys in per_H:
        if inner >= val - 1e-12 * max(1.0, abs(val)):
            break
        out = np.setdiff1d(np.arange(n), H)
        combos = list(itertools.product(range(4), repeat=len(out)))
        if len(combos) > max_corner_combos:
            combos = [combos[i] for i in rng.choice(len(combos), max_corner_combos, replace=False)]
        x, y = np.empty(n), np.empty(n)
        x[H], y[H] = xs, ys
        for cmb in combos:
            for j, c in zip(out, cmb):
                x[j] = xhi[j] if c & 1 else xlo[j]
                y[j] = yhi[j] if c & 2 else ylo[j]
            q = sense * lts_q(x, y, h, x0)
            if q > inner:
                inner, z_inner = q, np.concatenate([x, y])

    gap = lambda: outer - inner > 1e-9 * max(1.0, abs(outer))
    if constrained_top and np.any(hi > lo) and gap():
        C = subsets(n, h)
        for val, H, _, _ in per_H[:constrained_top]:
            if inner >= val - 1e-12 * max(1.0, abs(val)):
                break
            v, z = _lts_constrained(lo, hi, H, C, h, x0, sense, z_inner)
            if v > inner:
                inner, z_inner = v, z
    # A degenerate box (no free coordinates) already has an exact inner bound. LTS is discontinuous,
    # so DE runs with polish=False, and its initial population includes the best configuration found so far.
    if de_when_gap and np.any(hi > lo) and gap():
        v, z = _de_lts(lo, hi, h, x0, sense, z_inner, seed)
        if sense * v > inner:
            inner, z_inner = sense * v, z
    return sense * inner, sense * outer, z_inner, H_outer


def _rss_all(z, C):
    """OLS RSS on each subset (row) of C for configuration z; degenerate subsets get a huge value."""
    n = len(z) // 2
    xs, ys = z[:n][C], z[n:][C]
    dx = xs - xs.mean(axis=1, keepdims=True)
    dy = ys - ys.mean(axis=1, keepdims=True)
    sxx = (dx * dx).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        b1 = (dx * dy).sum(axis=1) / sxx
        rss = ((dy - b1[:, None] * dx) ** 2).sum(axis=1)
    return np.where(sxx > 0, rss, 1e300)


def _lts_constrained(lo, hi, H, C, h, x0, sense, z_start):
    """Own derivation (robust_method.md, sec. 5.4, stage 5 addendum).

    max_z sense·q_GL(z_H) subject to RSS_G(z) ≥ RSS_H(z) for all G ≠ H (H is the optimal LTS subset)
    and z in the box. Solved by SLSQP from two starts (z_start and the box center). The result is checked with
    exact LTS, so the returned value sense·q is attainable. Returns (sense·q, z).
    """
    from scipy.optimize import minimize as _minimize

    n = len(lo) // 2
    k = int(np.flatnonzero((C == H).all(axis=1))[0])
    others = np.delete(np.arange(len(C)), k)
    idx = np.concatenate([H, n + H])

    def f(z):
        v, g = gl._value_and_grad(z[idx], h, x0)
        G = np.zeros(2 * n)
        G[idx] = g
        return -sense * v, -sense * G

    cons = {"type": "ineq", "fun": lambda z: (lambda r: r[others] - r[k])(_rss_all(z, C))}
    best, z_best = -np.inf, z_start
    for z0 in (z_start, (lo + hi) / 2):
        try:
            res = _minimize(f, z0, jac=True, method="SLSQP", bounds=list(zip(lo, hi)), constraints=[cons],
                            options={"maxiter": 200, "ftol": 1e-10})
        except (ValueError, np.linalg.LinAlgError):
            continue
        z = np.clip(res.x, lo, hi)
        q = sense * lts_q(z[:n], z[n:], h, x0)
        if q > best:
            best, z_best = q, z
    return best, z_best


def _de_lts(lo, hi, h, x0, sense, z_seed, seed, maxiter=200, popsize=15):
    n = len(lo) // 2
    free = np.flatnonzero(hi > lo)
    rng = np.random.default_rng(seed)
    S = popsize * free.size
    init = lo[free] + rng.random((S, free.size)) * (hi[free] - lo[free])
    init[0] = z_seed[free]

    def f(u):
        z = lo.copy()
        z[free] = u
        return -sense * lts_q(z[:n], z[n:], h, x0)

    res = differential_evolution(f, list(zip(lo[free], hi[free])), seed=seed, maxiter=maxiter, init=init,
                                 tol=1e-10, polish=False)
    z = lo.copy()
    z[free] = res.x
    return -sense * res.fun, z
