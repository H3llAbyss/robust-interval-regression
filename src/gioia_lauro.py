"""Gioia–Lauro interval simple regression (Basic statistical methods for interval data, sec. 4).

β̂₁ᴵ = [min β̂₁, max β̂₁] and β̂₀ᴵ = [min β̂₀, max β̂₀], where min and max are taken over all
xᵢ ∈ [x̲ᵢ, x̄ᵢ], yᵢ ∈ [y̲ᵢ, ȳᵢ] (eqs. (4.5)–(4.8), p. 19). β̂₁ and β̂₀ are the ordinary least squares estimates.

Computational scheme (own derivation, notes/basic_statistical_methods.md, item 4.3):
for fixed x, each quantity q ∈ {β̂₁, β̂₀, ŷ(x0)} is linear in y: q = w(x)·y.
- max over y: yᵢ = ȳᵢ if wᵢ > 0, otherwise y̲ᵢ (the reverse for min);
- over x: multistart L-BFGS-B in the joint variables (x, y) with an analytic gradient.
  The starting points are the vertices of the x box, its center and random points.
  After the local search, y is chosen again by the exact rule.
Independent check: differential_evolution over x (de_check).
"""
import itertools

import numpy as np
from scipy.optimize import differential_evolution, minimize


def ols(x, y):
    """Ordinary least squares: (b0, b1). Basic statistical methods, eqs. (4.5)–(4.6) for point data."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx = x - x.mean()
    b1 = dx @ (y - y.mean()) / (dx @ dx)
    return y.mean() - b1 * x.mean(), b1


def weights(x, x0=None):
    """Weights w(x) such that q = w·y.

    x0=None gives the slope: w = (x − x̄)/Sxx.
    Otherwise, the prediction of the OLS line at x0: w = 1/n + (x0 − x̄)(x − x̄)/Sxx.
    The intercept β̂₀ corresponds to x0 = 0.
    """
    x = np.asarray(x, float)
    dx = x - x.mean()
    ws = dx / (dx @ dx)
    return ws if x0 is None else 1.0 / len(x) + (x0 - x.mean()) * ws


def _value_and_grad(z, n, x0):
    """q(x, y) and its gradient in (x, y). Derivatives: ∂β̂₁/∂x_k = [(y_k − ȳ) − 2β̂₁(x_k − x̄)]/Sxx, ∂β̂₁/∂y_k = (x_k − x̄)/Sxx."""
    x, y = z[:n], z[n:]
    xm, ym = x.mean(), y.mean()
    dx, dy = x - xm, y - ym
    sxx = dx @ dx
    b1 = dx @ dy / sxx
    gx_b1 = (dy - 2 * b1 * dx) / sxx
    gy_b1 = dx / sxx
    if x0 is None:
        return b1, np.concatenate([gx_b1, gy_b1])
    val = ym + b1 * (x0 - xm)
    return val, np.concatenate([gx_b1 * (x0 - xm) - b1 / n, 1.0 / n + gy_b1 * (x0 - xm)])


def best_y(x, ylo, yhi, x0, sense):
    """Optimal y for fixed x: sense=+1 for max, −1 for min."""
    w = weights(x, x0)
    return np.where(sense * w > 0, yhi, ylo)


def _q(x, ylo, yhi, x0, sense):
    y = best_y(x, ylo, yhi, x0, sense)
    return float(weights(x, x0) @ y), y


def q_batch(X, ylo, yhi, x0, sense):
    """Vectorized max (sense=+1) or min (sense=−1) over y of q for each row of X (an x candidate)."""
    n = X.shape[1]
    xm = X.mean(axis=1, keepdims=True)
    dx = X - xm
    ws = dx / (dx * dx).sum(axis=1, keepdims=True)
    w = ws if x0 is None else 1.0 / n + (x0 - xm) * ws
    return (w * np.where(sense * w > 0, yhi, ylo)).sum(axis=1)


def candidate_x(xlo, xhi, max_vertex_starts=512, n_random=20, seed=0):
    """Multistart x candidates: vertices of the x box (all of them or a random sample), its center and random points."""
    n = len(xlo)
    free = np.flatnonzero(xhi > xlo)
    rng = np.random.default_rng(seed)
    if 2 ** free.size <= max_vertex_starts:
        bits = np.array(list(itertools.product([0, 1], repeat=free.size)), dtype=bool)
    else:
        bits = rng.integers(0, 2, (max_vertex_starts, free.size)).astype(bool)
    V = np.tile(xlo, (len(bits), 1))
    V[:, free] = np.where(bits, xhi[free], xlo[free])
    R = xlo + rng.random((n_random, n)) * (xhi - xlo)
    return np.vstack([V, (xlo + xhi) / 2, R])


def extremum(xlo, xhi, ylo, yhi, x0=None, sense=1, max_vertex_starts=512, n_random=20, seed=0, top_k=16):
    """Global (multistart) max (sense=+1) or min (sense=−1) of q over the box.

    1. All x candidates (box vertices, center, random points) are evaluated in a vectorized way with the exact y rule.
    2. L-BFGS-B over (x, y) starts from the top_k best candidates and from top_k randomly chosen
       among the rest, to reach other basins.
    Returns (value, x*, y*, number of local searches).
    """
    xlo, xhi, ylo, yhi = (np.asarray(a, float) for a in (xlo, xhi, ylo, yhi))
    n = len(xlo)
    if not np.any(xhi > xlo):
        v, y = _q(xlo, ylo, yhi, x0, sense)
        return v, xlo.copy(), y, 0

    X = candidate_x(xlo, xhi, max_vertex_starts, n_random, seed)
    order = np.argsort(-sense * q_batch(X, ylo, yhi, x0, sense))
    rest = order[top_k:]
    rng = np.random.default_rng(seed + 1)
    extra = rng.choice(rest, size=min(top_k, len(rest)), replace=False) if len(rest) else []
    starts = [X[i] for i in np.concatenate([order[:top_k], extra]).astype(int)]

    bounds = list(zip(xlo, xhi)) + list(zip(ylo, yhi))
    fun = lambda z: tuple(-sense * t for t in _value_and_grad(z, n, x0))
    best = (-np.inf, None, None)
    for x_s in starts:
        z0 = np.concatenate([x_s, best_y(x_s, ylo, yhi, x0, sense)])
        res = minimize(fun, z0, jac=True, method="L-BFGS-B", bounds=bounds)
        # A failed local search is not silently discarded: both points (start and result)
        # are re-evaluated with the exact y, and the better one is kept.
        for x_c in (x_s, np.clip(res.x[:n], xlo, xhi)):
            v, y = _q(x_c, ylo, yhi, x0, sense)
            if sense * v > best[0]:
                best = (sense * v, x_c.copy(), y)
    return sense * best[0], best[1], best[2], len(starts)


def interval_range(xlo, xhi, ylo, yhi, x0=None, **kw):
    """[min q, max q] over the box. For x0=None this is β̂₁ᴵ (eq. (4.7)); for x0=0 it is β̂₀ᴵ (eq. (4.8))."""
    lo = extremum(xlo, xhi, ylo, yhi, x0, sense=-1, **kw)[0]
    hi = extremum(xlo, xhi, ylo, yhi, x0, sense=+1, **kw)[0]
    return lo, hi


def de_check(xlo, xhi, ylo, yhi, x0=None, sense=1, seed=0):
    """Independent check of extremum(): differential evolution over x, with y from the exact rule."""
    xlo, xhi = np.asarray(xlo, float), np.asarray(xhi, float)
    free = np.flatnonzero(xhi > xlo)
    if free.size == 0:
        return _q(xlo, ylo, yhi, x0, sense)[0]

    def f(xf):
        x = xlo.copy()
        x[free] = xf
        return -sense * _q(x, ylo, yhi, x0, sense)[0]

    res = differential_evolution(f, list(zip(xlo[free], xhi[free])), seed=seed, tol=1e-12,
                                 maxiter=3000, polish=True)
    return -sense * res.fun


def ia_corridor(b0_int, b1_int, x0):
    """Basic statistical methods, eq. (4.9) and p. 21: [y] = β̂₀ᴵ + β̂₁ᴵ·x0 by the rules of interval arithmetic.

    The authors themselves note that this corridor is overestimated.
    """
    x0 = np.asarray(x0, float)
    p = np.stack([b1_int[0] * x0, b1_int[1] * x0])
    return b0_int[0] + p.min(axis=0), b0_int[1] + p.max(axis=0)
