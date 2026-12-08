"""Tests of the robust modification (notes/robust_method.md, sec. 6)."""
import itertools

import numpy as np
import pytest
from scipy.optimize import check_grad, minimize

from src import gioia_lauro as gl
from src.robust import (de_check_z, huber_extremum, huber_fit, huber_objective, huber_q, huber_value_and_grad,
                        lts_extremum, lts_fit, lts_q, statistical_delta, subsets)


def _data(seed, n=9, outlier=True):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.random(n))
    y = 2 + 3 * x + 0.1 * rng.standard_normal(n)
    if outlier:
        y[n // 2] += 3
    return x, y


# ------------------------------------------------------------ property 1: reduces to OLS

def test_huber_large_delta_is_ols():
    x, y = _data(1)
    b0, b1, _ = huber_fit(x, y, np.full(9, 1e12))
    assert (b0, b1) == pytest.approx(gl.ols(x, y), rel=1e-12)


def test_lts_h_equals_n_is_ols():
    x, y = _data(2)
    b0, b1, H = lts_fit(x, y, 9)
    assert (b0, b1) == pytest.approx(gl.ols(x, y), rel=1e-12)
    assert list(H) == list(range(9))


# ------------------------------------------------------------ Huber: solver correctness

@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("dval", [0.05, 0.2, 1.0])
def test_huber_matches_direct_minimization(seed, dval):
    x, y = _data(seed)
    delta = np.full(9, dval)
    b0, b1, _ = huber_fit(x, y, delta)
    res = minimize(lambda b: huber_objective(b[0], b[1], x, y, delta), gl.ols(x, y), method="Nelder-Mead",
                   options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000})
    assert huber_objective(b0, b1, x, y, delta) <= res.fun + 1e-12
    assert (b0, b1) == pytest.approx(tuple(res.x), abs=1e-5)


def test_huber_per_point_delta():
    """Different thresholds δᵢ: the solution satisfies Σ clip(rᵢ, −δᵢ, δᵢ)·(1, xᵢ) = 0."""
    x, y = _data(7)
    delta = np.linspace(0.05, 0.5, 9)
    b0, b1, _ = huber_fit(x, y, delta)
    psi = np.clip(y - b0 - b1 * x, -delta, delta)
    assert abs(psi.sum()) < 1e-9 and abs(psi @ x) < 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_huber_fallback_few_quadratic_points(seed):
    """Very small δ: fewer than two points in the quadratic zone, so the fallback solver runs (a nearly L1 regime).

    Minimality is checked against direct minimization.
    """
    x, y = _data(seed)
    d = np.full(9, 1e-3)
    b0, b1, Q = huber_fit(x, y, d)
    assert Q.sum() <= 2  # in the nearly L1 regime the line passes through ≤ 2 points
    res = minimize(lambda b: huber_objective(b[0], b[1], x, y, d), gl.ols(x, y), method="Nelder-Mead",
                   options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 20000})
    assert huber_objective(b0, b1, x, y, d) <= res.fun + 1e-12


def test_huber_nearly_equal_x():
    """Regression: two pairs of points with almost equal x (adjacent Xᵢ touch) and a small δ.

    The pairwise slopes are ~10¹³. Brent's tolerance used to be relative to the segment bounds, and the solution
    was suboptimal (HuberError in stage 4, abs dataset, Huber_stat).
    """
    e = 1e-12
    x = np.array([0.075, 0.095, 0.115 - e, 0.115 + e, 0.135 - e, 0.135, 0.145 + e, 0.155, 0.165 + e])
    y = np.array([1219., 1235., 1470., 1340., 1491., 1485., 1425., 1596., 1568.])
    d = np.full(9, 21.0982)
    b0, b1, _ = huber_fit(x, y, d)
    res = minimize(lambda b: huber_objective(b[0], b[1], x, y, d), [b0 + 5, b1 + 50], method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 40000})
    assert huber_objective(b0, b1, x, y, d) <= res.fun + 1e-9


# ------------------------------------------------------------ LTS: exhaustive search correctness

@pytest.mark.parametrize("h", [6, 7, 8])
def test_lts_is_global_minimum(h):
    x, y = _data(4)
    b0, b1, H = lts_fit(x, y, h)
    obj = lambda c0, c1: np.sort((y - c0 - c1 * x) ** 2)[:h].sum()
    best = obj(b0, b1)
    for G in subsets(9, h):
        c0, c1 = gl.ols(x[G], y[G])
        assert best <= obj(c0, c1) + 1e-12
    rng = np.random.default_rng(0)
    for _ in range(2000):
        assert best <= obj(b0 + 0.3 * rng.standard_normal(), b1 + 0.3 * rng.standard_normal()) + 1e-12


def test_lts_rejects_outlier():
    x, y = _data(5)
    _, _, H = lts_fit(x, y, 8)
    assert 4 not in H


# ------------------------------------------------------------ property 3: regression equivariance

@pytest.mark.parametrize("fit", ["huber", "lts"])
def test_regression_equivariance(fit):
    x, y = _data(6)
    a, b = 5.0, -7.0
    f = (lambda yy: huber_fit(x, yy, np.full(9, 0.2))[:2]) if fit == "huber" else (lambda yy: lts_fit(x, yy, 7)[:2])
    b0, b1 = f(y)
    c0, c1 = f(y + a + b * x)
    assert (c0, c1) == pytest.approx((b0 + a, b1 + b), abs=1e-9)


# ------------------------------------------------------------ gradient of the Huber estimate in z

@pytest.mark.parametrize("x0", [None, 0.0, 0.5])
def test_huber_gradient(x0):
    rng = np.random.default_rng(8)
    n = 9
    for _ in range(50):  # look for a point where no |rᵢ| is close to δᵢ (a stable Q/L partition)
        x, y = _data(int(rng.integers(1e6)))
        delta = np.full(n, 0.15)
        b0, b1, _ = huber_fit(x, y, delta)
        if np.min(np.abs(np.abs(y - b0 - b1 * x) - delta)) > 1e-3:
            break
    z = np.concatenate([x, y])
    f = lambda z: huber_value_and_grad(z, n, delta, x0)[0]
    g = lambda z: huber_value_and_grad(z, n, delta, x0)[1]
    assert check_grad(f, g, z, epsilon=1e-8) < 1e-4 * (1 + np.abs(g(z)).max())


# ------------------------------------------------------------ property 2: degenerate intervals

def test_degenerate_intervals():
    x, y = _data(9)
    d = np.full(9, 0.2)
    assert huber_extremum(x, x, y, y, d, None, 1)[0] == pytest.approx(huber_q(x, y, d))
    inner, outer, _, _ = lts_extremum(x, x, y, y, 7, None, 1)
    assert inner == pytest.approx(lts_q(x, y, 7))
    assert outer >= inner


# ------------------------------------------------------------ min/max over the box

@pytest.mark.parametrize("seed", [10, 20, 30])
def test_huber_extremum_vs_grid_exact_x(seed):
    """n = 4, exact x: grid search over y. extremum is no worse than the grid and agrees with DE.

    The x are asymmetric and the δᵢ differ. With symmetric x and equal δ the objective can have a plateau,
    and the Huber estimate becomes non-unique (see notes/robust_method.md, sec. 6, item 4).
    """
    rng = np.random.default_rng(seed)
    x = np.array([0.1, 0.3, 0.65, 0.9])
    ylo = 1 + 2 * x + 0.2 * rng.standard_normal(4)
    yhi = ylo + 0.5
    d = np.array([0.15, 0.2, 0.25, 0.18])
    for sense in (-1, 1):
        v, _, nonunique = huber_extremum(x, x, ylo, yhi, d, None, sense)
        assert not nonunique
        grid = np.linspace(0, 1, 13)
        best = max(sense * huber_q(x, ylo + np.array(t) * (yhi - ylo), d) for t in itertools.product(grid, repeat=4))
        assert sense * v >= best - 1e-9
        lo, hi = np.concatenate([x, ylo]), np.concatenate([x, yhi])
        de = de_check_z(lambda z: huber_q(z[:4], z[4:], d), lo, hi, sense, maxiter=200)
        assert sense * v >= sense * de - 1e-7


def test_huber_extremum_vs_de_interval_x():
    rng = np.random.default_rng(11)
    x = np.array([0.1, 0.3, 0.65, 0.9])
    ylo = 1 + 2 * x + 0.2 * rng.standard_normal(4)
    yhi = ylo + 0.5
    d = np.array([0.15, 0.2, 0.25, 0.18])
    lo, hi = np.concatenate([x - 0.05, ylo]), np.concatenate([x + 0.05, yhi])
    for sense in (-1, 1):
        v, _, nonunique = huber_extremum(x - 0.05, x + 0.05, ylo, yhi, d, 0.5, sense)
        assert not nonunique
        de = de_check_z(lambda z: huber_q(z[:4], z[4:], d, 0.5), lo, hi, sense, maxiter=300)
        assert sense * v >= sense * de - 1e-7


def test_lts_extremum_h_equals_n_is_gioia_lauro():
    x, y = _data(12)
    xlo, xhi, ylo, yhi = x - 0.02, x + 0.02, y - 0.1, y + 0.1
    for sense in (-1, 1):
        inner, outer, _, _ = lts_extremum(xlo, xhi, ylo, yhi, 9, None, sense)
        g = gl.extremum(xlo, xhi, ylo, yhi, None, sense)[0]
        assert inner == pytest.approx(g) and outer == pytest.approx(g)


def test_lts_bounds_bracket_de():
    """The outer LTS bound is guaranteed: no configuration found by DE exceeds it."""
    x, y = _data(13, n=6)
    xlo, xhi, ylo, yhi = x - 0.03, x + 0.03, y - 0.15, y + 0.15
    lo, hi = np.concatenate([xlo, ylo]), np.concatenate([xhi, yhi])
    for sense in (-1, 1):
        inner, outer, _, _ = lts_extremum(xlo, xhi, ylo, yhi, 5, None, sense)
        de = de_check_z(lambda z: lts_q(z[:6], z[6:], 5), lo, hi, sense, maxiter=200, polish=False)
        assert sense * inner <= sense * outer + 1e-9
        assert sense * de <= sense * outer + 1e-9


def test_statistical_delta_positive():
    x, y = _data(14)
    d = statistical_delta(x, y)
    assert d.shape == (9,) and np.all(d > 0) and np.ptp(d) == 0


def test_huber_numerically_singular_q():
    """Regression (stage 5): two Q points whose x differ by ~5e-9 gave an exactly singular 2×2 matrix
    (LinAlgError) that _degenerate_q missed. The exact fallback solver now handles this case."""
    from src.robust import _check_kkt, huber_fit

    x = np.array([0.33704790255606987, 0.3370479080323252, 0.12592729247648168, 0.0929602587517332,
                  0.1445634553495611])
    y = np.array([2348.1916102242794, 2348.191632129301, 1374.4307995915947, 1317.1811964885792,
                  1312.3412869999033])
    delta = np.array([60.0, 60.0, 4.321875220054849, 4.644175617747762, 11.20246951186406])
    b0, b1, Q = huber_fit(x, y, delta)
    _check_kkt(b0, b1, x, y, delta, rtol=1e-6)
