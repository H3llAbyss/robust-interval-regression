import itertools

import numpy as np
import pytest
from scipy.optimize import check_grad

from src.gioia_lauro import _value_and_grad, de_check, extremum, interval_range, ols, weights


def test_degenerate_intervals_give_ols():
    rng = np.random.default_rng(1)
    x, y = rng.random(7), rng.random(7)
    b0, b1 = ols(x, y)
    assert interval_range(x, x, y, y) == pytest.approx((b1, b1))
    assert interval_range(x, x, y, y, x0=0.0) == pytest.approx((b0, b0))


def test_ols_matches_numpy():
    rng = np.random.default_rng(2)
    x, y = rng.random(9), rng.random(9)
    b1, b0 = np.polyfit(x, y, 1)
    assert ols(x, y) == pytest.approx((b0, b1))


def test_exact_x_closed_form_vs_enumeration():
    """With exact x the optimum over y is at a vertex of the y box. Checked by enumerating all 2^n vertices."""
    rng = np.random.default_rng(3)
    n = 6
    x = np.sort(rng.random(n))
    ylo = rng.random(n)
    yhi = ylo + rng.random(n)
    vals = [weights(x) @ np.where(np.array(b) == 1, yhi, ylo) for b in itertools.product([0, 1], repeat=n)]
    assert interval_range(x, x, ylo, yhi) == pytest.approx((min(vals), max(vals)))


@pytest.mark.parametrize("x0", [None, 0.0, 0.5])
def test_gradient(x0):
    rng = np.random.default_rng(4)
    n = 5
    z = rng.random(2 * n)
    f = lambda z: _value_and_grad(z, n, x0)[0]
    g = lambda z: _value_and_grad(z, n, x0)[1]
    assert check_grad(f, g, z) < 1e-5


@pytest.mark.parametrize("x0", [None, 0.0, 0.5])
def test_interval_x_vs_grid_and_de(x0):
    """For n = 3, enumerate a grid over x (y by the exact rule) and compare with extremum() and de_check()."""
    rng = np.random.default_rng(5)
    n = 3
    xc = np.array([0.1, 0.5, 0.9])
    xlo, xhi = xc - 0.15, xc + 0.15
    ylo = rng.random(n)
    yhi = ylo + 0.5
    grid = np.linspace(0, 1, 41)
    for sense in (-1, 1):
        best = -np.inf
        for t in itertools.product(grid, repeat=n):
            x = xlo + np.array(t) * (xhi - xlo)
            w = weights(x, x0)
            best = max(best, sense * (w @ np.where(sense * w > 0, yhi, ylo)))
        v = extremum(xlo, xhi, ylo, yhi, x0, sense)[0]
        assert sense * v >= best - 1e-9
        assert sense * v - best < 1e-3 * (1 + abs(best))
        assert de_check(xlo, xhi, ylo, yhi, x0, sense) == pytest.approx(v, rel=1e-6, abs=1e-9)
