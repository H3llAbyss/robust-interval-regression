import numpy as np
import pytest

from src import config
from src.data import load_original, make_double_interval, round_half_up


def test_original_matches_article_table():
    """Key values checked against the table in article_2019, p. 2 of the PDF."""
    df = load_original()
    assert list(df.x) == [0.08, 0.09, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17]
    assert list(df.y_lower) == [1216, 1235, 1330, 1340, 1349, 1482, 1425, 1444, 1568]
    assert list(df.y_upper) == [1344, 1365, 1470, 1481, 1491, 1638, 1575, 1596, 1733]


def test_spread_column_is_max_minus_avg():
    """The "spread, %" column is (max − average)/average·100, up to the article's rounding."""
    df = load_original()
    calc = 100 * (df.y_max - df.y_avg) / df.y_avg
    assert np.allclose(calc, df.spread_pct, atol=0.005)


def test_round_half_up():
    assert round_half_up(1410 * 95, 100) == 1340  # 1339.5
    assert round_half_up(1410 * 105, 100) == 1481  # 1480.5
    assert round_half_up(1650 * 105, 100) == 1733  # 1732.5


@pytest.mark.parametrize("mode,err", [("rel", config.X_REL_ERROR), ("abs", config.X_ABS_ERROR)])
def test_double_interval(mode, err):
    df = load_original()
    dd = make_double_interval(df, mode, err)
    assert (dd.x_lower < dd.x).all() and (dd.x < dd.x_upper).all()
    assert np.allclose(dd.x_mid, df.x)
    expected_rad = df.x * err if mode == "rel" else np.full(len(df), err)
    assert np.allclose(dd.x_rad, expected_rad)
    assert (dd.y_lower == df.y_lower).all() and (dd.y_upper == df.y_upper).all()


def test_abs_variant_mean_relative_error():
    """mean(0.005/xᵢ) ≈ 4.15 % (notes/article_2019.md, sec. 1)."""
    dd = make_double_interval(load_original(), "abs", config.X_ABS_ERROR)
    assert dd.x_rel_error.mean() == pytest.approx(0.04148, abs=1e-4)
