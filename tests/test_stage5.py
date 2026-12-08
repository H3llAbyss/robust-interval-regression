"""Tests of the stage 5 anomaly generation (notes/stage5_plan.md, sec. 2–3)."""
import numpy as np
import pytest

from src import gioia_lauro as gl
from src.stage4 import load_datasets
from src.stage5 import Scenario, contaminate, main_scenarios


@pytest.fixture(scope="module")
def base():
    ds = load_datasets()["abs"]
    return ds, gl.ols(ds[5], ds[6])[1]


def test_scenario_counts():
    """Full variant: per k, 2·129 (T1±) + 129 (T2) + 129 (T3) + 9 (T4) = 525; for three k, 1575."""
    sc = main_scenarios()
    assert len(sc) == 1575
    assert len({s.sid for s in sc}) == 1575
    assert sum(s.type == "T4" for s in sc) == 27 and all(s.m == 1 for s in sc if s.type == "T4")


def test_clean_and_k0_unchanged(base):
    ds, b1 = base
    for sc in (Scenario("clean"), Scenario("T1", 0, (3,), 1)):
        out = contaminate(ds, sc, b1)
        assert sc.sid == "clean"
        for a, b in zip(out, ds):
            assert np.array_equal(a, b)


@pytest.mark.parametrize("sign", [1, -1])
def test_t1_shifts_y_only(base, sign):
    ds, b1 = base
    xlo, xhi, ylo, yhi, eps, xm, ym = contaminate(ds, Scenario("T1", 5, (2, 8), sign), b1)
    d = np.zeros(9)
    d[[2, 8]] = sign * 5 * ds[4][[2, 8]]
    assert np.allclose(ylo, ds[2] + d) and np.allclose(yhi, ds[3] + d) and np.allclose(ym, ds[6] + d)
    assert np.array_equal(xlo, ds[0]) and np.array_equal(eps, ds[4])


def test_t2_vertical_equivalent(base):
    """T2: shifting x by k·εᵢ/β̂₁⁰ is a vertical deviation from the trend of ≈ k·εᵢ (measured along the OLS line)."""
    ds, b1 = base
    xlo, xhi, ylo, yhi, eps, xm, ym = contaminate(ds, Scenario("T2", 3, (8,)), b1)
    assert (xm[8] - ds[5][8]) * b1 == pytest.approx(3 * ds[4][8])
    assert xhi[8] - xlo[8] == pytest.approx(ds[1][8] - ds[0][8])
    assert np.array_equal(ylo, ds[2])


def test_t3_against_trend(base):
    ds, b1 = base
    xlo, xhi, ylo, yhi, eps, xm, ym = contaminate(ds, Scenario("T3", 10, (0,)), b1)
    assert xm[0] > ds[5][0] and ym[0] < ds[6][0]
    assert ds[6][0] - ym[0] == pytest.approx(10 * ds[4][0])


def test_t4_widens_and_updates_delta(base):
    ds, b1 = base
    xlo, xhi, ylo, yhi, eps, xm, ym = contaminate(ds, Scenario("T4", 3, (4,)), b1)
    assert (yhi[4] - ylo[4]) / 2 == pytest.approx(3 * ds[4][4]) and eps[4] == pytest.approx(3 * ds[4][4])
    assert ym[4] == pytest.approx(ds[6][4])


def test_lts_cache_does_not_change_results(base):
    """The cache of Gioia–Lauro extrema on subsets (grouped LTS jobs) does not change the result."""
    from src.robust import lts_extremum

    ds, b1 = base
    cache = {}
    for pos in ((8,), (2, 8)):
        d = contaminate(ds, Scenario("T1", 10, pos, 1), b1)
        A = set(pos)
        key = lambda H: (tuple(H.tolist()), tuple(int(i) in A for i in H))
        for sense in (-1, 1):
            a = lts_extremum(*d[:4], 8, None, sense, de_when_gap=False)
            c = lts_extremum(*d[:4], 8, None, sense, de_when_gap=False, gl_cache=cache, cache_key=key)
            assert a[0] == c[0] and a[1] == c[1]
    assert len(cache) > 0


def test_lts_constrained_step_is_attainable(base):
    """SLSQP step: the returned value is the exact LTS at a configuration in the box, and the inner bound does not get worse."""
    from src.robust import _lts_constrained, lts_extremum, lts_q, subsets

    ds, b1 = base
    d = contaminate(ds, Scenario("T4", 10, (1,)), b1)
    lo, hi = np.concatenate([d[0], d[2]]), np.concatenate([d[1], d[3]])
    i0, o0, z0, _ = lts_extremum(*d[:4], 8, None, 1, de_when_gap=False)
    i1, o1, z1, _ = lts_extremum(*d[:4], 8, None, 1, de_when_gap=False, constrained_top=5)
    assert o1 == o0 and i0 <= i1 <= o1 + 1e-9
    assert np.all(z1 >= lo - 1e-12) and np.all(z1 <= hi + 1e-12)
    assert lts_q(z1[:9], z1[9:], 8) == pytest.approx(i1)
    v, z = _lts_constrained(lo, hi, subsets(9, 8)[0], subsets(9, 8), 8, None, 1, z0)
    assert v == pytest.approx(lts_q(z[:9], z[9:], 8))


def test_certain_breakdown():
    """Guaranteed breakdown classification: the true interval's midpoint lies in [(o_lo + i_hi)/2, (i_lo + o_hi)/2]."""
    import pandas as pd

    from src.stage5 import certain_breakdown

    gl_lo0, gl_hi0 = 1000.0, 5000.0
    rows = []
    # (scenario, inner_lo, inner_hi, outer_lo, outer_hi) → expected (broken_certain, unbroken_certain)
    cases = {"in": (2000, 4000, 1500, 4500, False, True),      # midpoint range [2750, 3250] is inside
             "out": (6000, 8000, 5500, 9000, True, False),     # [6750, 7500] is entirely to the right
             "unk": (2000, 4000, -9000, 9000, False, False)}   # [-2500, 6500] crosses the bound
    for sid, (ilo, ihi, olo, ohi, _, _) in cases.items():
        for bt, lo, hi in (("inner", ilo, ihi), ("outer", olo, ohi)):
            rows.append(dict(scenario=sid, method="LTS_h7", quantity="beta1", bound_type=bt, lo=lo, hi=hi,
                             gl_lo0=gl_lo0, gl_hi0=gl_hi0))
    rows.append(dict(scenario="in", method="Huber_eps", quantity="beta1", bound_type="inner", lo=2000, hi=4000,
                     gl_lo0=gl_lo0, gl_hi0=gl_hi0))
    c = certain_breakdown(pd.DataFrame(rows)).set_index(["scenario", "method"])
    for sid, (*_, br, unbr) in cases.items():
        assert c.loc[(sid, "LTS_h7"), "broken_certain"] == br
        assert c.loc[(sid, "LTS_h7"), "unbroken_certain"] == unbr
    assert np.isnan(c.loc[("in", "Huber_eps"), "broken_certain"])  # Huber has no guaranteed bound


def test_oracle_depends_only_on_positions(base):
    """Oracle: GL on the unchanged points. For the clean scenario it is plain GL; for equal positions
    the result does not depend on the anomaly type and k, and it matches a direct computation on 8 points."""
    from src.stage5 import oracle_table

    ds, b1 = base
    scs = [Scenario("clean"), Scenario("T1", 10, (8,), 1), Scenario("T3", 5, (8,))]
    o = oracle_table(scs, ds, ds[5][:2], workers=2).set_index(["scenario", "quantity", "bound"])
    b = o.xs("beta1", level="quantity")
    assert b.loc[("T1+_k10_p9", "max"), "value"] == b.loc[("T3_k5_p9", "max"), "value"]
    keep = np.arange(9) != 8
    direct = gl.extremum(*(a[keep] for a in ds[:4]), None, 1)[0]
    assert b.loc[("T3_k5_p9", "max"), "value"] == pytest.approx(direct)
    assert b.loc[("clean", "max"), "value"] == pytest.approx(gl.extremum(*ds[:4], None, 1)[0])
    assert (o.xs("pred", level="quantity").reset_index().scenario.nunique()) == 3  # m ≤ 1, so the corridor is computed too


def test_lts_subsets_counts_anomalies_in_h():
    """lts_subsets diagnostic on a configuration that reproduces the breakdown mechanism (notes/stage5_results.md, sec. 7):
    the "anomalous" points 7–9 lie exactly on a steep line together with the clean points 4–6, while points 1–3 are scattered.
    Then the optimal LTS subset for h = 6 is {4, …, 9}, and it contains all three anomalous points.
    The clean scenario has no anomalous points, so n_anom_in_H = 0 for any H."""
    import pandas as pd

    from src.stage5 import lts_subsets

    x = np.linspace(0.08, 0.16, 9)
    y = 10000 * x - 300                         # points 4–9 lie exactly on one line: RSS = 0
    y[:3] += np.array([40.0, -60.0, 50.0])      # points 1–3 are off it
    b1 = 10000.0
    row = {"scenario": "T1+_k10_p7-8-9", "method": "LTS_h6", "quantity": "beta1", "bound": "max", "inner": b1,
           "status": "ok", **{f"x{i + 1}": x[i] for i in range(9)}, **{f"y{i + 1}": y[i] for i in range(9)}}
    clean = dict(row, scenario="clean")
    attrs = pd.DataFrame({"scenario": ["T1+_k10_p7-8-9", "clean"], "label": ["T1+", "clean"], "k": [10.0, 0.0],
                          "m": [3, 0], "positions": ["7 8 9", np.nan], "main": [True, False]})
    out = lts_subsets(pd.DataFrame([row, clean]), attrs).set_index("scenario")
    r = out.loc["T1+_k10_p7-8-9"]
    assert r.H == "4 5 6 7 8 9"
    assert r.n_anom == 3 and r.n_anom_in_H == 3
    assert np.isclose(r.b1_recomputed, b1)
    assert out.loc["clean", "n_anom_in_H"] == 0
