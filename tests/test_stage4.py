"""Stage 4 checks on real data (TASK.md, stage 4: "on clean data the robust estimates are close to OLS")."""
import numpy as np
import pytest

from src import gioia_lauro as gl
from src.robust import huber_fit, lts_fit
from src.stage4 import load_datasets


@pytest.fixture(scope="module")
def datasets():
    return load_datasets()


@pytest.mark.parametrize("dname", ["orig", "abs", "rel"])
def test_huber_eps_equals_ols_at_center(datasets, dname):
    """Property 6 (robust_method.md): at the center configuration all OLS residuals are below δᵢ = εᵢ,
    so the Huber estimate equals OLS."""
    xlo, xhi, ylo, yhi, eps, xm, ym = datasets[dname]
    b0, b1 = gl.ols(xm, ym)
    assert np.all(np.abs(ym - b0 - b1 * xm) < eps)
    h0, h1, Q = huber_fit(xm, ym, eps)
    assert Q.all()
    assert (h0, h1) == pytest.approx((b0, b1), rel=1e-12)


def test_envelope_uses_lines_from_other_tasks():
    """Envelope: the inner bound rises to the best line found; x0 and the guaranteed bounds stay unchanged."""
    import pandas as pd

    from src.stage4 import _envelope

    rows = []
    # two LTS tasks: max prediction at x0 = 0.1 (found the line 1 + 2x) and max β̂₁ (found the line 0 + 5x)
    for q, x0, inner, b0, b1 in (("pred", 0.1, 1.2, 1.0, 2.0), ("beta1", np.nan, 5.0, 0.0, 5.0)):
        rows.append({"dataset": "d", "method": "LTS_h7", "quantity": q, "x0": x0, "bound": "max",
                     "inner": inner, "outer": 10.0, "exact": False, "nonunique": False, "status": "ok",
                     "inner_source": "search", "line_b0": b0, "line_b1": b1, "x1": 0.0, "y1": b0})
    out = _envelope(pd.DataFrame(rows))
    assert out.x0.iloc[0] == 0.1 and np.isnan(out.x0.iloc[1])
    assert out.inner.iloc[0] == pytest.approx(1.2)  # 0 + 5·0.1 = 0.5 < 1.2: unchanged
    assert out.inner.iloc[1] == pytest.approx(5.0)  # 2 < 5: unchanged
    rows[0].update(inner=0.3, line_b0=0.0, line_b1=3.0, y1=0.0)  # own line 3x gives 0.3; the line 5x gives 0.5 > 0.3
    rows[1]["y1"] = 7.0  # marks the configuration of the source row
    out = _envelope(pd.DataFrame(rows))
    assert out.inner.iloc[0] == pytest.approx(0.5)
    assert out.inner_source.iloc[0].startswith("envelope") and out.y1.iloc[0] == 7.0
    assert out.x0.iloc[0] == 0.1
    assert (out.outer == 10.0).all()


def test_envelope_chain_keeps_line_and_config_consistent():
    """Chain: row A is improved from B, and C from A's original line. C must get A's original configuration,
    not the one A received from B (bug found 2026-12-07)."""
    import pandas as pd

    from src.stage4 import _envelope

    base = {"dataset": "d", "method": "LTS_h7", "bound": "max", "outer": 100.0, "exact": False,
            "nonunique": False, "status": "ok", "inner_source": "search", "x1": 0.0}
    rows = [dict(base, quantity="beta1", x0=np.nan, inner=10.0, line_b0=0.0, line_b1=10.0, y1=1.0),  # B
            dict(base, quantity="pred", x0=1.0, inner=6.0, line_b0=5.0, line_b1=1.0, y1=2.0),        # A
            dict(base, quantity="beta0", x0=0.0, inner=1.0, line_b0=1.0, line_b1=0.0, y1=3.0)]       # C
    out = _envelope(pd.DataFrame(rows))
    assert out.inner.iloc[1] == pytest.approx(10.0) and out.y1.iloc[1] == 1.0  # A ← B (10 > 6 at x0 = 1)
    assert out.inner.iloc[2] == pytest.approx(5.0) and out.y1.iloc[2] == 2.0   # C ← original A (b0 = 5)


def test_lts_trims_points_6_and_9_at_center(datasets):
    """Property 7: for h ≤ 7, LTS at the center configuration trims points 6 and 9 (1-based)."""
    xm, ym = datasets["abs"][5], datasets["abs"][6]
    for h in (7, 6):
        _, _, H = lts_fit(xm, ym, h)
        assert {5, 8}.isdisjoint(set(H.tolist()))
