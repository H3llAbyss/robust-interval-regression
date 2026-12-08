"""Stage 4: robust intervals and corridors on clean data (specification: notes/robust_method.md).

Methods: OLS (Gioia–Lauro), Huber with thresholds δᵢ ∈ {εᵢ, 0.5εᵢ, 2εᵢ, statistical}, and LTS with h ∈ {8, 7, 6}.
Datasets: orig (exact x), abs (main, x ± 0.005) and rel (x ± 5 %).
Quantities: β̂₁, β̂₀ and the prediction ŷ(x0). For abs the prediction is computed on GRID, which contains all xᵢ;
for orig and rel, at the points xᵢ. For each quantity, min and max over the box are computed:
- OLS: global multistart (stage 3).
- Huber: inner estimate (attained value) with a nonunique flag.
- LTS: inner (attained) and outer (guaranteed) bounds; exact means the bounds coincide.
The tasks are independent and use a fixed seed, so a parallel run gives the same numbers as a sequential one.
"""
import os
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import config
from src import gioia_lauro as gl
from src.data import load_original
from src.robust import (de_check_z, huber_extremum, huber_fit, huber_q, lts_extremum, lts_fit,
                        statistical_delta)

METHODS = [("OLS", "ols", None), ("Huber_eps", "huber", 1.0), ("Huber_0.5eps", "huber", 0.5),
           ("Huber_2eps", "huber", 2.0), ("Huber_stat", "huber", "stat"),
           ("LTS_h8", "lts", 8), ("LTS_h7", "lts", 7), ("LTS_h6", "lts", 6)]
SPEC = {m[0]: m for m in METHODS}
GRID = np.round(np.linspace(0.075, 0.175, 21), 6)
MAIN_DATASET = "abs"
# Huber multistart settings. The defaults (n_random=40, top_k=10) fell short of DE by up to 25 MPa/wt.% for small
# thresholds (0.5εᵢ and the statistical δ); with these settings the gap is ≤ 5.2 (notes/decisions.md).
HUBER_SEARCH = {"n_random": 400, "top_k": 60}
# LTS: constrained SLSQP step for the 5 best H when the bounds differ (as in stage 5; notes/decisions.md);
# DE on a gap stays enabled (default de_when_gap=True).
LTS_OPTS = {"constrained_top": 5}


def load_datasets():
    """dict: name → (xlo, xhi, ylo, yhi, eps, x_mid, y_mid); eps is the radius of the interval Hᵢ."""
    df = load_original()
    out = {"orig": (df.x, df.x, df.y_lower, df.y_upper, df.y_rad, df.x, df.y_mid)}
    for k in ("abs", "rel"):
        d = pd.read_csv(config.DATA_DIR / f"double_interval_{k}.csv")
        out[k] = (d.x_lower, d.x_upper, d.y_lower, d.y_upper, d.y_rad, d.x_mid, d.y_mid)
    return {k: tuple(np.asarray(a, float) for a in v) for k, v in out.items()}


def delta_for(param, ds):
    """Thresholds δᵢ: a fraction of the radius εᵢ, or the statistical threshold at the center configuration (robust_method.md, sec. 4)."""
    xlo, xhi, ylo, yhi, eps, xm, ym = ds
    return statistical_delta(xm, ym) if param == "stat" else param * eps


# ---------------------------------------------------------------- single task (runs in a worker)

def fit_line(kind, param, ds, x, y):
    """The method's estimate (b0, b1) for one configuration (x, y)."""
    if kind == "ols":
        return gl.ols(x, y)
    if kind == "huber":
        return huber_fit(x, y, delta_for(param, ds))[:2]
    return lts_fit(x, y, param)[:2]


def _extreme_task(task):
    """task = (dataset, ds, method, quantity, x0, sense, seed) → result row.

    Besides the bounds, the row holds the configuration z* where the inner bound is attained and the estimate (b0*, b1*) there.
    """
    dname, ds, method, qname, x0, sense, seed = task
    _, kind, param = SPEC[method]
    xlo, xhi, ylo, yhi = ds[:4]
    n = len(xlo)
    row = {"dataset": dname, "method": method, "quantity": qname, "x0": x0,
           "bound": "min" if sense < 0 else "max", "inner": np.nan, "outer": np.nan,
           "exact": False, "nonunique": False, "status": "ok", "inner_source": "search"}
    try:
        if kind == "ols":
            v, xs, ys, _ = gl.extremum(xlo, xhi, ylo, yhi, x0, sense, seed=seed)
            z = np.concatenate([xs, ys])
            row.update(inner=v, outer=v, exact=True)
        elif kind == "huber":
            v, z, nu = huber_extremum(xlo, xhi, ylo, yhi, delta_for(param, ds), x0, sense, seed=seed,
                                      **HUBER_SEARCH)
            row.update(inner=v, nonunique=nu)
        else:
            inner, outer, z, _ = lts_extremum(xlo, xhi, ylo, yhi, param, x0, sense, seed=seed, **LTS_OPTS)
            row.update(inner=inner, outer=outer)
        b0s, b1s = fit_line(kind, param, ds, z[:n], z[n:])
        row.update(line_b0=b0s, line_b1=b1s, **{f"x{i + 1}": z[i] for i in range(n)},
                   **{f"y{i + 1}": z[n + i] for i in range(n)})
    except Exception as e:  # errors are not swallowed: they go into the table and the run() log
        row["status"] = f"error: {type(e).__name__}: {e}"
        traceback.print_exc()
    return row


def _envelope(res):
    """Improves inner bounds using lines found by other tasks of the same dataset and method.

    Each line (b0*, b1*) is the method's estimate at a specific configuration z*, so its value at any
    x0 is attainable. Each quantity takes the best of all lines found (own derivation: the upper corridor
    bound is the sup of affine functions of x0, i.e. a convex function; see notes/stage4_results.md).
    """
    res = res.copy()
    res["inner_search"] = res.inner
    n = sum(1 for c in res.columns if c.startswith("y") and c[1:].isdigit())
    cfg = [f"x{i}" for i in range(1, n + 1)] + [f"y{i}" for i in range(1, n + 1)]  # not to be confused with x0
    # g is a snapshot taken before any updates: the line (B0, B1) and the configuration come from the same original row.
    for _, g in res[res.status == "ok"].groupby(["dataset", "method"]):
        g = g.copy()
        B0, B1 = g.line_b0.to_numpy(), g.line_b1.to_numpy()
        for i, r in g.iterrows():
            q = B1 if r.quantity == "beta1" else B0 + B1 * (0.0 if r.quantity == "beta0" else r.x0)
            s = -1 if r.bound == "min" else 1
            k = int(np.argmax(s * q))
            if s * q[k] > s * r.inner + 1e-9 * max(1.0, abs(r.inner)):
                j = g.index[k]
                res.loc[i, ["inner", "line_b0", "line_b1"]] = [q[k], B0[k], B1[k]]
                res.loc[i, cfg] = g.loc[j, cfg].to_numpy()
                res.loc[i, "inner_source"] = f"envelope: {g.loc[j, 'quantity']} {g.loc[j, 'bound']} x0={g.loc[j, 'x0']}"
    lts = res.method.str.startswith("LTS") | (res.method == "OLS")
    res.loc[lts, "exact"] = np.isclose(res.inner[lts], res.outer[lts], rtol=1e-9, atol=1e-9)
    return res


def _huber_de_task(task):
    """Independent Huber check: differential evolution over z (the value is compared with the main result)."""
    dname, ds, method, qname, x0, sense, seed = task
    xlo, xhi, ylo, yhi = ds[:4]
    delta = delta_for(SPEC[method][2], ds)
    n = len(xlo)
    lo, hi = np.concatenate([xlo, ylo]), np.concatenate([xhi, yhi])
    try:
        de, status = de_check_z(lambda z: huber_q(z[:n], z[n:], delta, x0), lo, hi, sense, seed=seed, maxiter=200), "ok"
    except Exception as e:
        de, status = np.nan, f"error: {type(e).__name__}: {e}"
    return {"dataset": dname, "method": method, "quantity": qname, "x0": x0,
            "bound": "min" if sense < 0 else "max", "de": de, "de_status": status}


def _quantities(dname, ds):
    xs = GRID if dname == MAIN_DATASET else ds[5]
    return [("beta1", None), ("beta0", 0.0)] + [("pred", float(x)) for x in xs]


def _pool_map(fun, tasks, workers):
    if workers <= 1:
        return [fun(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fun, tasks, chunksize=1))


# ---------------------------------------------------------------- computation

def compute(datasets, seed=config.SEED, workers=None):
    """All min/max for all datasets, methods and quantities. Rows are sorted deterministically."""
    workers = workers or os.cpu_count() or 1
    tasks = [(dname, ds, name, qname, x0, sense, seed)
             for dname, ds in datasets.items()
             for name, _, _ in METHODS
             for qname, x0 in _quantities(dname, ds)
             for sense in (-1, 1)]
    # The longest tasks (LTS with small h) go first so that the pool finishes evenly.
    order = sorted(range(len(tasks)), key=lambda i: -{"LTS_h6": 3, "LTS_h7": 2}.get(tasks[i][2], 0))
    rows = _pool_map(_extreme_task, [tasks[i] for i in order], workers)
    res = _envelope(pd.DataFrame([r for _, r in sorted(zip(order, rows), key=lambda t: t[0])]))
    # Sanity check: the inner bound cannot be better than the guaranteed one (for OLS they must coincide).
    bad = res[(res.status == "ok") & res.outer.notna() &
              (np.where(res.bound == "max", 1, -1) * (res.inner - res.outer) > 1e-7 * np.maximum(1, res.outer.abs()))]
    if len(bad):
        print(f"УВАГА: у {len(bad)} рядках внутрішня межа перевищує зовнішню — перевірити розв'язувачі:")
        print(bad[["dataset", "method", "quantity", "x0", "bound", "inner", "outer"]].to_string())
    xi = {d: datasets[d][5] for d in datasets}
    res["at_xi"] = [q == "pred" and bool(np.any(np.isclose(x0, xi[d], atol=1e-9)))
                    for d, q, x0 in zip(res.dataset, res.quantity, res.x0)]
    return res


def validate_huber(datasets, res, seed=config.SEED, workers=None):
    """DE check of Huber: all δ variants and all datasets for β̂₁ and β̂₀; for the main method (Huber_eps, abs),
    also the prediction at xᵢ. de_better_than_* > 0 means DE found a better value, i.e. our
    inner estimate falls short for that quantity."""
    workers = workers or os.cpu_count() or 1
    tasks = []
    for dname, ds in datasets.items():
        for name, kind, _ in METHODS:
            if kind != "huber":
                continue
            qs = [("beta1", None), ("beta0", 0.0)]
            if dname == MAIN_DATASET and name == "Huber_eps":
                qs += [("pred", float(x)) for x in ds[5]]
            tasks += [(dname, ds, name, q, x0, s, seed) for q, x0 in qs for s in (-1, 1)]
    val = pd.DataFrame(_pool_map(_huber_de_task, tasks, workers))
    # Merge key: x0 is rounded (β̂₁ has no x0, so it is replaced with −1).
    xkey = lambda d: d.x0.astype(float).fillna(-1.0).round(9)
    ref = res[["dataset", "method", "quantity", "bound", "inner_search", "inner"]].assign(_x=xkey(res))
    ref = ref.rename(columns={"inner_search": "multistart", "inner": "final"})
    val = val.assign(_x=xkey(val)).merge(ref, on=["dataset", "method", "quantity", "_x", "bound"],
                                         how="left", validate="one_to_one").drop(columns="_x")
    s = np.where(val.bound == "max", 1, -1)
    val["de_better_than_multistart"] = s * (val.de - val.multistart)
    val["de_better_than_final"] = s * (val.de - val.final)
    return val


def center_fits(datasets):
    """Estimates at the center configuration of the main dataset (x and y are the interval midpoints).

    Checks properties 6–7 of the specification: whether the line leaves Hᵢ and which points LTS trims.
    """
    xlo, xhi, ylo, yhi, eps, xm, ym = datasets[MAIN_DATASET]
    rows = []
    for name, kind, param in METHODS:
        extra = {}
        if kind == "ols":
            b0, b1 = gl.ols(xm, ym)
        elif kind == "huber":
            d = delta_for(param, datasets[MAIN_DATASET])
            b0, b1, Q = huber_fit(xm, ym, d)
            r = ym - b0 - b1 * xm
            extra = {"delta_min": d.min(), "delta_max": d.max(), "n_quadratic": int(Q.sum()),
                     "max_abs_r_over_delta": float(np.max(np.abs(r) / d))}
        else:
            b0, b1, H = lts_fit(xm, ym, param)
            extra = {"trimmed_points": " ".join(str(i + 1) for i in np.setdiff1d(np.arange(len(xm)), H))}
        r = ym - b0 - b1 * xm
        fit = b0 + b1 * xm
        # Points where the line at x_mid falls outside the interval Hᵢ (1-based).
        violated = np.flatnonzero((fit < ylo - 1e-9) | (fit > yhi + 1e-9)) + 1
        rows.append({"method": name, "b0": b0, "b1": b1, "max_abs_residual": np.abs(r).max(),
                     "violated_H": " ".join(map(str, violated)), **extra})
    return pd.DataFrame(rows)


def summarize(res):
    """β̂₁ and β̂₀ intervals, the mean corridor width at the points xᵢ (as in stage 3) and the ratio to OLS."""
    rows = []
    for (dname, method), g in res.groupby(["dataset", "method"], sort=False):
        row = {"dataset": dname, "method": method}
        for col in ("inner", "outer"):
            for q in ("beta1", "beta0"):
                s = g[g.quantity == q].set_index("bound")[col]
                row[f"{q}_lo_{col}"], row[f"{q}_hi_{col}"] = s["min"], s["max"]
            p = g[g.at_xi].set_index(["x0", "bound"])[col].unstack()
            row[f"corridor_mean_width_{col}"] = (p["max"] - p["min"]).mean()  # NaN for Huber outer
        row["n_points"] = int(g.at_xi.sum() // 2)
        # Huber has no outer bound, so the exactness flag does not apply.
        row["n_inexact"] = np.nan if method.startswith("Huber") else int((~g.exact).sum())
        row["n_envelope"] = int(g.inner_source.str.startswith("envelope").sum())
        row["nonunique_any"] = bool(g.nonunique.any())
        row["n_errors"] = int((g.status != "ok").sum())
        rows.append(row)
    s = pd.DataFrame(rows)
    ols = s[s.method == "OLS"].set_index("dataset").corridor_mean_width_inner
    s["width_ratio_to_OLS_inner"] = s.corridor_mean_width_inner / s.dataset.map(ols)
    s["width_ratio_to_OLS_outer"] = s.corridor_mean_width_outer / s.dataset.map(ols)
    return s


def check_attainability(res, datasets):
    """Independent check: the method's estimate recomputed at the saved configuration z* gives the inner value,
    and z* itself lies in the box. Returns a table per (dataset, method)."""
    rows = []
    for (dname, method), g in res[res.status == "ok"].groupby(["dataset", "method"], sort=False):
        _, kind, param = SPEC[method]
        ds = datasets[dname]
        n = len(ds[0])
        X = g[[f"x{i}" for i in range(1, n + 1)]].to_numpy(float)
        Y = g[[f"y{i}" for i in range(1, n + 1)]].to_numpy(float)
        in_box = np.all((X >= ds[0] - 1e-12) & (X <= ds[1] + 1e-12) & (Y >= ds[2] - 1e-12) & (Y <= ds[3] + 1e-12))
        diff = []
        for (_, r), x, y in zip(g.iterrows(), X, Y):
            b0, b1 = fit_line(kind, param, ds, x, y)
            q = b1 if r.quantity == "beta1" else b0 + b1 * (0.0 if r.quantity == "beta0" else r.x0)
            diff.append(abs(q - r.inner))
        rows.append({"dataset": dname, "method": method, "n_rows": len(g), "configs_in_box": bool(in_box),
                     "max_abs_recomputed_minus_inner": max(diff)})
    return pd.DataFrame(rows)


def run(validate=True, workers=None):
    datasets = load_datasets()
    T = config.TABLES_DIR
    center = center_fits(datasets)
    center.to_csv(T / "stage4_center_fits.csv", index=False)
    res = compute(datasets, workers=workers)
    res.insert(0, "seed", config.SEED)
    res.to_csv(T / "stage4_extremes.csv", index=False)
    summ = summarize(res)
    summ.to_csv(T / "stage4_summary.csv", index=False)
    chk = check_attainability(res, datasets)
    chk.to_csv(T / "stage4_attainability_check.csv", index=False)
    if not chk.configs_in_box.all() or chk.max_abs_recomputed_minus_inner.max() > 1e-6:
        print("УВАГА: перевірка досяжності не пройшла (stage4_attainability_check.csv)")
    n_err = int((res.status != "ok").sum())
    if n_err:
        print(f"УВАГА: {n_err} задач етапу 4 завершилися з помилкою (див. колонку status у stage4_extremes.csv)")
    val = None
    if validate:
        val = validate_huber(datasets, res, workers=workers)
        val.to_csv(T / "stage4_huber_de_validation.csv", index=False)
        w = val.groupby(["dataset", "method"]).de_better_than_final.max()
        print("Перевірка Huber через DE: найбільше перевищення DE над остаточним результатом:")
        print(w.round(3).to_string())
        if val.de_status.ne("ok").any():
            print(f"УВАГА: {val.de_status.ne('ok').sum()} задач DE завершилися з помилкою")
    return datasets, center, res, summ, val
