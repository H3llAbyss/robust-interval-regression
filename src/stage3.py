"""Stage 3: baseline models (TASK.md §5).

3a: reproduces the information set of article_2019, with all 9 points and without point 5;
3b: the classical interval model for data with double interval uncertainty;
3c: Gioia–Lauro interval regression.
Results are written to results/tables/stage3_*.csv.
"""
import numpy as np
import pandas as pd

from src import config
from src import gioia_lauro as gl
from src.data import load_original
from src.infoset import (active_constraints, area_centroid, bounding_box, constraints_interval_x,
                         constraints_point_x, max_violation, polygon_vertices, tube)

# article_2019, pp. 4–5: published values.
PUB_VERTICES = {1: (2538, 1137), 2: (3300, 1068), 3: (4750, 836), 4: (4433, 861), 5: (2867, 1081)}  # (b2; b1), eq. (13)
PUB_BOX = (836, 1137, 2538, 4750)        # b1_lo, b1_hi, b2_lo, b2_hi; eq. (14)
PUB_CENTER = (986.5, 3644)               # (b1, b2), eq. (15)
PUB_VMEAN = (997, 3578)                  # (b1, b2), eq. (17)
PUB_LSM = (1015, 3143)                   # (b1, b2), eq. (18)
PUB_TUBE = pd.DataFrame({                # eqs. (21)–(22); the article omits the point x = 0.13
    "x": [0.08, 0.09, 0.11, 0.12, 0.14, 0.15, 0.16, 0.17],
    "pub_lo": [1216, 1260, 1349, 1393, 1482, 1511, 1540, 1568],
    "pub_hi": [1340, 1365, 1431, 1464, 1530, 1563, 1596, 1643],
})

GRID = np.round(np.linspace(0.075, 0.175, 41), 6)


def _labels(ids, with_sign=True):
    lab = []
    for i in ids:
        lab += [f"верх H{i}", f"низ H{i}"]
    return lab + (["b2>=0"] if with_sign else [])


def _describe(name, A, c, labels):
    V = polygon_vertices(A, c)
    box = bounding_box(A, c)
    row = {"set": name, "n_vertices": len(V), "empty": box is None}
    if box is not None:
        cen, vm = area_centroid(V) if len(V) > 2 else V.mean(0), V.mean(0)
        row.update(b1_lo=box[0], b1_hi=box[1], b2_lo=box[2], b2_hi=box[3],
                   center_b1=(box[0] + box[1]) / 2, center_b2=(box[2] + box[3]) / 2,
                   vmean_b1=vm[0], vmean_b2=vm[1], centroid_b1=cen[0], centroid_b2=cen[1])
    verts = [{"set": name, "j": j, "b1": v[0], "b2": v[1],
              "active": "; ".join(labels[k] for k in active_constraints(A, c, v))}
             for j, v in enumerate(V, 1)]
    return row, verts, V


def stage3a(df):
    out = {"summary": [], "vertices": [], "V": {}}
    for name, d in {"B9_all": df, "B8_no5": df[df.i != 5]}.items():
        A, c = constraints_point_x(d.x, d.y_lower, d.y_upper)
        row, verts, V = _describe(name, A, c, _labels(d.i))
        out["summary"].append(row); out["vertices"] += verts; out["V"][name] = V
    Vp = np.array([(b1, b2) for b2, b1 in PUB_VERTICES.values()], float)
    out["V"]["published"] = Vp
    out["summary"].append({"set": "published", "n_vertices": 5, "empty": False,
                           "b1_lo": PUB_BOX[0], "b1_hi": PUB_BOX[1], "b2_lo": PUB_BOX[2], "b2_hi": PUB_BOX[3],
                           "center_b1": PUB_CENTER[0], "center_b2": PUB_CENTER[1],
                           "vmean_b1": PUB_VMEAN[0], "vmean_b2": PUB_VMEAN[1]})

    # Check the published vertices against the full system (12) and against the system without point 5.
    A9, c9 = constraints_point_x(df.x, df.y_lower, df.y_upper)
    lab9 = _labels(df.i)
    checks = []
    for j, (b2, b1) in PUB_VERTICES.items():
        r = A9 @ np.array([b1, b2]) - c9
        row = {"j": j, "pub_b1": b1, "pub_b2": b2, "max_violation_B9": r.max(), "worst_constraint_B9": lab9[int(r.argmax())]}
        for name in ("B9_all", "B8_no5"):
            V = out["V"][name]
            k = int(np.argmin(np.abs(V[:, 0] - b1) / 10 + np.abs(V[:, 1] - b2) / 100))
            row[f"nearest_{name}_b1"], row[f"nearest_{name}_b2"] = V[k]
        checks.append(row)
    out["published_check"] = pd.DataFrame(checks)

    # Tube by eqs. (19)–(20) at the points x_i.
    t = pd.DataFrame({"i": df.i, "x": df.x})
    for name in ("B9_all", "B8_no5", "published"):
        t[f"{name}_lo"], t[f"{name}_hi"] = tube(out["V"][name], df.x.to_numpy())
    out["tube"] = t.merge(PUB_TUBE, on="x", how="left")

    # OLS (eq. (18)): which data give the published estimate?
    fits = {"y_avg": (df.x, df.y_avg), "y_mid (центр H_i)": (df.x, df.y_mid), "y_min": (df.x, df.y_min),
            "y_max": (df.x, df.y_max), "y_avg без точки 5": (df.x[df.i != 5], df.y_avg[df.i != 5]),
            "y_avg без точки 6": (df.x[df.i != 6], df.y_avg[df.i != 6])}
    rows = []
    for name, (x, y) in fits.items():
        b0, b1 = gl.ols(x, y)
        rows.append({"fit": name, "b1_intercept": b0, "b2_slope": b1})
    rows.append({"fit": "опубліковано, ф. (18)", "b1_intercept": PUB_LSM[0], "b2_slope": PUB_LSM[1]})
    ols_df = pd.DataFrame(rows)
    ols_df["max_violation_B9"] = [max_violation(A9, c9, (r.b1_intercept, r.b2_slope)) for r in ols_df.itertuples()]
    ols_df["violated_H"] = [", ".join(lab9[k] for k in np.flatnonzero(A9 @ np.array([r.b1_intercept, r.b2_slope]) - c9 > 1e-9))
                            for r in ols_df.itertuples()]
    out["ols"] = ols_df
    return out


def stage3b(variants):
    out = {"summary": [], "vertices": [], "V": {}, "tube": []}
    for vname, dd in variants.items():
        for kind in ("weak", "strong"):
            name = f"{kind}_{vname}"
            A, c = constraints_interval_x(dd.x_lower, dd.x_upper, dd.y_lower, dd.y_upper, kind)
            row, verts, V = _describe(name, A, c, _labels(dd.i))
            out["summary"].append(row); out["vertices"] += verts; out["V"][name] = V
    return out


def stage3c(df, variants, seed=config.SEED):
    """Gioia–Lauro for three datasets: orig (exact x), abs (main, variant B), rel (variant A)."""
    data = {"orig": (df.x, df.x, df.y_lower, df.y_upper)}
    data.update({k: (v.x_lower, v.x_upper, v.y_lower, v.y_upper) for k, v in variants.items()})
    coef, corr, grid, configs = [], [], [], []
    for name, (xl, xh, yl, yh) in data.items():
        xl, xh, yl, yh = (np.asarray(a, float) for a in (xl, xh, yl, yh))
        res = {}
        for coefname, x0 in (("beta1", None), ("beta0", 0.0)):
            for sense in (-1, 1):
                v, xs, ys, nst = gl.extremum(xl, xh, yl, yh, x0, sense, seed=seed)
                de = gl.de_check(xl, xh, yl, yh, x0, sense, seed=seed)
                res[(coefname, sense)] = v
                coef.append({"dataset": name, "coef": coefname, "bound": "min" if sense < 0 else "max",
                             "value": v, "de_check": de, "abs_diff": abs(v - de), "n_starts": nst})
                configs.append({"dataset": name, "coef": coefname, "bound": "min" if sense < 0 else "max",
                                **{f"x{i + 1}": xs[i] for i in range(len(xs))},
                                **{f"y{i + 1}": ys[i] for i in range(len(ys))}})
        b1i = (res[("beta1", -1)], res[("beta1", 1)])
        b0i = (res[("beta0", -1)], res[("beta0", 1)])
        for xq in df.x:
            lo = gl.extremum(xl, xh, yl, yh, xq, -1, seed=seed)[0]
            hi = gl.extremum(xl, xh, yl, yh, xq, +1, seed=seed)[0]
            de_lo = gl.de_check(xl, xh, yl, yh, xq, -1, seed=seed)
            de_hi = gl.de_check(xl, xh, yl, yh, xq, +1, seed=seed)
            ia_lo, ia_hi = gl.ia_corridor(b0i, b1i, xq)
            corr.append({"dataset": name, "x": xq, "exact_lo": lo, "exact_hi": hi,
                         "de_lo": de_lo, "de_hi": de_hi, "ia_lo": float(ia_lo), "ia_hi": float(ia_hi)})
        for xq in GRID:
            lo = gl.extremum(xl, xh, yl, yh, xq, -1, max_vertex_starts=64, seed=seed)[0]
            hi = gl.extremum(xl, xh, yl, yh, xq, +1, max_vertex_starts=64, seed=seed)[0]
            ia_lo, ia_hi = gl.ia_corridor(b0i, b1i, xq)
            grid.append({"dataset": name, "x": xq, "exact_lo": lo, "exact_hi": hi,
                         "ia_lo": float(ia_lo), "ia_hi": float(ia_hi)})
    return {"coef": pd.DataFrame(coef), "corridor": pd.DataFrame(corr),
            "grid": pd.DataFrame(grid), "configs": pd.DataFrame(configs)}


def widths_table(a, b, c, x):
    """Corridor widths at the points x_i for all methods (stage 3 summary)."""
    w = pd.DataFrame({"x": x})
    for name in ("B9_all", "B8_no5", "published"):
        lo, hi = tube(a["V"][name], x)
        w[f"3a_{name}"] = hi - lo
    w["3a_published_eq22"] = w.x.map(dict(zip(PUB_TUBE.x, PUB_TUBE.pub_hi - PUB_TUBE.pub_lo)))
    # article_2019, eq. (23): [y] = [b1_lo; b1_hi] + [b2_lo; b2_hi]·x. For B9 and x > 0 the width is Δb1 + Δb2·x.
    V9 = a["V"]["B9_all"]
    w["3a_box_eq23"] = np.ptp(V9[:, 0]) + np.ptp(V9[:, 1]) * x
    for name, V in b["V"].items():
        if len(V):
            lo, hi = tube(V, x)
            w[f"3b_{name}"] = hi - lo
    for ds in ("orig", "abs", "rel"):
        cc = c["corridor"][c["corridor"].dataset == ds].set_index("x").loc[x]
        w[f"3c_GL_{ds}_exact"] = (cc.exact_hi - cc.exact_lo).to_numpy()
        w[f"3c_GL_{ds}_IA"] = (cc.ia_hi - cc.ia_lo).to_numpy()
    mean = w.drop(columns="x").mean().to_frame().T
    mean.insert(0, "x", "mean")
    return pd.concat([w, mean], ignore_index=True)


def run():
    df = load_original()
    variants = {k: pd.read_csv(config.DATA_DIR / f"double_interval_{k}.csv") for k in ("abs", "rel")}
    a, b = stage3a(df), stage3b(variants)
    c = stage3c(df, variants)
    T = config.TABLES_DIR
    pd.DataFrame(a["summary"] + b["summary"]).to_csv(T / "stage3_infoset_summary.csv", index=False)
    pd.DataFrame(a["vertices"] + b["vertices"]).to_csv(T / "stage3_infoset_vertices.csv", index=False)
    a["published_check"].to_csv(T / "stage3a_published_vertices_check.csv", index=False)
    a["tube"].to_csv(T / "stage3a_tube.csv", index=False)
    a["ols"].to_csv(T / "stage3a_ols.csv", index=False)
    c["coef"].to_csv(T / "stage3c_gl_coefficients.csv", index=False)
    c["corridor"].to_csv(T / "stage3c_gl_corridor_points.csv", index=False)
    c["grid"].to_csv(T / "stage3c_gl_corridor_grid.csv", index=False)
    c["configs"].to_csv(T / "stage3c_gl_extreme_configs.csv", index=False)
    widths_table(a, b, c, df.x.to_numpy()).to_csv(T / "stage3_corridor_widths.csv", index=False)
    return df, variants, a, b, c
