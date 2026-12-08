"""Stage 5: experiment with artificial anomalies (specification: notes/stage5_plan.md, agreed 2026-12-07).

A scenario is (type, k, positions of the anomalous points, sign), applied to the main abs dataset.
- Level 1 (all scenarios): β̂₁ and β̂₀ intervals, estimates at the center configuration, information set.
- Level 2 (m = 1, T1–T3): corridor at the 9 x_mid points of the clean data.
- Level 3 (3 showcase scenarios): corridor on GRID, for the plots.
- Breakdown curves: worst positions (by Gioia–Lauro at k = 10), k ∈ K_CURVE.
Tasks run in parallel, and finished results are appended to .cache/stage5 every minute, so an interrupted
run can be resumed (resume=True). Metrics are computed separately, from the saved tables (metrics()).
"""
import itertools
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src import gioia_lauro as gl
from src.infoset import bounding_box, constraints_interval_x, polygon_vertices, tube
from src.robust import de_check_z, huber_extremum, huber_fit, huber_q, lts_extremum, lts_fit, lts_q
from src.stage4 import GRID, SPEC, _envelope, check_attainability, delta_for, fit_line, load_datasets

MAIN_METHODS = ("OLS", "Huber_eps", "LTS_h8", "LTS_h7", "LTS_h6")
LTS_METHODS = ("LTS_h8", "LTS_h7", "LTS_h6")
SENS_METHODS = ("Huber_0.5eps", "Huber_2eps", "Huber_stat")  # only for m = 1 (sensitivity analysis)
K_MAIN, M_MAIN = (3, 5, 10), (1, 2, 3)
K_CURVE = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30)
# Search settings (stage5_plan.md, sec. 7): default Huber multistart, LTS without DE.
HUBER_SEARCH = {}
LTS_OPTS = {"de_when_gap": False, "constrained_top": 5}  # SLSQP for the 5 best H when the bounds differ
CACHE_DIR = config.ROOT / ".cache" / "stage5"
COST = {"LTS_h6": 5, "LTS_h7": 4, "Huber_eps": 3, "Huber_0.5eps": 3, "Huber_2eps": 3, "Huber_stat": 3, "LTS_h8": 2}
COLS = (["key", "scenario", "method", "quantity", "x0", "bound", "inner", "outer", "exact", "nonunique",
         "status", "inner_source", "line_b0", "line_b1"] + [f"x{i}" for i in range(1, 10)]
        + [f"y{i}" for i in range(1, 10)])


# ---------------------------------------------------------------- scenarios

@dataclass(frozen=True)
class Scenario:
    type: str          # "clean", "T1", "T2", "T3", "T4"
    k: float = 0.0
    pos: tuple = ()    # positions of the anomalous points, 0-based
    sign: int = 1      # T1 only: +1 shifts up, −1 shifts down

    @property
    def label(self):
        return ("T1+" if self.sign > 0 else "T1-") if self.type == "T1" else self.type

    @property
    def m(self):
        return len(self.pos)

    @property
    def sid(self):
        if self.type == "clean" or self.k == 0:
            return "clean"
        return f"{self.label}_k{self.k:g}_p{'-'.join(str(p + 1) for p in self.pos)}"


def contaminate(base, sc, b1_0):
    """Contaminated data (xlo, xhi, ylo, yhi, eps, x_mid, y_mid) per stage5_plan.md, sec. 2.

    T1: Yᵢ ± k·εᵢ; T2: Xᵢ + k·εᵢ/β̂₁⁰; T3: Xᵢ + k·εᵢ/β̂₁⁰ and Yᵢ − k·εᵢ; T4: radius of Yᵢ × k, same center.
    """
    xlo, xhi, ylo, yhi, eps, xm, ym = (np.array(a, float) for a in base)
    p = list(sc.pos)
    if sc.type == "clean" or sc.k == 0 or not p:
        return xlo, xhi, ylo, yhi, eps, xm, ym
    e, k = eps[p], sc.k
    if sc.type in ("T2", "T3"):
        xlo[p] += k * e / b1_0
        xhi[p] += k * e / b1_0
    if sc.type in ("T1", "T3"):
        dy = (sc.sign if sc.type == "T1" else -1) * k * e
        ylo[p] += dy
        yhi[p] += dy
    if sc.type == "T4":
        ylo[p], yhi[p], eps[p] = ym[p] - k * e, ym[p] + k * e, k * e
    return xlo, xhi, ylo, yhi, eps, (xlo + xhi) / 2, (ylo + yhi) / 2


def main_scenarios(k_values=K_MAIN, m_values=M_MAIN):
    out = []
    for k in k_values:
        for m in m_values:
            for pos in itertools.combinations(range(9), m):
                out += [Scenario("T1", k, pos, 1), Scenario("T1", k, pos, -1), Scenario("T2", k, pos),
                        Scenario("T3", k, pos)]
        out += [Scenario("T4", k, (p,)) for p in range(9)]
    return out


# ---------------------------------------------------------------- single task

def _key(sid, method, qname, x0, sense):
    return f"{sid}|{method}|{qname}|{'' if x0 is None else round(float(x0), 9)}|{sense}"


def _new_row(sid, method, qname, x0, sense):
    row = dict.fromkeys(COLS, np.nan)
    row.update(key=_key(sid, method, qname, x0, sense), scenario=sid, method=method, quantity=qname, x0=x0,
               bound="min" if sense < 0 else "max", exact=False, nonunique=False, status="ok", inner_source="search")
    return row


def _finish(row, kind, param, ds, z):
    """Adds to the row the configuration z* where the inner bound is attained, and the estimate (b0*, b1*) there."""
    n = len(ds[0])
    b0s, b1s = fit_line(kind, param, ds, z[:n], z[n:])
    row.update(line_b0=b0s, line_b1=b1s, **{f"x{i + 1}": z[i] for i in range(n)},
               **{f"y{i + 1}": z[n + i] for i in range(n)})


def _single(t):
    """OLS or Huber for one scenario: t = (sid, ds, method, quantity, x0, sense, seed)."""
    sid, ds, method, qname, x0, sense, seed = t
    _, kind, param = SPEC[method]
    xlo, xhi, ylo, yhi = ds[:4]
    row = _new_row(sid, method, qname, x0, sense)
    try:
        if kind == "ols":
            v, xs, ys, _ = gl.extremum(xlo, xhi, ylo, yhi, x0, sense, seed=seed)
            z = np.concatenate([xs, ys])
            row.update(inner=v, outer=v, exact=True)
        else:
            v, z, nu = huber_extremum(xlo, xhi, ylo, yhi, delta_for(param, ds), x0, sense, seed=seed, **HUBER_SEARCH)
            row.update(inner=v, nonunique=nu)
        _finish(row, kind, param, ds, z)
    except Exception as e:  # errors are not swallowed: they go into the table and the log
        row["status"] = f"error: {type(e).__name__}: {e}"
        traceback.print_exc()
    return row


def _lts_group(g):
    """LTS for a group of scenarios sharing (signed type, k): g = (method, quantity, x0, sense, seed, items),
    items = [(sid, ds, anomaly positions)]. Gioia–Lauro extrema on a subset H are cached by the key
    (H, which points of H are anomalous): within a group, the data of such a subset are identical."""
    method, qname, x0, sense, seed, items = g
    h = SPEC[method][2]
    cache, rows = {}, []
    for sid, ds, anom in items:
        row = _new_row(sid, method, qname, x0, sense)
        A = set(anom)
        try:
            inner, outer, z, _ = lts_extremum(*ds[:4], h, x0, sense, seed=seed, gl_cache=cache,
                                              cache_key=lambda H: (tuple(H.tolist()), tuple(int(i) in A for i in H)),
                                              **LTS_OPTS)
            row.update(inner=inner, outer=outer)
            _finish(row, "lts", h, ds, z)
        except Exception as e:
            row["status"] = f"error: {type(e).__name__}: {e}"
            traceback.print_exc()
        rows.append(row)
    return rows


def _job(j):
    kind, payload = j
    return [_single(payload)] if kind == "single" else _lts_group(payload)


def _job_keys(j):
    kind, p = j
    if kind == "single":
        return [_key(p[0], p[2], p[3], p[4], p[5])]
    method, qname, x0, sense, _, items = p
    return [_key(sid, method, qname, x0, sense) for sid, _, _ in items]


def _job_cost(j):
    kind, p = j
    if kind == "single":
        return COST.get(p[2], 1)
    return COST.get(p[0], 1) * len(p[5])


def _run_cached(jobs, path, workers, resume, label):
    """Runs the jobs in a process pool without barriers between batches; finished rows are appended to a CSV cache
    every minute. With resume, jobs whose rows are all already in the cache are skipped."""
    from concurrent.futures import as_completed

    path.parent.mkdir(parents=True, exist_ok=True)
    if not resume and path.exists():
        path.unlink()
    # Rows with errors do not count as done: resume recomputes them (keep="last" below).
    done = set()
    if path.exists():
        c = pd.read_csv(path, usecols=["key", "status"])
        done = set(c.key[c.status == "ok"])
    todo = [j for j in jobs if not all(k in done for k in _job_keys(j))]
    print(f"  {label}: завдань {len(jobs)}, уже в кеші {len(jobs) - len(todo)}", flush=True)
    if todo:
        todo.sort(key=lambda j: -_job_cost(j))  # longest first so that the pool finishes evenly
        total = sum(_job_cost(j) for j in todo)
        t0 = last = time.time()
        buf, n, cost_done = [], 0, 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_job, j): _job_cost(j) for j in todo}
            for f in as_completed(futs):
                buf += f.result()
                n, cost_done = n + 1, cost_done + futs[f]
                if time.time() - last > 60 or n == len(todo):
                    pd.DataFrame(buf, columns=COLS).to_csv(path, mode="a", header=not path.exists(), index=False)
                    buf, last = [], time.time()
                    el = last - t0
                    eta = el / cost_done * (total - cost_done) / 60 if cost_done else float("nan")
                    print(f"  {label}: {n}/{len(todo)} завдань, {el / 60:.1f} хв, залишилось ≈ {eta:.0f} хв", flush=True)
    res = pd.read_csv(path)
    keys = {k for j in jobs for k in _job_keys(j)}
    # The row order in the cache depends on the job completion order; sorting makes the downstream processing
    # (envelope, choice of the worst positions) deterministic.
    return res[res.key.isin(keys)].drop_duplicates("key", keep="last").sort_values("key", ignore_index=True)


def _jobs_for(scs, data, quantities, seed, single_methods, lts_methods=LTS_METHODS):
    """Single jobs (OLS, Huber) for each scenario and grouped LTS jobs for each (signed type, k) group."""
    jobs = [("single", (sc.sid, data[sc.sid], m, q, x0, s, seed))
            for sc in scs for m in single_methods for q, x0 in quantities for s in (-1, 1)]
    groups = {}
    for sc in scs:
        groups.setdefault((sc.label if sc.type != "clean" else "clean", sc.k), []).append(
            (sc.sid, data[sc.sid], sc.pos))
    jobs += [("lts", (m, q, x0, s, seed, items)) for items in groups.values()
             for m in lts_methods for q, x0 in quantities for s in (-1, 1)]
    return jobs


COEF_Q = [("beta1", None), ("beta0", 0.0)]


# ---------------------------------------------------------------- information set and center configuration

def infoset_row(sid, ds, xq, grid):
    """Weak information set (stage 3b): whether it is empty, the bounds of β̂₀ (b1) and β̂₁ (b2), the tube at the points xq
    (columns tube_lo_i/tube_hi_i, i is the 1-based point number) and on the grid (grid_lo_j/grid_hi_j)."""
    A, c = constraints_interval_x(*ds[:4], kind="weak")
    row = {"scenario": sid, "status": "ok", "empty": False}
    try:
        box = bounding_box(A, c)
    except RuntimeError as e:
        row.update(status=f"error: {e}", empty=np.nan)
        return row
    if box is None:
        row["empty"] = True
        return row
    row.update(beta0_lo=box[0], beta0_hi=box[1], beta1_lo=box[2], beta1_hi=box[3])
    V = polygon_vertices(A, c)
    if len(V):
        for name, pts in (("tube", xq), ("grid", grid)):
            lo, hi = tube(V, np.asarray(pts, float))
            row.update({f"{name}_lo_{j + 1}": v for j, v in enumerate(lo)})
            row.update({f"{name}_hi_{j + 1}": v for j, v in enumerate(hi)})
    return row


def center_rows(sc, ds, clean, methods):
    """Estimates at the center configuration of the contaminated data.

    compat is the share of clean points whose interval Yᵢ is crossed by the method's line at that point's x_mid.
    detected (LTS) is whether all anomalous points were trimmed (meaningful for m ≤ n − h).
    """
    xm, ym = ds[5], ds[6]
    n = len(xm)
    anom = set(sc.pos)
    cl = np.array([i not in anom for i in range(n)])
    cxm, cylo, cyhi = clean[5], clean[2], clean[3]
    rows = []
    for method in methods:
        _, kind, param = SPEC[method]
        row = {"scenario": sc.sid, "method": method, "status": "ok"}
        try:
            if kind == "ols":
                b0, b1 = gl.ols(xm, ym)
            elif kind == "huber":
                b0, b1, _ = huber_fit(xm, ym, delta_for(param, ds))
            else:
                b0, b1, H = lts_fit(xm, ym, param)
                trimmed = set(range(n)) - set(H.tolist())
                row["trimmed"] = " ".join(str(i + 1) for i in sorted(trimmed))
                row["detected"] = (anom <= trimmed) if 0 < len(anom) <= n - param else np.nan
            f = b0 + b1 * cxm
            ok = (f >= cylo - 1e-9) & (f <= cyhi + 1e-9)
            row.update(b0=b0, b1=b1, compat=float(ok[cl].mean()))
        except Exception as e:
            row["status"] = f"error: {type(e).__name__}: {e}"
        rows.append(row)
    return rows


# ---------------------------------------------------------------- oracle (own diagnostic)

def _oracle_task(t):
    pos, base, qname, x0, sense, seed = t
    keep = np.array([i not in pos for i in range(len(base[0]))])
    xlo, xhi, ylo, yhi = (a[keep] for a in base[:4])
    v = gl.extremum(xlo, xhi, ylo, yhi, x0, sense, seed=seed)[0]
    return {"positions": " ".join(str(p + 1) for p in pos), "quantity": qname, "x0": x0,
            "bound": "min" if sense < 0 else "max", "value": v}


def oracle_table(scenarios, base, xq, workers=None, seed=config.SEED):
    """Oracle: Gioia–Lauro on the unchanged points only, as if the anomaly positions were known and those points dropped
    (own diagnostic, notes/stage5_results.md, sec. 6; Gioia–Lauro as in gioia_lauro.extremum).

    The data of the unchanged points are the same in all scenarios, so the result depends only on the set of positions
    and is computed once per set. Quantities: beta1 and beta0 for all sets; pred at the points xq for m ≤ 1
    (level 2). Returns rows (scenario, quantity, x0, bound, value).
    """
    sets = sorted({tuple(sc.pos) for sc in scenarios}, key=lambda p: (len(p), p))
    tasks = [(p, base, q, x0, s, seed) for p in sets for q, x0 in COEF_Q for s in (-1, 1)]
    tasks += [(p, base, "pred", float(x), s, seed) for p in sets if len(p) <= 1 for x in xq for s in (-1, 1)]
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count() or 1) as ex:
        by_pos = pd.DataFrame(list(ex.map(_oracle_task, tasks, chunksize=8)))
    sc_pos = pd.DataFrame({"scenario": [sc.sid for sc in scenarios],
                           "positions": [" ".join(str(p + 1) for p in sc.pos) for sc in scenarios]})
    sc_pos = sc_pos.drop_duplicates("scenario")
    out = sc_pos.merge(by_pos, on="positions", how="inner")
    lvl2 = {sc.sid for sc in scenarios if sc.m <= 1}
    out = out[(out.quantity != "pred") | out.scenario.isin(lvl2)]
    return out.drop(columns="positions").sort_values(["scenario", "quantity", "x0", "bound"], ignore_index=True)


# ---------------------------------------------------------------- choosing the worst positions

def _gl_beta1(res):
    g = res[(res.method == "OLS") & (res.quantity == "beta1")].pivot_table(index="scenario", columns="bound",
                                                                          values="inner")
    return g["min"], g["max"]


def worst_positions(res, scen, k=10):
    """For each (signed type, m): the positions giving the largest Hausdorff distance of the Gioia–Lauro β̂₁ at k."""
    lo, hi = _gl_beta1(res)
    dH = np.maximum((lo - lo["clean"]).abs(), (hi - hi["clean"]).abs())
    best = {}
    for sc in scen:
        if sc.type in ("T1", "T2", "T3") and sc.k == k and sc.sid in dH.index:
            key = (sc.label, sc.m)
            if key not in best or dH[sc.sid] > dH[best[key].sid]:
                best[key] = sc
    return best


# ---------------------------------------------------------------- run

def run(workers=None, resume=False, quick=False, seed=config.SEED):
    """quick=True: only k = 10, m = 1 and shortened curves (for checks during development)."""
    workers = workers or os.cpu_count() or 1
    base = load_datasets()["abs"]
    b1_0 = gl.ols(base[5], base[6])[1]  # β̂₁⁰: OLS at the center configuration of the clean data
    xq = base[5]                         # 9 corridor points: x_mid of the clean data
    k_main, m_main = ((10,), (1,)) if quick else (K_MAIN, M_MAIN)
    k_curve, m_curve = ((0, 5, 10, 20), (1,)) if quick else (K_CURVE, M_MAIN)
    tag = "quick" if quick else "full"
    # Quick mode is for development only: its tables do not go to results/.
    T = CACHE_DIR / "quick" if quick else config.TABLES_DIR
    T.mkdir(parents=True, exist_ok=True)

    clean = Scenario("clean")
    scen = [clean] + main_scenarios(k_main, m_main)
    data = {sc.sid: contaminate(base, sc, b1_0) for sc in scen}
    pred_q = [("pred", float(x)) for x in xq]

    # Phase A: level 1 (all scenarios) + level 2 (m = 1, T1–T3).
    single = ("OLS", "Huber_eps")
    l2 = [sc for sc in scen if sc.type in ("clean", "T1", "T2", "T3") and sc.m <= 1]
    jobs = _jobs_for(scen, data, COEF_Q, seed, single)
    jobs += _jobs_for([sc for sc in scen if sc.m <= 1], data, COEF_Q, seed, SENS_METHODS, lts_methods=())
    jobs += _jobs_for(l2, data, pred_q, seed, single)
    t0 = time.time()
    resA = _run_cached(jobs, CACHE_DIR / f"phaseA_{tag}.csv", workers, resume, "фаза A")
    print(f"  фаза A: {(time.time() - t0) / 60:.1f} хв", flush=True)

    # Phase B: breakdown curves (worst positions) and showcase scenarios on the grid.
    envA = _envelope(resA.rename(columns={"scenario": "dataset"})).rename(columns={"dataset": "scenario"})
    worst = worst_positions(envA, scen, k=10)
    curves = []
    for (lab, m), sc in sorted(worst.items()):
        if m in m_curve:
            curves += [Scenario(sc.type, k, sc.pos, sc.sign) for k in k_curve]
    # Showcase (stage5_plan.md, sec. 5): T1 at point 9 (the sign worse for Gioia–Lauro), T3 at point 9, T1 with m = 3.
    lo, hi = _gl_beta1(envA)
    def _dH(sid):
        return max(abs(lo[sid] - lo["clean"]), abs(hi[sid] - hi["clean"]))
    t1p9 = max((Scenario("T1", 10, (8,), s) for s in (1, -1)), key=lambda s: _dH(s.sid))
    showcase = [t1p9, Scenario("T3", 10, (8,))]
    m3 = [worst[(lab, 3)] for lab in ("T1+", "T1-") if (lab, 3) in worst]
    if m3:
        showcase.append(max(m3, key=lambda s: _dH(s.sid)))
    extra = {sc.sid: sc for sc in curves + showcase if sc.sid not in data}
    for sid, sc in extra.items():
        data[sid] = contaminate(base, sc, b1_0)
    grid_q = [("pred", float(x)) for x in GRID]
    jobsB = _jobs_for(list(extra.values()), data, COEF_Q, seed, single)
    jobsB += _jobs_for([clean] + showcase, data, grid_q, seed, single)
    # Skip what phase A already computed (e.g. grid points that coincide with x_mid).
    doneA = set(resA.key)
    kept = []
    for kind, p in jobsB:
        if kind == "single":
            if _key(p[0], p[2], p[3], p[4], p[5]) not in doneA:
                kept.append((kind, p))
        else:
            items = [it for it in p[5] if _key(it[0], p[0], p[1], p[2], p[3]) not in doneA]
            if items:
                kept.append((kind, p[:5] + (items,)))
    jobsB = kept
    resB = _run_cached(jobsB, CACHE_DIR / f"phaseB_{tag}.csv", workers, resume, "фаза B")

    # Envelope over all tasks of a scenario (stage4._envelope) and the attainability check.
    res = _envelope(pd.concat([resA, resB], ignore_index=True).rename(columns={"scenario": "dataset"}))
    chk = check_attainability(res, data).rename(columns={"dataset": "scenario"})
    res = res.rename(columns={"dataset": "scenario"})
    all_sc = {sc.sid: sc for sc in scen + list(extra.values())}
    main_ids = {sc.sid for sc in scen}
    attrs = pd.DataFrame([{"scenario": s, "label": sc.label if sc.type != "clean" else "clean", "type": sc.type,
                           "k": sc.k, "m": sc.m, "positions": " ".join(str(p + 1) for p in sc.pos),
                           "main": s in main_ids and s != "clean"}  # main: full enumeration; otherwise curves only
                          for s, sc in all_sc.items()])
    res = res.drop(columns="key").merge(attrs, on="scenario", how="left")
    res = res.sort_values(["scenario", "method", "quantity", "x0", "bound"], na_position="first",
                          ignore_index=True)  # the order does not depend on the job completion order
    res.insert(0, "seed", seed)

    info = pd.DataFrame([infoset_row(s, data[s], xq, GRID) for s in all_sc]).merge(attrs, on="scenario")
    orc = oracle_table(list(all_sc.values()), base, xq, workers, seed)
    cen = []
    for s, sc in all_sc.items():
        cen += center_rows(sc, data[s], base, MAIN_METHODS + (SENS_METHODS if sc.m <= 1 else ()))
    cen = pd.DataFrame(cen).merge(attrs, on="scenario")

    res.to_csv(T / "stage5_extremes.csv", index=False)
    info.to_csv(T / "stage5_infoset.csv", index=False)
    orc.to_csv(T / "stage5_oracle.csv", index=False)
    cen.to_csv(T / "stage5_center.csv", index=False)
    attrs.to_csv(T / "stage5_scenarios.csv", index=False)
    chk.to_csv(T / "stage5_attainability_check.csv", index=False)
    pd.DataFrame({"role": ["showcase"] * len(showcase), "scenario": [sc.sid for sc in showcase]}).to_csv(
        T / "stage5_showcase.csv", index=False)
    pd.DataFrame([{"label": lab, "m": m, "type": sc.type, "sign": sc.sign,
                   "positions": " ".join(str(p + 1) for p in sc.pos)} for (lab, m), sc in sorted(worst.items())]
                 ).to_csv(T / "stage5_worst_positions.csv", index=False)
    n_err = int((res.status != "ok").sum()) + int((cen.status != "ok").sum()) + int((info.status != "ok").sum())
    if n_err:
        print(f"УВАГА: {n_err} задач етапу 5 завершилися з помилкою (колонка status)")
    if chk.max_abs_recomputed_minus_inner.max() > 1e-6 or not chk.configs_in_box.all():
        print("УВАГА: перевірка досяжності етапу 5 не пройшла")
    return res, info, cen, attrs, showcase


# ---------------------------------------------------------------- independent check (DE)

def _de_task(t):
    sid, ds, method, qname, x0, sense, seed = t
    _, kind, param = SPEC[method]
    xlo, xhi, ylo, yhi = ds[:4]
    n = len(xlo)
    lo, hi = np.concatenate([xlo, ylo]), np.concatenate([xhi, yhi])
    if kind == "huber":
        d = delta_for(param, ds)
        f, polish = (lambda z: huber_q(z[:n], z[n:], d, x0)), True
    else:
        f, polish = (lambda z: lts_q(z[:n], z[n:], param, x0)), False
    try:
        return {"key": _key(sid, method, qname, x0, sense), "de": de_check_z(f, lo, hi, sense, seed=seed, maxiter=200,
                                                                         polish=polish), "de_status": "ok"}
    except Exception as e:
        return {"key": _key(sid, method, qname, x0, sense), "de": np.nan, "de_status": f"error: {e}"}


def validate(res, n_each=30, workers=None, seed=config.SEED, quick=False):
    """DE for a random sample of level 1 rows: Huber_eps and LTS (stage5_plan.md, sec. 7)."""
    workers = workers or os.cpu_count() or 1
    base = load_datasets()["abs"]
    b1_0 = gl.ols(base[5], base[6])[1]
    rng = np.random.default_rng(seed)
    coef = res[res.quantity.isin(["beta1", "beta0"]) & (res.scenario != "clean") & (res.status == "ok")]
    rows = []
    for meths in (["Huber_eps"], ["LTS_h8", "LTS_h7", "LTS_h6"]):
        g = coef[coef.method.isin(meths)]
        rows.append(g.iloc[rng.choice(len(g), min(n_each, len(g)), replace=False)])
    sample = pd.concat(rows)
    tasks = []
    for r in sample.itertuples():
        sc = Scenario(r.type, r.k, tuple(int(p) - 1 for p in str(r.positions).split()),
                      -1 if r.label == "T1-" else 1)
        x0 = None if r.quantity == "beta1" else 0.0
        tasks.append((r.scenario, contaminate(base, sc, b1_0), r.method, r.quantity, x0,
                      -1 if r.bound == "min" else 1, seed))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        de = pd.DataFrame(list(ex.map(_de_task, tasks, chunksize=1)))
    out = sample[["scenario", "method", "quantity", "bound", "inner", "outer"]].reset_index(drop=True)
    out = pd.concat([out, de], axis=1)
    s = np.where(out.bound == "max", 1, -1)
    out["de_better_than_inner"] = s * (out.de - out.inner)
    out["de_beyond_outer"] = s * (out.de - out.outer)  # > 0 would mean the guaranteed LTS bound is violated
    out.to_csv((CACHE_DIR / "quick" if quick else config.TABLES_DIR) / "stage5_validation.csv", index=False)
    return out


# ---------------------------------------------------------------- metrics (stage5_plan.md, sec. 6)

def interval_table(res, info, attrs, oracle=None):
    """β̂₁ and β̂₀ intervals per row (scenario, method, quantity, bound) and their deviations from the clean data.

    bound_type: inner is the attained bound, outer the guaranteed one (none for Huber; equal to inner for OLS and InfoSet).
    dmid is the midpoint shift, dH the Hausdorff distance to the clean interval of the same method,
    relw the relative width, dH_GL the distance to the clean Gioia–Lauro interval,
    broken (β̂₁ only) whether the midpoint left the clean Gioia–Lauro interval.
    """
    coef = res[res.quantity.isin(["beta1", "beta0"])]
    parts = []
    for col in ("inner", "outer"):
        p = coef.set_index(["scenario", "method", "quantity", "bound"])[col].unstack("bound")
        p = p.rename(columns={"min": "lo", "max": "hi"}).reset_index()
        p["bound_type"] = col
        parts.append(p[p.lo.notna() | ~p.method.str.startswith("Huber")])
    for col in ("inner", "outer"):
        for q in ("beta1", "beta0"):
            parts.append(pd.DataFrame({"scenario": info.scenario, "method": "InfoSet", "quantity": q,
                                       "lo": info.get(f"{q}_lo"), "hi": info.get(f"{q}_hi"), "bound_type": col}))
    if oracle is not None:
        o = oracle[oracle.quantity.isin(["beta1", "beta0"])].pivot_table(
            index=["scenario", "quantity"], columns="bound", values="value").reset_index()
        for col in ("inner", "outer"):
            parts.append(pd.DataFrame({"scenario": o.scenario, "method": "Oracle", "quantity": o.quantity,
                                       "lo": o["min"], "hi": o["max"], "bound_type": col}))
    t = pd.concat(parts, ignore_index=True)
    t = t[~(t.method.str.startswith("Huber") & (t.bound_type == "outer"))]
    ref = t[t.scenario == "clean"][["method", "quantity", "bound_type", "lo", "hi"]]
    t = t.merge(ref.rename(columns={"lo": "lo0", "hi": "hi0"}), on=["method", "quantity", "bound_type"], how="left")
    gl0 = ref[(ref.method == "OLS") & (ref.bound_type == "inner")][["quantity", "lo", "hi"]]
    t = t.merge(gl0.rename(columns={"lo": "gl_lo0", "hi": "gl_hi0"}), on="quantity", how="left")
    mid, mid0 = (t.lo + t.hi) / 2, (t.lo0 + t.hi0) / 2
    t["dmid"] = mid - mid0
    t["dH"] = np.maximum((t.lo - t.lo0).abs(), (t.hi - t.hi0).abs())
    t["relw"] = (t.hi - t.lo) / (t.hi0 - t.lo0)
    t["dH_GL"] = np.maximum((t.lo - t.gl_lo0).abs(), (t.hi - t.gl_hi0).abs())
    t["broken"] = np.where(t.quantity == "beta1", (mid < t.gl_lo0) | (mid > t.gl_hi0), np.nan)
    t.loc[t.lo.isna(), "broken"] = np.nan  # empty information set: there is no interval
    return t.merge(certain_breakdown(t), on=["scenario", "method", "quantity"], how="left").merge(
        attrs, on="scenario", how="left")


def certain_breakdown(t):
    """Guaranteed classification of β̂₁ breakdown that accounts for the gap between the bounds (own derivation).

    The true interval [lo, hi] satisfies outer_lo ≤ lo ≤ inner_lo and inner_hi ≤ hi ≤ outer_hi, so its
    midpoint lies in [mid_min, mid_max] = [(outer_lo + inner_hi)/2, (inner_lo + outer_hi)/2].
    broken_certain: this whole range is outside the clean Gioia–Lauro interval; unbroken_certain: it is entirely inside.
    For OLS and the information set the bounds are exact, so the classification matches broken. Huber has no guaranteed
    bound (NaN); the DE check shows that its inner bound is practically exact (stage5_validation.csv).
    """
    u = t[t.quantity == "beta1"].set_index(["scenario", "method", "quantity", "bound_type"])[
        ["lo", "hi", "gl_lo0", "gl_hi0"]].unstack("bound_type")
    if ("lo", "outer") not in u:
        return pd.DataFrame(columns=["scenario", "method", "quantity", "mid_min", "mid_max", "broken_certain",
                                     "unbroken_certain"])
    mid_min = (u[("lo", "outer")] + u[("hi", "inner")]) / 2
    mid_max = (u[("lo", "inner")] + u[("hi", "outer")]) / 2
    a, b = u[("gl_lo0", "inner")], u[("gl_hi0", "inner")]
    known = mid_min.notna() & mid_max.notna()
    c = pd.DataFrame({"mid_min": mid_min, "mid_max": mid_max,
                      "broken_certain": np.where(known, (mid_max < a) | (mid_min > b), np.nan),
                      "unbroken_certain": np.where(known, (mid_min >= a) & (mid_max <= b), np.nan)})
    return c.reset_index()


def aggregate(t, info):
    """Metrics over the full-enumeration scenarios: mean/RMSE/max over positions (and over signs within a label)."""
    g = t[t.main.astype(bool)].groupby(["label", "k", "m", "method", "quantity", "bound_type"])
    out = g.agg(n=("lo", "count"), bias=("dmid", "mean"), rmse=("dmid", lambda v: float(np.sqrt(np.mean(v ** 2)))),
                max_abs_dmid=("dmid", lambda v: float(v.abs().max())), mean_dH=("dH", "mean"), max_dH=("dH", "max"),
                mean_relw=("relw", "mean"), mean_dH_GL=("dH_GL", "mean"), share_broken=("broken", "mean"),
                share_broken_certain=("broken_certain", "mean"),
                share_unbroken_certain=("unbroken_certain", "mean")).reset_index()
    im = info[info.main.astype(bool)].groupby(["label", "k", "m"]).empty.mean().rename("share_empty").reset_index()
    out = out.merge(im.assign(method="InfoSet"), on=["label", "k", "m", "method"], how="left")
    return out


def center_metrics(cen):
    g = cen[cen.main.astype(bool)].groupby(["label", "k", "m", "method"])
    return g.agg(n=("compat", "count"), compat=("compat", "mean"),
                 detected=("detected", lambda v: pd.to_numeric(v, errors="coerce").mean())).reset_index()


def corridor_table(res, info, attrs, xq, yq_mid, oracle=None):
    """Level 2: corridor width, Hausdorff distance to the clean corridor and coverage of the clean y_mid at the 9 points."""
    pts = np.round(np.asarray(xq, float), 9)
    p = res[(res.quantity == "pred") & res.x0.round(9).isin(pts)].copy()
    rows = []
    for col in ("inner", "outer"):
        u = p.set_index(["scenario", "method", "x0", "bound"])[col].unstack("bound").reset_index()
        u["bound_type"] = col
        rows.append(u[u["min"].notna()])
    for col in ("inner", "outer"):
        for _, r in info.iterrows():
            if f"tube_lo_1" in info and pd.notna(r.get("tube_lo_1")):
                rows.append(pd.DataFrame({"scenario": r.scenario, "method": "InfoSet", "x0": xq, "bound_type": col,
                                          "min": [r[f"tube_lo_{i + 1}"] for i in range(len(xq))],
                                          "max": [r[f"tube_hi_{i + 1}"] for i in range(len(xq))]}))
    if oracle is not None:
        o = oracle[oracle.quantity == "pred"].pivot_table(index=["scenario", "x0"], columns="bound",
                                                          values="value").reset_index()
        for col in ("inner", "outer"):
            rows.append(o.assign(method="Oracle", bound_type=col)[["scenario", "method", "x0", "bound_type",
                                                                   "min", "max"]])
    c = pd.concat(rows, ignore_index=True)
    c = c[~(c.method.str.startswith("Huber") & (c.bound_type == "outer"))]
    c["xi"] = c.x0.round(9).map({v: i for i, v in enumerate(pts)})
    ref = c[c.scenario == "clean"][["method", "bound_type", "xi", "min", "max"]]
    c = c.merge(ref.rename(columns={"min": "min0", "max": "max0"}), on=["method", "bound_type", "xi"], how="left")
    c = c.merge(attrs, on="scenario", how="left")
    c["width"] = c["max"] - c["min"]
    c["dH"] = np.maximum((c["min"] - c.min0).abs(), (c["max"] - c.max0).abs())
    ym = np.asarray(yq_mid, float)[c.xi.astype(int)]
    anom = [str(pos).split() if isinstance(pos, str) else [] for pos in c.positions]
    c["clean_point"] = [str(i + 1) not in a for i, a in zip(c.xi.astype(int), anom)]
    c["covered"] = (ym >= c["min"] - 1e-9) & (ym <= c["max"] + 1e-9)
    return c


def corridor_metrics(c):
    """Position-averaged corridor metrics, for level 2 scenarios only (m = 1, T1–T3; stage5_plan.md, sec. 5).

    All x_mid lie on GRID, so corridor_table also picks up the points of the m = 3 showcase scenario
    and the information set tubes of other scenarios; they are excluded from the averages.
    """
    lvl2 = c.main.astype(bool) & (c.m == 1) & c.label.isin(["T1+", "T1-", "T2", "T3"])
    s = c[lvl2 | (c.scenario == "clean")]
    agg = s.groupby(["scenario", "label", "k", "m", "method", "bound_type"]).apply(
        lambda g: pd.Series({"width": g.width.mean(), "dH": g.dH.mean(),
                             "coverage": g[g.clean_point].covered.mean()}), include_groups=False).reset_index()
    return agg.groupby(["label", "k", "m", "method", "bound_type"])[["width", "dH", "coverage"]].mean().reset_index()


def breakdown_tables(t, worst):
    """β̂₁ breakdown curves for the worst positions, and empirical breakdown points.

    Breakdown point in m: the smallest m (at k = 10) at which the interval breaks; in k: the smallest k on the curve.
    """
    b1 = t[t.quantity == "beta1"]
    rows = []
    for w in worst.itertuples():
        same = b1[(b1.label == w.label) & (b1.positions == w.positions)]
        rows.append(same.assign(curve_label=w.label, curve_m=w.m))
        cl = b1[b1.scenario == "clean"].assign(label=w.label, curve_label=w.label, curve_m=w.m, k=0.0)
        rows.append(cl)
    cur = pd.concat(rows, ignore_index=True).sort_values(["curve_label", "curve_m", "method", "bound_type", "k"])
    k_br = (cur[cur.broken == 1].groupby(["curve_label", "curve_m", "method", "bound_type"]).k.min()
            .rename("min_k_broken").reset_index())
    m_br = (cur[(cur.k == 10) & (cur.broken == 1)].groupby(["curve_label", "method", "bound_type"]).curve_m.min()
            .rename("min_m_broken_at_k10").reset_index())
    return cur, k_br, m_br


def lts_subsets(res, attrs):
    """Diagnostic of the LTS breakdown mechanism (own, notes/stage5_results.md, sec. 7).

    For each β̂₁ bound of an LTS method, exhaustive search (lts_fit) at the saved configuration z* (x1..x9, y1..y9)
    finds the optimal subset H and the number of anomalous points in it. If the inner bound came
    from the envelope, z* is the configuration of the task where the line was found; b1_recomputed allows checking this.
    """
    r = res[res.method.isin(LTS_METHODS) & (res.quantity == "beta1") & (res.status == "ok")]
    pos = {s: set() if pd.isna(p) else {int(v) for v in str(p).split()}
           for s, p in zip(attrs.scenario, attrs.positions)}
    X = r[[f"x{i}" for i in range(1, 10)]].to_numpy(float)
    Y = r[[f"y{i}" for i in range(1, 10)]].to_numpy(float)
    rows = []
    for row, x, y in zip(r.itertuples(), X, Y):
        _, b1, H = lts_fit(x, y, int(row.method.split("_h")[1]))
        Hn = {int(i) + 1 for i in H}
        anom = pos[row.scenario]
        rows.append({"scenario": row.scenario, "method": row.method, "bound": row.bound, "inner": row.inner,
                     "b1_recomputed": b1, "H": " ".join(map(str, sorted(Hn))), "n_anom": len(anom),
                     "n_anom_in_H": len(anom & Hn)})
    out = pd.DataFrame(rows)
    return out.merge(attrs[["scenario", "label", "k", "m", "positions", "main"]], on="scenario", how="left")


def metrics(T=config.TABLES_DIR):
    """All stage 5 summary tables, from the saved results of run()."""
    res = pd.read_csv(T / "stage5_extremes.csv")
    info = pd.read_csv(T / "stage5_infoset.csv")
    cen = pd.read_csv(T / "stage5_center.csv")
    attrs = pd.read_csv(T / "stage5_scenarios.csv", dtype={"positions": str})
    worst = pd.read_csv(T / "stage5_worst_positions.csv", dtype={"positions": str})
    orc = pd.read_csv(T / "stage5_oracle.csv") if (T / "stage5_oracle.csv").exists() else None
    base = load_datasets()["abs"]
    t = interval_table(res, info, attrs, orc)
    t.to_csv(T / "stage5_intervals.csv", index=False)
    aggregate(t, info).to_csv(T / "stage5_metrics.csv", index=False)
    center_metrics(cen).to_csv(T / "stage5_center_metrics.csv", index=False)
    c = corridor_table(res, info, attrs, base[5], base[6], orc)
    c.to_csv(T / "stage5_corridors.csv", index=False)
    corridor_metrics(c).to_csv(T / "stage5_corridor_metrics.csv", index=False)
    cur, k_br, m_br = breakdown_tables(t, worst)
    cur.to_csv(T / "stage5_breakdown.csv", index=False)
    k_br.merge(m_br, on=["curve_label", "method", "bound_type"], how="outer").to_csv(
        T / "stage5_breakdown_points.csv", index=False)
    lts_subsets(res, attrs).to_csv(T / "stage5_lts_subsets.csv", index=False)


def scenario_from_row(r):
    """Scenario from a row of stage5_scenarios.csv."""
    if r.type == "clean":
        return Scenario("clean")
    return Scenario(r.type, float(r.k), tuple(int(p) - 1 for p in str(r.positions).split()), -1 if r.label == "T1-" else 1)


def rebuild_data(attrs):
    """Contaminated data for each scenario in the table (deterministic, as in run())."""
    base = load_datasets()["abs"]
    b1_0 = gl.ols(base[5], base[6])[1]
    return {r.scenario: contaminate(base, scenario_from_row(r), b1_0) for r in attrs.itertuples()}


def main(argv=None):
    """Standalone stage 5 run: python -m src.stage5 [--resume] [--quick] [--workers N] [--no-validate]."""
    import argparse
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Етап 5: експеримент з аномаліями")
    ap.add_argument("--resume", action="store_true", help="продовжити перерваний прогін з кешу .cache/stage5")
    ap.add_argument("--quick", action="store_true", help="лише k = 10, m = 1 (для розробки; таблиці — у кеші)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-validate", action="store_true", help="не запускати вибіркову перевірку DE")
    a = ap.parse_args(argv)
    run_stage5(workers=a.workers, resume=a.resume, quick=a.quick, validate_de=not a.no_validate)


def run_stage5(workers=None, resume=False, quick=False, validate_de=True):
    from src import plot_stage5

    t0 = time.time()
    res, *_ = run(workers=workers, resume=resume, quick=quick)
    if validate_de:
        validate(res, workers=workers, quick=quick)
    T = CACHE_DIR / "quick" if quick else config.TABLES_DIR
    metrics(T)
    plot_stage5.plot_all(T, CACHE_DIR / "quick" if quick else config.FIGURES_DIR)
    print(f"Етап 5: {(time.time() - t0) / 60:.1f} хв", flush=True)


if __name__ == "__main__":
    main()
