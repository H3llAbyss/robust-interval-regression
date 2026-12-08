"""Stage 5 plots: corridors on clean and contaminated data, metrics vs k and m, breakdown curves.

Styling: src/plot_style.py. Figure titles and scenario descriptions go into the captions in the thesis text."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from src import config
from src.plot_style import figure, figure_with_legend, save
from src.stage4 import GRID, load_datasets

# Gioia–Lauro is the neutral baseline; the robust methods and the information set use a categorical palette
# (checked with a dataviz validator for 5 slots, adjacent pairs) plus distinct markers as a second encoding.
METHODS = ["OLS", "Huber_eps", "LTS_h8", "LTS_h7", "LTS_h6", "InfoSet"]
COLORS = {"OLS": "#333333", "Huber_eps": "#257de0", "LTS_h8": "#f47230", "LTS_h7": "#00b894", "LTS_h6": "#f2a600",
          "InfoSet": "#ee7fac"}
MARKERS = {"OLS": "o", "Huber_eps": "s", "LTS_h8": "^", "LTS_h7": "v", "LTS_h6": "D", "InfoSet": "P"}
NAMES = {"OLS": "Gioia–Lauro (МНК)", "Huber_eps": "Хьюбер, δᵢ = εᵢ", "LTS_h8": "LTS, h = 8", "LTS_h7": "LTS, h = 7",
         "LTS_h6": "LTS, h = 6", "InfoSet": "інформаційна множина"}
# The oracle (GL without the anomalous points) is a neutral reference line, not a categorical series.
ORACLE = "Oracle"
COLORS[ORACLE], MARKERS[ORACLE], NAMES[ORACLE] = "#8c8c8c", None, "оракул: Gioia–Lauro без аномальних точок"
REF_METHODS = METHODS + [ORACLE]
TYPES = {"T1+": "T1: викид за y, угору", "T1-": "T1: викид за y, униз", "T2": "T2: викид за x (точка важеля)",
         "T3": "T3: викид за x і y", "T4": "T4: широкий інтервал y"}
# The same names on two lines, for narrow panels (4–5 columns across the 16.5 cm text width).
TYPES_2L = {"T1+": "T1: викид за y,\nугору", "T1-": "T1: викид за y,\nуниз", "T2": "T2: викид за x\n(точка важеля)",
            "T3": "T3: викид\nза x і y", "T4": "T4: широкий\nінтервал y"}
REF_FILL = "#d0d0d0"
ANOM = "#c0392b"
TEXT_2 = "#555555"


def _style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _legend_handles(methods, lts_note=True):
    h = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], ms=3.5, lw=1.1, ls=":" if m == ORACLE else "-",
                label=NAMES[m]) for m in methods]
    if lts_note:
        h.append(Line2D([], [], color="#777777", lw=0.8, ls="--", label="LTS: гарантована (зовнішня) межа"))
    return h


# ---------------------------------------------------------------- 1. corridors of the showcase scenarios

def _grid_corr(res, sid, method):
    g = res[(res.scenario == sid) & (res.method == method) & (res.quantity == "pred")]
    g = g[g.x0.round(9).isin(np.round(GRID, 9))]
    p = g.set_index(["x0", "bound"])[["inner", "outer"]].unstack("bound").sort_index()
    return p.index.to_numpy(), p[("inner", "min")].to_numpy(), p[("inner", "max")].to_numpy(), \
        p[("outer", "min")].to_numpy(), p[("outer", "max")].to_numpy()


def _info_grid(info, sid):
    r = info[info.scenario == sid].iloc[0]
    if r.empty or "grid_lo_1" not in info or pd.isna(r.get("grid_lo_1")):
        return None
    return (np.array([r[f"grid_lo_{j + 1}"] for j in range(len(GRID))]),
            np.array([r[f"grid_hi_{j + 1}"] for j in range(len(GRID))]))


def plot_showcase(T, out_dir, data):
    """For each showcase scenario, 2×3 panels: the method's corridor on clean (grey band) and contaminated data."""
    res = pd.read_csv(T / "stage5_extremes.csv")
    info = pd.read_csv(T / "stage5_infoset.csv")
    attrs = pd.read_csv(T / "stage5_scenarios.csv", dtype={"positions": str})
    show = pd.read_csv(T / "stage5_showcase.csv").scenario.tolist()
    base = load_datasets()["abs"]
    for n, sid in enumerate(show, 1):
        ds = data[sid]
        anom = [int(p) - 1 for p in str(attrs[attrs.scenario == sid].positions.iloc[0]).split()]
        fig, axes = figure(13, 2, 3, sharex=True, sharey=True)
        ylo_all = [base[2].min(), ds[2].min()]
        yhi_all = [base[3].max(), ds[3].max()]
        for ax, m in zip(axes.flat, METHODS):
            if m == "InfoSet":
                c0, c1 = _info_grid(info, "clean"), _info_grid(info, sid)
                if c0 is not None:
                    ax.fill_between(GRID, c0[0], c0[1], color=REF_FILL, lw=0)
                if c1 is not None:
                    ax.plot(GRID, c1[0], color=COLORS[m], lw=1.3)
                    ax.plot(GRID, c1[1], color=COLORS[m], lw=1.3)
                else:
                    ax.text(0.5, 0.5, "множина порожня", transform=ax.transAxes, ha="center", va="center",
                            color=ANOM, fontsize=9)
            else:
                x, lo, hi, _, _ = _grid_corr(res, "clean", m)
                ax.fill_between(x, lo, hi, color=REF_FILL, lw=0)
                x, lo, hi, olo, ohi = _grid_corr(res, sid, m)
                ax.plot(x, lo, color=COLORS[m], lw=1.3)
                ax.plot(x, hi, color=COLORS[m], lw=1.3)
                if m.startswith("LTS"):
                    ax.plot(x, olo, color=COLORS[m], lw=0.8, ls="--")
                    ax.plot(x, ohi, color=COLORS[m], lw=0.8, ls="--")
            for i in range(len(ds[0])):
                if i in anom:
                    ax.add_patch(Rectangle((base[0][i], base[2][i]), base[1][i] - base[0][i], base[3][i] - base[2][i],
                                           fc="none", ec="#999999", lw=0.6, ls=":", zorder=3))
                ax.add_patch(Rectangle((ds[0][i], ds[2][i]), ds[1][i] - ds[0][i], ds[3][i] - ds[2][i], fc="none",
                                       ec=ANOM if i in anom else "#333333", lw=1.0 if i in anom else 0.5, zorder=4))
            ax.set_title(NAMES[m])
            _style(ax)
        lo_lim, hi_lim = min(ylo_all) - 250, max(yhi_all) + 250
        axes[0, 0].set_ylim(lo_lim, hi_lim)
        axes[0, 0].set_xlim(min(GRID[0], ds[0].min() - 0.005), max(GRID[-1], ds[1].max() + 0.005))
        for ax in axes[1]:
            ax.set_xlabel("Вміст кисню, wt.%")
        for ax in axes[:, 0]:
            ax.set_ylabel("Мікротвердість, МПа")
        handles = [Patch(fc=REF_FILL, label="коридор методу на чистих даних"),
                   Line2D([], [], color="#555555", lw=1.3, label="коридор на забруднених даних (досягнуті межі)"),
                   Line2D([], [], color="#555555", lw=0.8, ls="--", label="LTS: гарантовані межі"),
                   Patch(fc="none", ec=ANOM, lw=1.0, label="аномальна точка"),
                   Patch(fc="none", ec="#999999", lw=0.6, ls=":", label="її положення в чистих даних")]
        fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
        save(fig, out_dir / f"stage5_corridors_{n}.png")
        plt.close(fig)


# ---------------------------------------------------------------- 2–3. metrics vs k and vs m

def _metric_panels(ax, d, xcol, ycol, methods):
    for m in methods:
        for bt, ls in (("inner", "-"), ("outer", "--")):
            g = d[(d.method == m) & (d.bound_type == bt)].sort_values(xcol)
            if not len(g) or (bt == "outer" and not m.startswith("LTS")):
                continue
            if m == ORACLE:  # reference: dotted, beneath the method series
                ax.plot(g[xcol], g[ycol], ls=":", color=COLORS[m], lw=1.2, zorder=1)
                continue
            ax.plot(g[xcol], g[ycol], ls=ls, color=COLORS[m], marker=MARKERS[m] if bt == "inner" else None,
                    ms=3.5, lw=1.1 if bt == "inner" else 0.8)
    _style(ax)


def _log_y(ax, values):
    """Log y scale; symlog if there are zero values, so that they do not silently vanish from the plot."""
    v = pd.to_numeric(values, errors="coerce").dropna()
    if len(v) and (v <= 0).any():
        ax.set_yscale("symlog", linthresh=10)
    else:
        ax.set_yscale("log")


def plot_metrics(T, out_dir):
    met = pd.read_csv(T / "stage5_metrics.csv")
    b1 = met[met.quantity == "beta1"]
    labels = [l for l in TYPES if l in set(b1.label)]
    methods = [m for m in REF_METHODS if m in set(b1.method)]
    # vs k (m = 1)
    fig, top, axes, bottom = figure_with_legend(13, 2.2, 2, len(labels), sharex=True, sharey="row", squeeze=False)
    for j, lab in enumerate(labels):
        d = b1[(b1.label == lab) & (b1.m == 1)]
        _metric_panels(axes[0, j], d, "k", "mean_dH", methods)
        _metric_panels(axes[1, j], d, "k", "share_broken", methods)
        axes[0, j].set_title(TYPES_2L[lab], fontsize=8)
    _log_y(axes[0, 0], b1[b1.m == 1].mean_dH)
    axes[1, 0].set_ylim(-0.05, 1.05)
    axes[1, 0].set_xticks(sorted(b1[b1.m == 1].k.unique()))
    axes[0, 0].set_ylabel("Середня відстань Хаусдорфа\nβ̂₁ до чистого інтервалу,\nМПа/wt.%")
    axes[1, 0].set_ylabel("Частка зламаних\nінтервалів β̂₁")
    top.supxlabel("k (відхилення в одиницях εᵢ)", fontsize=9)
    bottom.legend(handles=_legend_handles(methods), loc="center", ncol=2, frameon=False)
    save(fig, out_dir / "stage5_metric_vs_k.png")
    plt.close(fig)

    # vs m (k = 10)
    labs_m = [l for l in labels if l != "T4"]
    if not (b1.m > 1).any():
        return
    fig, top, axes, bottom = figure_with_legend(13, 2.2, 2, len(labs_m), sharex=True, sharey="row", squeeze=False)
    for j, lab in enumerate(labs_m):
        d = b1[(b1.label == lab) & (b1.k == 10)]
        _metric_panels(axes[0, j], d, "m", "mean_dH", methods)
        _metric_panels(axes[1, j], d, "m", "share_broken", methods)
        axes[0, j].set_title(TYPES_2L[lab], fontsize=8)
    _log_y(axes[0, 0], b1[(b1.k == 10) & (b1.label != "T4")].mean_dH)
    axes[1, 0].set_ylim(-0.05, 1.05)
    axes[1, 0].set_xticks([1, 2, 3])
    axes[0, 0].set_ylabel("Середня відстань Хаусдорфа\nβ̂₁ до чистого інтервалу,\nМПа/wt.%")
    axes[1, 0].set_ylabel("Частка зламаних\nінтервалів β̂₁")
    top.supxlabel("m (кількість аномальних точок)", fontsize=9)
    bottom.legend(handles=_legend_handles(methods), loc="center", ncol=2, frameon=False)
    save(fig, out_dir / "stage5_metric_vs_m.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4. breakdown curves

def plot_breakdown(T, out_dir):
    """Midpoint of the β̂₁ interval vs k for the worst positions. Breakdown means the midpoint leaves the clean
    Gioia–Lauro interval (grey band); this criterion is the same for all methods (stage5_plan.md, sec. 6)."""
    cur = pd.read_csv(T / "stage5_breakdown.csv")
    cur["mid"] = (cur.lo + cur.hi) / 2
    labels = [l for l in TYPES if l in set(cur.curve_label)]
    ms = sorted(cur.curve_m.unique())
    methods = [m for m in REF_METHODS if m in set(cur.method)]
    gl0 = cur[(cur.method == "OLS") & (cur.k == 0)].iloc[0]
    a, b = gl0.gl_lo0, gl0.gl_hi0
    w = b - a
    # Axis limits follow the data, but no further than 3 clean-interval widths from it (the rest is clipped, see the caption).
    vals = cur.mid.dropna()
    y0, y1 = max(vals.min(), a - 3 * w), min(vals.max(), b + 3 * w)
    pad = 0.04 * (y1 - y0)
    clipped = (vals.min() < y0) or (vals.max() > y1)
    fig, top, axes, bottom = figure_with_legend(4.2 * len(ms) + 4.5, 2.7, len(ms), len(labels), sharex=True,
                                                sharey=True, squeeze=False)
    for i, m in enumerate(ms):
        for j, lab in enumerate(labels):
            ax = axes[i, j]
            d = cur[(cur.curve_label == lab) & (cur.curve_m == m)]
            ax.axhspan(a, b, color="#eeeeee", lw=0)
            _metric_panels(ax, d, "k", "mid", methods)
            if i == 0:
                ax.set_title(TYPES_2L[lab], fontsize=8)
            if j == 0:
                ax.set_ylabel(f"m = {m}")
    axes[0, 0].set_ylim(y0 - pad, y1 + pad)
    handles = _legend_handles(methods) + [Patch(fc="#eeeeee", label="чистий інтервал Gioia–Lauro (злам – вихід за нього)")]
    top.supxlabel("k (відхилення в одиницях εᵢ)", fontsize=9)
    top.supylabel("Середина інтервалу β̂₁, МПа/wt.%", fontsize=9)
    bottom.legend(handles=handles, loc="center", ncol=2, frameon=False)
    if clipped:  # the figure caption in the thesis text mentions the clipped lines
        print("stage5_breakdown.png: частину ліній обрізано рамкою осі")
    save(fig, out_dir / "stage5_breakdown.png")
    plt.close(fig)


def plot_all(T=config.TABLES_DIR, out_dir=config.FIGURES_DIR, data=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_metrics(T, out_dir)
    plot_breakdown(T, out_dir)
    if data is None:
        from src.stage5 import rebuild_data
        data = rebuild_data(pd.read_csv(T / "stage5_scenarios.csv", dtype={"positions": str}))
    plot_showcase(T, out_dir, data)
