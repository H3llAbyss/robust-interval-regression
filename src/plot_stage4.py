"""Stage 4 plots: robust corridors and coefficient intervals on clean data (styling: src/plot_style.py)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

from src import config
from src.plot_style import figure, save
from src.stage4 import MAIN_DATASET, METHODS

# Categorical palette for the datasets (checked with a dataviz validator for 3 slots, all pairs).
DS_COLORS = {"orig": "#257de0", "abs": "#f47230", "rel": "#00b894"}
DS_MARKERS = {"orig": "o", "abs": "s", "rel": "D"}
DS_NAMES = {"orig": "точні xᵢ", "abs": "xᵢ ± 0,005 wt.% (основний)", "rel": "xᵢ ± 5 %"}
METHOD_COLOR = "#257de0"  # the method compared with OLS in the corridor plot
REF_FILL, REF_EDGE = "#c8c8c8", "#8a8a8a"  # OLS (Gioia–Lauro) is the neutral grey baseline
TEXT_2 = "#555555"
METHOD_NAMES = {"OLS": "Gioia–Lauro (МНК)", "Huber_eps": "Хьюбер, δᵢ = εᵢ", "Huber_0.5eps": "Хьюбер, δᵢ = 0,5εᵢ",
                "Huber_2eps": "Хьюбер, δᵢ = 2εᵢ", "Huber_stat": "Хьюбер, δ = 1,345·s",
                "LTS_h8": "LTS, h = 8", "LTS_h7": "LTS, h = 7", "LTS_h6": "LTS, h = 6"}


def _style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _corridor(res, method):
    g = res[(res.dataset == MAIN_DATASET) & (res.method == method) & (res.quantity == "pred")]
    p = g.pivot_table(index="x0", columns="bound", values=["inner", "outer"], dropna=False).sort_index()
    return p.index.to_numpy(), p[("inner", "min")].to_numpy(), p[("inner", "max")].to_numpy(), \
        p[("outer", "min")].to_numpy(), p[("outer", "max")].to_numpy()


def plot_corridors(datasets, res):
    """Small multiples (abs dataset): each panel shows a method's corridor against the OLS (Gioia–Lauro) corridor."""
    xlo, xhi, ylo, yhi = datasets[MAIN_DATASET][:4]
    panels = ["Huber_eps", "LTS_h8", "LTS_h7", "LTS_h6"]
    x_ref, ref_lo, ref_hi, _, _ = _corridor(res, "OLS")
    fig, axes = figure(13, 2, 2, sharex=True, sharey=True)
    for ax, m in zip(axes.flat, panels):
        for a, b, c, d in zip(xlo, xhi, ylo, yhi):
            ax.add_patch(Rectangle((a, c), b - a, d - c, fc="none", ec="#333333", lw=0.5, zorder=3))
        ax.fill_between(x_ref, ref_lo, ref_hi, color=REF_FILL, alpha=0.7, lw=0, zorder=1)
        x, lo, hi, olo, ohi = _corridor(res, m)
        ax.plot(x, lo, color=METHOD_COLOR, lw=1.3, zorder=4)
        ax.plot(x, hi, color=METHOD_COLOR, lw=1.3, zorder=4)
        if m.startswith("LTS"):
            gap = ~(np.isclose(lo, olo) & np.isclose(hi, ohi))
            ax.plot(x, olo, color=METHOD_COLOR, lw=0.9, ls="--", zorder=4)
            ax.plot(x, ohi, color=METHOD_COLOR, lw=0.9, ls="--", zorder=4)
            if gap.any():
                ax.plot(x[gap], np.where(~np.isclose(lo, olo), olo, ohi)[gap], "o", ms=3, mfc="white",
                        mec=METHOD_COLOR, mew=0.7, zorder=5)
        ax.set_title(METHOD_NAMES[m])
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Вміст кисню, wt.%")
    for ax in axes[:, 0]:
        ax.set_ylabel("Мікротвердість, МПа")
    axes[0, 0].set_xlim(x_ref[0], x_ref[-1])
    handles = [Patch(fc=REF_FILL, ec="none", alpha=0.7, label="Gioia–Lauro (МНК): множина прогнозів"),
               Line2D([], [], color=METHOD_COLOR, lw=1.3, label="робастний метод: досягнуті межі"),
               Line2D([], [], color=METHOD_COLOR, lw=0.9, ls="--", label="LTS: гарантовані (зовнішні) межі"),
               Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=METHOD_COLOR, mew=0.7,
                      label="LTS: межі не збіглися"),
               Patch(fc="none", ec="#333333", lw=0.5, label="дані: Xᵢ × Hᵢ")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save(fig, config.FIGURES_DIR / "stage4_corridors.png")
    plt.close(fig)


def plot_widths(summ):
    """Mean corridor width at the points xᵢ: grouped horizontal bars; the outer LTS bound is a tick mark."""
    methods = [m[0] for m in METHODS]
    dsets = ["orig", "abs", "rel"]
    fig, ax = figure(11)
    bh = 0.26
    s = summ.set_index(["dataset", "method"])
    for k, ds in enumerate(dsets):
        y = np.arange(len(methods)) + (k - 1) * bh
        w = np.array([s.loc[(ds, m), "corridor_mean_width_inner"] for m in methods])
        wo = np.array([s.loc[(ds, m), "corridor_mean_width_outer"] for m in methods])
        ax.barh(y, w, height=bh, color=DS_COLORS[ds], ec="white", lw=0.5, label=DS_NAMES[ds])
        for yi, wi, woi in zip(y, w, wo):
            if np.isfinite(woi) and woi > wi * (1 + 1e-6):
                ax.plot([wi, woi], [yi, yi], color="#333333", lw=0.7)
                ax.plot([woi, woi], [yi - bh * 0.35, yi + bh * 0.35], color="#333333", lw=0.8)
            if ds == MAIN_DATASET:
                ax.text(max(wi, woi if np.isfinite(woi) else 0) + 4, yi, f"{wi:.0f}", va="center",
                        fontsize=7, color=TEXT_2)
    ax.set_yticks(np.arange(len(methods)), [METHOD_NAMES[m] for m in methods])
    ax.invert_yaxis()
    ax.set_xlabel("Середня ширина коридору в точках xᵢ, МПа")
    _style(ax)
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="#333333", lw=0.7, marker="|", ms=6, label="LTS: гарантована (зовнішня) межа"))
    ax.legend(handles=handles, loc="upper right", frameon=False)
    # The labelled values are the attained (inner) widths for the abs dataset; the figure caption in the text explains this.
    save(fig, config.FIGURES_DIR / "stage4_widths.png")
    plt.close(fig)


def plot_coefficients(summ):
    """β̂₁ and β̂₀ intervals for all methods and datasets: the thick line is the attained interval, the thin one the guaranteed."""
    methods = [m[0] for m in METHODS]
    dsets = ["orig", "abs", "rel"]
    s = summ.set_index(["dataset", "method"])
    fig, axes = figure(10, 1, 2, sharey=True)
    for ax, q, unit in ((axes[0], "beta1", "Нахил β̂₁, МПа/wt.%"), (axes[1], "beta0", "Вільний член β̂₀, МПа")):
        for k, ds in enumerate(dsets):
            for i, m in enumerate(methods):
                yi = i + (k - 1) * 0.22
                lo, hi = s.loc[(ds, m), f"{q}_lo_inner"], s.loc[(ds, m), f"{q}_hi_inner"]
                olo, ohi = s.loc[(ds, m), f"{q}_lo_outer"], s.loc[(ds, m), f"{q}_hi_outer"]
                if np.isfinite(olo):
                    ax.plot([olo, ohi], [yi, yi], color=DS_COLORS[ds], lw=0.7, alpha=0.9)
                ax.plot([lo, hi], [yi, yi], color=DS_COLORS[ds], lw=3, solid_capstyle="butt",
                        label=DS_NAMES[ds] if i == 0 else None)
                ax.plot([lo, hi], [yi, yi], ls="", marker=DS_MARKERS[ds], ms=3, color=DS_COLORS[ds],
                        mec="white", mew=0.4)
        ax.set_xlabel(unit)
        # At most five ticks: otherwise the five-digit labels with a thousands space run into each other.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        _style(ax)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(methods)), [METHOD_NAMES[m] for m in methods])
    axes[0].invert_yaxis()
    handles, _ = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#777777", lw=0.7, label="тонка лінія: гарантований (зовнішній) інтервал LTS"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save(fig, config.FIGURES_DIR / "stage4_coefficients.png")
    plt.close(fig)


def plot_all(datasets, res, summ):
    plot_corridors(datasets, res)
    plot_widths(summ)
    plot_coefficients(summ)
