"""Stage 3 plots: information sets and corridors (styling: src/plot_style.py)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import ScalarFormatter

from src import config
from src.infoset import tube
from src.plot_style import figure, save
from src.stage3 import GRID, PUB_LSM


def _poly(ax, V, **kw):
    if len(V):
        ax.add_patch(Polygon(V[:, ::-1], closed=True, **kw))  # X axis is b2, Y axis is b1 (as in Fig. 2 of the article)


def plot_infosets(a, b, c):
    coef = c["coef"].set_index(["dataset", "coef", "bound"]).value
    fig, axes = figure(12.5, 1, 2)

    ax = axes[0]
    _poly(ax, a["V"]["B9_all"], fc="0.75", ec="k", lw=1.0, label="інформаційна множина, усі 9 точок")
    _poly(ax, a["V"]["B8_no5"], fill=False, ec="tab:red", lw=1.0, ls="--", label="інформаційна множина без точки 5")
    Vp = a["V"]["published"]
    ax.plot(Vp[:, 1], Vp[:, 0], "o", color="tab:red", ms=3.5, label="опубліковані вершини")
    ols = a["ols"].set_index("fit")
    ax.plot(ols.loc["y_avg", "b2_slope"], ols.loc["y_avg", "b1_intercept"], "s", color="tab:blue", ms=3.5, label="МНК за середніми значеннями yᵢ")
    ax.plot(PUB_LSM[1], PUB_LSM[0], "x", color="tab:blue", ms=6, mew=1.2, label="МНК, опублікована оцінка")
    ax.set_title("Точні xᵢ")

    ax = axes[1]
    _poly(ax, a["V"]["B9_all"], fc="0.75", ec="k", lw=0.7, label="інформаційна множина, точні xᵢ")
    styles = {"weak_abs": ("tab:blue", "-"), "weak_rel": ("tab:green", "-"),
              "strong_abs": ("tab:blue", ":"), "strong_rel": ("tab:green", ":")}
    names = {"weak_abs": "слабка, xᵢ ± 0,005 wt.%", "weak_rel": "слабка, xᵢ ± 5 %",
             "strong_abs": "сильна, xᵢ ± 0,005 wt.%", "strong_rel": "сильна, xᵢ ± 5 %"}
    for k, (col, ls) in styles.items():
        if len(b["V"][k]):
            _poly(ax, b["V"][k], fill=False, ec=col, ls=ls, lw=1.0, label=names[k])
    ds_names = {"orig": "точні xᵢ", "abs": "xᵢ ± 0,005 wt.%", "rel": "xᵢ ± 5 %"}
    for ds, col in (("orig", "k"), ("abs", "tab:blue"), ("rel", "tab:green")):
        b1lo, b1hi = coef[(ds, "beta1", "min")], coef[(ds, "beta1", "max")]
        b0lo, b0hi = coef[(ds, "beta0", "min")], coef[(ds, "beta0", "max")]
        ax.add_patch(Rectangle((b1lo, b0lo), b1hi - b1lo, b0hi - b0lo, fill=False, ec=col, ls="-.", lw=0.7,
                               label=f"брус Gioia–Lauro, {ds_names[ds]}"))
    ax.set_title("Інтервальні xᵢ")

    for ax in axes:
        ax.autoscale_view()
        ax.set_xlabel("Нахил β₁, МПа/wt.%")
        ax.set_ylabel("Вільний член β₀, МПа")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False)
    save(fig, config.FIGURES_DIR / "stage3_infosets.png")
    plt.close(fig)


def plot_corridors(df, variants, a, b, c):
    g = c["grid"]
    fig, axes = figure(8.5, 1, 3, sharey=True)
    panels = [("orig", None, "B9_all", "Точні xᵢ"),
              ("abs", variants["abs"], "weak_abs", "Варіант B: xᵢ ± 0,005 wt.%\n(основний)"),
              ("rel", variants["rel"], "weak_rel", "Варіант A: xᵢ ± 5 %")]
    for ax, (ds, dd, setname, title) in zip(axes, panels):
        if dd is None:
            ax.vlines(df.x, df.y_lower, df.y_upper, color="0.4", lw=2, alpha=0.6)
        else:
            for r in dd.itertuples():
                ax.add_patch(Rectangle((r.x_lower, r.y_lower), r.x_upper - r.x_lower, r.y_upper - r.y_lower,
                                       fc="0.6", alpha=0.25, ec="0.4"))
        lo, hi = tube(a["V"]["B9_all"] if ds == "orig" else b["V"][setname], GRID)
        ax.plot(GRID, lo, "k-", lw=1.0, label="коридор інформаційної множини (слабка сумісність)")
        ax.plot(GRID, hi, "k-", lw=1.0)
        if ds != "orig" and len(b["V"][f"strong_{ds}"]):
            slo, shi = tube(b["V"][f"strong_{ds}"], GRID)
            ax.plot(GRID, slo, "k:", lw=0.9, label="коридор інформаційної множини (сильна сумісність)")
            ax.plot(GRID, shi, "k:", lw=0.9)
        gg = g[g.dataset == ds]
        ax.fill_between(gg.x, gg.exact_lo, gg.exact_hi, color="tab:orange", alpha=0.35,
                        label="Gioia–Lauro: множина МНК-прогнозів")
        ax.set_title(title)
        ax.set_xlabel("Вміст кисню, wt.%")
        ax.set_xlim(GRID[0], GRID[-1])
        ax.set_ylim(1050, 1850)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Мікротвердість, МПа")
    handles, labels = {}, []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=1, frameon=False)
    save(fig, config.FIGURES_DIR / "stage3_corridors.png")
    plt.close(fig)


def plot_widths():
    w = pd.read_csv(config.TABLES_DIR / "stage3_corridor_widths.csv")
    w = w[w.x != "mean"].astype(float)
    cols = {"3a_box_eq23": ("брус інформаційної множини, точні xᵢ", "0.5", "--"),
            "3a_B9_all": ("інформаційна множина, точні xᵢ (9 точок)", "k", "-"),
            "3a_published": ("інформаційна множина, опублікована (без точки 5)", "k", ":"),
            "3b_weak_abs": ("інформаційна множина, слабка, xᵢ ± 0,005 wt.%", "tab:blue", "-"),
            "3b_strong_abs": ("інформаційна множина, сильна, xᵢ ± 0,005 wt.%", "tab:blue", ":"),
            "3c_GL_orig_exact": ("Gioia–Lauro, точні xᵢ", "tab:orange", "-"),
            "3c_GL_abs_exact": ("Gioia–Lauro, xᵢ ± 0,005 wt.%", "tab:red", "-"),
            "3c_GL_abs_IA": ("Gioia–Lauro, інтервальна арифметика, xᵢ ± 0,005 wt.%", "tab:red", "--")}
    fig, ax = figure(12)
    for k, (lab, col, ls) in cols.items():
        if k in w:
            ax.plot(w.x, w[k], ls, color=col, marker="o", ms=3, lw=1.0, label=lab)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_yticks([10, 20, 50, 100, 200, 500, 1000, 2000])
    ax.set_xlabel("Вміст кисню, wt.%")
    ax.set_ylabel("Ширина коридору, МПа\n(логарифмічна шкала)")
    ax.grid(alpha=0.3, which="both")
    fig.legend(loc="outside lower center", ncol=1, frameon=False)
    save(fig, config.FIGURES_DIR / "stage3_widths.png")
    plt.close(fig)


def plot_all(df, variants, a, b, c):
    plot_infosets(a, b, c)
    plot_corridors(df, variants, a, b, c)
    plot_widths()
