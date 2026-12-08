"""Plot of the original and double-interval data (styling: src/plot_style.py)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src import config
from src.plot_style import figure, save
from src.data import load_original


def plot_stage2(variants: dict) -> None:
    """Three panels: original (exact x), main variant B (0.005 wt.%), variant A (5 %).

    The panel order matches the stage 3 corridor figure and the tables in section 5.
    """
    df = load_original()
    fig, axes = figure(6.5, 1, 3, sharey=True)

    ax = axes[0]
    ax.vlines(df.x, df.y_lower, df.y_upper, color="tab:blue", lw=1.5)
    ax.plot(df.x, df.y_avg, "o", color="tab:blue", ms=3)
    ax.set_title("Точні xᵢ, інтервали Hᵢ")

    titles = {"rel": "Варіант A: xᵢ ± 5 %", "abs": "Варіант B: xᵢ ± 0,005 wt.%"}
    for ax, name in zip(axes[1:], ("abs", "rel")):
        for r in variants[name].itertuples():
            ax.add_patch(Rectangle((r.x_lower, r.y_lower), r.x_upper - r.x_lower, r.y_upper - r.y_lower,
                                   fc="tab:blue", alpha=0.25, ec="tab:blue"))
            ax.annotate(str(r.i), (r.x_mid, r.y_upper), ha="center", va="bottom", fontsize=7)
        ax.set_title(titles[name])

    for ax in axes:
        ax.set_xlim(0.065, 0.185)
        ax.set_xlabel("Вміст кисню, wt.%")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Мікротвердість, МПа")
    save(fig, config.FIGURES_DIR / "stage2_data.png")
    plt.close(fig)
