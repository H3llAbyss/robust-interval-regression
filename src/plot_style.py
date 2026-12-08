"""Shared figure styling for the thesis text (notes/thesis_requirements.md, sec. 19).

- The decimal separator is a comma, including tick labels (style guide [О, pp. 8–10, 21–22]).
- The figure title goes into the caption in the thesis text, not into the PNG, so figures have no suptitle.
- Resolution is 300 dpi (CLAUDE.md, sec. 4).
- The canvas is as wide as the page text (16.5 cm). Word inserts the figure unscaled, so the fonts in it
  have their nominal size: 9 pt for axis labels and panel titles, 8 pt for tick labels and legends.
  The style guide does not specify figure font sizes; this is our own choice (notes/decisions.md, 2026-12-08).

matplotlib formats tick labels with a dot, so every axis formatter is wrapped in CommaFormatter
right before saving (after set_xscale/set_yscale, which replace the formatters).
"""
import re

import matplotlib
from matplotlib.ticker import Formatter

DPI = 300
CM = 1 / 2.54
# Text width: A4 21 cm minus the left (3 cm) and right (1.5 cm) margins (src/build_thesis.py, thesis_requirements.md, sec. 13).
TEXT_WIDTH_CM = 16.5

RC = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.handlelength": 1.8,
    "legend.columnspacing": 1.2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "patch.linewidth": 0.6,
}
matplotlib.rcParams.update(RC)
_NUM_DOT = re.compile(r"(?<=\d)\.(?=\d)")
_INT = re.compile(r"(?<![\d,])\d+")  # integer part (not the fractional part after a comma)


def _group(m: re.Match) -> str:
    """Splits integer parts of five or more digits into groups with a no-break space ("22 166", [О, p. 10])."""
    d = m.group(0)
    return d if len(d) < 5 else f"{int(d):,}".replace(",", "\u00a0")


def comma(s: str) -> str:
    """Replaces the decimal point between digits with a comma; in mathtext ($…$) with {,} so that no space appears.

    Integer parts of five or more digits are split into groups; four-digit ones stay unsplit, as in the thesis text
    (thesis/README.md, still to be verified for four-digit numbers).
    """
    if not s:
        return s
    if s.startswith("$") and s.endswith("$"):
        return _NUM_DOT.sub("{,}", s)
    return _INT.sub(_group, _NUM_DOT.sub(",", s))


class CommaFormatter(Formatter):
    """Wraps any axis formatter: delegates everything to it and puts a comma into the finished label."""

    def __init__(self, base: Formatter):
        self.base = base

    def __call__(self, x, pos=None):
        return comma(self.base(x, pos))

    def set_axis(self, axis):
        super().set_axis(axis)
        self.base.set_axis(axis)

    def set_locs(self, locs):
        self.base.set_locs(locs)

    def get_offset(self):
        return comma(self.base.get_offset())

    def format_data(self, value):
        return comma(self.base.format_data(value))

    def format_data_short(self, value):
        return comma(self.base.format_data_short(value))


def _wrap(axis):
    for get, put in ((axis.get_major_formatter, axis.set_major_formatter),
                     (axis.get_minor_formatter, axis.set_minor_formatter)):
        f = get()
        if not isinstance(f, CommaFormatter):
            put(CommaFormatter(f))


def figure(height_cm: float, nrows: int = 1, ncols: int = 1, **kw):
    """Figure as wide as the page text (TEXT_WIDTH_CM) with the given height; constrained layout.

    Put a legend below the panels with fig.legend(loc="outside lower center"): constrained layout
    then reserves space for it.
    """
    import matplotlib.pyplot as plt

    return plt.subplots(nrows, ncols, figsize=(TEXT_WIDTH_CM * CM, height_cm * CM), layout="constrained", **kw)


def figure_with_legend(height_cm: float, legend_cm: float, nrows: int = 1, ncols: int = 1, **kw):
    """Text-wide figure with a separate strip of height legend_cm below the panels for the legend.

    Needed when the panels share an axis label (supxlabel/supylabel): in a plain figure() that label and
    a loc="outside lower center" legend compete for the same space at the bottom and overlap.
    Returns (fig, top, axes, bottom): put axis labels on top and the legend via bottom.legend(loc="center").
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(TEXT_WIDTH_CM * CM, height_cm * CM), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[height_cm - legend_cm, legend_cm])
    axes = top.subplots(nrows, ncols, **kw)
    return fig, top, axes, bottom


def save(fig, path):
    """Puts a decimal comma on all axes of the figure and saves it as a 300 dpi PNG.

    The figure must be text-wide (created with figure()); otherwise Word will scale it
    and the fonts will no longer match RC.
    """
    if abs(fig.get_figwidth() - TEXT_WIDTH_CM * CM) > 1e-6:
        raise ValueError(f"{path.name}: ширина полотна {fig.get_figwidth() / CM:.2f} см, "
                         f"а має бути {TEXT_WIDTH_CM} см (src.plot_style.figure)")
    for ax in fig.axes:
        _wrap(ax.xaxis)
        _wrap(ax.yaxis)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
