"""Tests of the figure styling (src/plot_style.py; notes/thesis_requirements.md, sec. 16, 19)."""
import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from src.plot_style import CM, TEXT_WIDTH_CM, comma, figure, save


def test_figure_has_text_width(tmp_path):
    """A text-wide figure (16.5 cm) is inserted into Word unscaled; any other width is an error."""
    fig, _ = figure(8, 1, 2)
    assert fig.get_figwidth() == pytest.approx(TEXT_WIDTH_CM * CM)
    save(fig, tmp_path / "ok.png")
    w, _ = struct.unpack(">II", (tmp_path / "ok.png").read_bytes()[16:24])
    assert abs(w - TEXT_WIDTH_CM / 2.54 * 300) < 1  # 1948 px at 300 dpi
    plt.close(fig)
    fig = plt.figure(figsize=(15, 5))
    with pytest.raises(ValueError):
        save(fig, Path(tmp_path / "bad.png"))
    plt.close(fig)


NBSP = " "


def test_comma_decimal_and_grouping():
    assert comma("0.15") == "0,15"
    assert comma("1000") == "1000"                    # four-digit numbers: no space, as in the thesis text
    assert comma("12000") == f"12{NBSP}000"           # five or more digits: groups separated by a no-break space
    assert comma("10451.81") == f"10{NBSP}451,81"
    assert comma("0.0005") == "0,0005"                # the fractional part is not grouped
    assert comma("−2000") == "−2000"
    assert comma("$10^{4}$") == "$10^{4}$"
    assert comma("$1.5$") == "$1{,}5$"                # no space after the comma in mathtext
    assert comma("") == ""
