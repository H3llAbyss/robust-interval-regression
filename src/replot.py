"""Rebuilds all figures without recomputing stages 4–5: python -m src.replot

Stages 2–3 are recomputed in full (they are deterministic and take ≈ 5 min) because their plots are built
from in-memory objects; this overwrites the results/tables/stage2–3 tables with the same values.
Stage 4–5 figures are built from the saved tables results/tables/stage4_*.csv and stage5_*.csv.
For a full run from data to figures, use python -m src.run_all.
"""
import sys
import time

import pandas as pd

from src import config, plot_stage4, plot_stage5, stage3
from src.data import build_all
from src.plot_data import plot_stage2
from src.plot_stage3 import plot_all as plot_stage3
from src.stage4 import load_datasets


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t = time.time()
    plot_stage2(build_all())
    plot_stage3(*stage3.run())
    print(f"Рисунки етапів 2–3 готові ({time.time() - t:.0f} с)")
    T = config.TABLES_DIR
    plot_stage4.plot_all(load_datasets(), pd.read_csv(T / "stage4_extremes.csv"), pd.read_csv(T / "stage4_summary.csv"))
    print("Рисунки етапу 4 готові")
    t = time.time()
    plot_stage5.plot_all()
    print(f"Рисунки етапу 5 готові ({time.time() - t:.0f} с)")


if __name__ == "__main__":
    main()
