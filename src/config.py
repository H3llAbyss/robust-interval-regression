"""Project paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

ORIGINAL_CSV = DATA_DIR / "original.csv"

# Maximum relative error of microhardness: article_2019, p. 3, Δ_max = 5 %.
Y_REL_ERROR = 0.05

# Oxygen content error variants (Problem.md):
X_REL_ERROR = 0.05   # variant A: 5 % relative error
X_ABS_ERROR = 0.005  # variant B: 0.005 wt.% absolute error

# Main variant (decided 2026-12-07, notes/decisions.md); "rel" is kept for sensitivity analysis.
MAIN_X_VARIANT = "abs"

SEED = 20261207
