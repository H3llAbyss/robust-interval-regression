"""Loads the source data and builds data with double interval uncertainty."""
import numpy as np
import pandas as pd

from src import config


def round_half_up(numerator: int, denominator: int) -> int:
    """Integer division rounding halves up (the rounding used for the Hᵢ bounds in article_2019)."""
    return (2 * numerator + denominator) // (2 * denominator)


def load_original(path=config.ORIGINAL_CSV) -> pd.DataFrame:
    """Data table from article_2019, p. 2 of the PDF (Experimental data for Zr1%Nb alloy).

    Checks that the file follows the interval construction rule of article_2019, eq. (6):
    Hᵢ = yᵢ·(1 ± Δ_max), Δ_max = 5 %, yᵢ = average.
    Adds the midpoint y_mid and radius y_rad of the intervals Hᵢ.
    """
    df = pd.read_csv(path)
    if len(df) != 9:
        raise ValueError(f"очікувалось 9 рядків (N = 9, article_2019 с. 3), отримано {len(df)}")
    pct = round(config.Y_REL_ERROR * 100)
    for row in df.itertuples():
        lo = round_half_up(int(row.y_avg) * (100 - pct), 100)
        hi = round_half_up(int(row.y_avg) * (100 + pct), 100)
        if (lo, hi) != (row.y_lower, row.y_upper):
            raise ValueError(f"рядок {row.i}: H = [{row.y_lower}; {row.y_upper}], за ф. (6) [{lo}; {hi}]")
    df["y_mid"] = (df.y_lower + df.y_upper) / 2
    df["y_rad"] = (df.y_upper - df.y_lower) / 2
    return df


def make_double_interval(df: pd.DataFrame, mode: str, error: float) -> pd.DataFrame:
    """Makes the input variable interval-valued (as stated in Problem.md).

    mode="rel": xᵢ ∈ [xᵢ·(1 − error), xᵢ·(1 + error)]
    mode="abs": xᵢ ∈ [xᵢ − error, xᵢ + error]
    The y intervals are taken from article_2019 unchanged.
    """
    x = df["x"].to_numpy(dtype=float)
    if mode == "rel":
        rad = x * error
    elif mode == "abs":
        rad = np.full_like(x, error)
    else:
        raise ValueError(f"невідомий mode: {mode}")
    out = pd.DataFrame({
        "i": df["i"],
        "x": x,
        "x_lower": np.round(x - rad, 10),
        "x_upper": np.round(x + rad, 10),
        "x_mid": x,
        "x_rad": np.round(rad, 10),
        "y_lower": df["y_lower"],
        "y_upper": df["y_upper"],
        "y_mid": df["y_mid"],
        "y_rad": df["y_rad"],
    })
    out["x_rel_error"] = np.round(out.x_rad / out.x, 10)
    return out


def x_overlaps(dd: pd.DataFrame) -> list[tuple[int, int, float]]:
    """Pairs of adjacent points whose x intervals intersect: (i, i+1, overlap length)."""
    res = []
    for a, b in zip(dd.itertuples(), list(dd.itertuples())[1:]):
        ov = min(a.x_upper, b.x_upper) - max(a.x_lower, b.x_lower)
        if ov >= -1e-12:
            res.append((a.i, b.i, round(max(ov, 0.0), 10)))
    return res


def build_all() -> dict[str, pd.DataFrame]:
    """Writes data/double_interval_rel.csv, data/double_interval_abs.csv and a summary table."""
    df = load_original()
    variants = {
        "rel": make_double_interval(df, "rel", config.X_REL_ERROR),
        "abs": make_double_interval(df, "abs", config.X_ABS_ERROR),
    }
    rows = []
    for name, dd in variants.items():
        dd.to_csv(config.DATA_DIR / f"double_interval_{name}.csv", index=False)
        ovl = x_overlaps(dd)
        rows.append({
            "variant": name,
            "x_rel_error_mean": dd.x_rel_error.mean(),
            "x_rel_error_min": dd.x_rel_error.min(),
            "x_rel_error_max": dd.x_rel_error.max(),
            "x_abs_error_mean": dd.x_rad.mean(),
            "n_touching_or_overlapping_pairs": len(ovl),
            "pairs": "; ".join(f"{a}-{b}:{o:g}" for a, b, o in ovl),
        })
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / "stage2_x_error_summary.csv", index=False)
    return variants
