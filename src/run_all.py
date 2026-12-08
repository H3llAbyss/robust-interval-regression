"""Full run: python -m src.run_all [--no-validate] [--workers N] [--resume] [--skip-stage5]

Stages: 2 (data), 3 (baseline models), 4 (robust methods on clean data), 5 (anomaly experiment).
--no-validate skips the independent differential evolution checks (stages 4 and 5).
Stage 5 takes several hours; --resume continues it from the .cache/stage5 cache after an interruption,
and --skip-stage5 skips it (the stage 5 tables in results/ then remain from the previous run).
"""
import argparse
import sys
import time

from src import config, plot_stage4, stage3, stage4, stage5
from src.data import build_all
from src.plot_data import plot_stage2
from src.plot_stage3 import plot_all


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Повний прогін дослідження")
    p.add_argument("--no-validate", action="store_true", help="не запускати DE-перевірку етапу 4")
    p.add_argument("--workers", type=int, default=None, help="кількість процесів для етапів 4–5 (типово — усі ядра)")
    p.add_argument("--resume", action="store_true", help="етап 5: продовжити з кешу .cache/stage5")
    p.add_argument("--skip-stage5", action="store_true", help="не запускати етап 5")
    args = p.parse_args()
    print(f"seed = {config.SEED}")

    t = time.time()
    variants = build_all()
    plot_stage2(variants)
    print(f"Етап 2 готовий ({time.time() - t:.0f} с)")
    t = time.time()
    df, variants, a, b, c = stage3.run()
    plot_all(df, variants, a, b, c)
    print(f"Етап 3 готовий ({time.time() - t:.0f} с): results/tables/stage3_*.csv, results/figures/stage3_*.png")
    t = time.time()
    datasets, center, res, summ, val = stage4.run(validate=not args.no_validate, workers=args.workers)
    plot_stage4.plot_all(datasets, res, summ)
    print(f"Етап 4 готовий ({time.time() - t:.0f} с): results/tables/stage4_*.csv, results/figures/stage4_*.png")
    if not args.skip_stage5:
        t = time.time()
        stage5.run_stage5(workers=args.workers, resume=args.resume, validate_de=not args.no_validate)
        print(f"Етап 5 готовий ({(time.time() - t) / 60:.0f} хв): results/tables/stage5_*.csv, "
              "results/figures/stage5_*.png")


if __name__ == "__main__":
    main()
