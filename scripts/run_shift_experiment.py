"""Run the 'day with changing orders' experiment and save its results.

Example:
    python scripts/run_shift_experiment.py --seeds 0 1 2 3
"""

import argparse
from pathlib import Path
import time

from cutting_benchmark.planning.shift_experiment import run_shift_experiment


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--calib-generation", type=int, default=20)
    ap.add_argument("--random-populations", type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--results", type=Path, default=Path("results/planning"))
    args = ap.parse_args()

    start = time.perf_counter()
    frames = run_shift_experiment(
        seeds=tuple(args.seeds), max_generations=args.generations,
        calib_generation=args.calib_generation, n_populations=args.random_populations,
        workers=args.workers)
    args.results.mkdir(parents=True, exist_ok=True)
    for name, df in zip(("checkpoints", "outcomes", "calibration", "targets"), frames):
        df.to_csv(args.results / f"shift_{name}.csv", index=False)
    print(f"done in {time.perf_counter() - start:.0f}s -> {args.results}/shift_*.csv")
    outcomes = frames[1]
    cols = ["evaluations", "material_cost", "full_sheets", "weighted_tardiness_h",
            "late_orders", "heat_mixes", "finish_h", "unplaced_parts"]
    print(outcomes.groupby("policy")[cols].mean().round(1).to_string())


if __name__ == "__main__":
    main()
