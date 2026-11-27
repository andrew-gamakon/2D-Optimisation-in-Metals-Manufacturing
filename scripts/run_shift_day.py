"""Simulate one shift with orders arriving hourly and save every sheet cut.

Writes a JSON record used by the notebook's day timeline and sheet-by-sheet
figures.

Example:
    python scripts/run_shift_day.py --seed 0
"""

import argparse
import json
from pathlib import Path

from cutting_benchmark.planning.rolling import day_record, simulate_shift
from cutting_benchmark.planning.shift_experiment import CHECKPOINTS, scenario


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    out = args.output or Path(f"results/planning/shift_day_seed{args.seed}.json")

    full, release = scenario(args.seed)
    result = simulate_shift(full, release, checkpoints=CHECKPOINTS,
                            max_generations=args.generations, seed=args.seed)
    record = day_record(full, release, result, CHECKPOINTS)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"{len(record['sheets'])} sheets, outcome {record['outcome']} -> {out}")


if __name__ == "__main__":
    main()
