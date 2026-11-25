"""Compare the greedy planning rule with HFF-ranked plan search.

Generates (or loads) material-aware planning instances, plans each one
with the greedy baseline and with the HFF-TrueNorth optimiser, checks
every plan with the independent validator and writes one CSV row per
(instance, method, repeat). Prints how often the HFF plan is better,
equal or worse than the baseline on each objective.

Example:
    python scripts/run_planning_benchmark.py --orders 10 30 --seeds 0 1 2
"""

import argparse
import csv
from pathlib import Path
import time

from cutting_benchmark.planning import (
    decode,
    greedy_genome,
    load_problems,
    make_planning_problem,
    save_problems,
    validate_plan,
)
from cutting_benchmark.planning.decoder import GLOBAL_OBJECTIVES
from cutting_benchmark.planning.hff_optimizer import optimise_plan

REPORTED = list(GLOBAL_OBJECTIVES) + ["weighted_tardiness_h", "late_orders"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--orders", type=int, nargs="+", default=[10, 30])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--problems", type=Path, help="Load instances from JSON instead of generating")
    ap.add_argument("--save-problems", type=Path, default=Path("data/synthetic/planning_v1.json"))
    ap.add_argument("--population", type=int, default=40)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--lateness", choices=["aggregate", "per_order"], default="aggregate")
    ap.add_argument("--tiers", nargs="*", default=["unplaced_parts", "full_sheets"])
    ap.add_argument("--output", type=Path, default=Path("results/planning/planning_results.csv"))
    args = ap.parse_args()

    if args.problems:
        problems = load_problems(args.problems)
    else:
        problems = [make_planning_problem(s, n) for n in args.orders for s in args.seeds]
        if not args.save_problems.exists():
            save_problems(problems, args.save_problems)

    rows = []
    for problem in problems:
        start = time.perf_counter()
        base = decode(problem, greedy_genome(problem))
        base_rt = time.perf_counter() - start
        rows.append(_row(problem, "greedy", 0, base, base_rt, None))

        for repeat in range(args.repeats):
            result = optimise_plan(
                problem,
                population_size=args.population,
                generations=args.generations,
                seed=repeat,
                lateness=args.lateness,
                tiers=tuple(args.tiers),
            )
            rows.append(
                _row(problem, "hff_truenorth", repeat, result["plan"], result["runtime_seconds"], result)
            )
        print(f"{problem.problem_id}: done", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {args.output}")

    invalid = [r for r in rows if not r["plan_valid"]]
    if invalid:
        print(f"WARNING: {len(invalid)} plans failed validation")

    _print_summary(rows)


def _row(problem, method, repeat, plan, runtime, result):
    validation = validate_plan(problem, plan)
    return {
        "problem_id": problem.problem_id,
        "n_orders": len(problem.order_ids),
        "n_parts": len(problem.parts),
        "method": method,
        "repeat": repeat,
        "n_objectives": len(result["objective_names"]) if result else "",
        "evaluations": result["evaluations"] if result else 1,
        "runtime_seconds": runtime,
        "plan_valid": validation["layout_valid"],
        **{k: plan["objectives"][k] for k in REPORTED},
    }


def _print_summary(rows):
    base = {r["problem_id"]: r for r in rows if r["method"] == "greedy"}
    hff = [r for r in rows if r["method"] == "hff_truenorth"]
    print(f"\nHFF-TrueNorth vs greedy baseline over {len(hff)} runs (lower is better)")
    print(f"{'objective':24s} {'better':>7s} {'equal':>7s} {'worse':>7s} {'mean base':>10s} {'mean hff':>10s}")
    for k in REPORTED:
        diffs = [r[k] - base[r["problem_id"]][k] for r in hff]
        better = sum(d < -1e-9 for d in diffs)
        worse = sum(d > 1e-9 for d in diffs)
        mean_b = sum(base[r["problem_id"]][k] for r in hff) / len(hff)
        mean_h = sum(r[k] for r in hff) / len(hff)
        print(f"{k:24s} {better:7d} {len(diffs) - better - worse:7d} {worse:7d} {mean_b:10.2f} {mean_h:10.2f}")


if __name__ == "__main__":
    main()
