"""Run the controlled HFF comparison and write every planning figure.

Same instances, search budget and seed for every method; only the
ranking rule changes. Runs both objective settings: aggregate lateness
(10 objectives) and per-order lateness (one objective per customer
order, 18-38 objectives).

Example:
    python scripts/make_planning_figures.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from cutting_benchmark.planning import make_planning_problem  # noqa: E402
from cutting_benchmark.planning.experiments import normalised_regret, run_comparison  # noqa: E402
from cutting_benchmark.planning import visualization as viz  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--orders", type=int, nargs="+", default=[10, 30])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--population", type=int, default=40)
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--figures", type=Path, default=Path("docs/figures/planning"))
    ap.add_argument("--results", type=Path, default=Path("results/planning"))
    args = ap.parse_args()

    problems = [make_planning_problem(s, n) for n in args.orders for s in args.seeds]
    frames, regrets, all_results = [], {}, {}
    for mode, label in [("aggregate", "10 objectives\n(lateness aggregated)"),
                        ("per_order", "18–38 objectives\n(lateness per order)")]:
        df, results = run_comparison(problems, lateness=mode, population_size=args.population,
                                     generations=args.generations, keep_population=True)
        frames.append(df)
        regrets[label] = normalised_regret(df)
        all_results[mode] = results

    args.results.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(args.results / "method_comparison.csv", index=False)
    pd.concat([r.assign(setting=k.replace("\n", " ")) for k, r in regrets.items()]).to_csv(
        args.results / "method_comparison_regret.csv", index=False)

    f = args.figures
    viz.plot_hff_geometry(f / "01_hff_geometry.png")
    viz.plot_regret_by_mode(regrets, f / "02_regret_by_setting.png")
    per_order_label = list(regrets)[1]
    viz.plot_regret_heatmap(regrets[per_order_label],
                            "Mean regret per objective — many-objective setting (per-order lateness)",
                            f / "03_regret_heatmap_per_order.png")
    viz.plot_regret_heatmap(regrets[list(regrets)[0]],
                            "Mean regret per objective — 10-objective setting",
                            f / "03b_regret_heatmap_aggregate.png")

    showcase = next(p for p in problems if len(p.order_ids) == max(args.orders))
    res = all_results["per_order"]
    per_method = {m: res[(showcase.problem_id, m)] for m in viz.METHOD_COLORS}
    df_show = frames[1][frames[1].problem_id == showcase.problem_id]
    viz.plot_objective_profile(df_show, f / "04_objective_profile.png")
    viz.plot_tradeoff(per_method["HFF-TrueNorth"],
                      {m: r["objectives"] for m, r in per_method.items()},
                      path=f / "05_tradeoff_population.png")
    viz.plot_convergence({m: r for m, r in per_method.items() if r.get("history")},
                         baseline=per_method["greedy rule"]["objectives"],
                         path=f / "06_convergence.png")
    plans = {m: r["plan"] for m, r in per_method.items()}
    viz.plot_schedule(showcase, plans, f / "07_schedule.png")
    viz.plot_layouts(showcase, {m: plans[m] for m in ["greedy rule", "HFF-TrueNorth"]},
                     path=f / "08_layouts.png")

    invalid = int((~pd.concat(frames)["plan_valid"]).sum())
    print(f"\nFigures in {f}; invalid plans: {invalid}")
    for label, r in regrets.items():
        print(label.replace("\n", " "))
        print(r.groupby("method")[["mean_regret", "worst_regret"]].mean().round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
