"""Controlled comparisons: HFF vs other ways of ranking the same plans.

Every method shares the same decoder, operators, population size,
generations, seed and hard-constraint tiers. Only the scalariser that
turns a plan's objective vector into a rank changes, so differences are
attributable to the ranking alone.
"""

import time

import numpy as np
import pandas as pd

from cutting_benchmark.planning.decoder import (
    GLOBAL_OBJECTIVES,
    decode,
    greedy_genome,
)
from cutting_benchmark.planning.hff_optimizer import optimise_plan

# name -> scalariser (None = greedy rule, no search)
METHODS = {
    "greedy rule": None,
    "single-objective (cost)": "single:material_cost",
    "weighted sum": "weighted_sum",
    "HFF-TrueNorth": "hff",
}

# Objectives every method is judged on (independent of lateness mode).
JUDGED = [o for o in GLOBAL_OBJECTIVES if o != "unplaced_parts"] + [
    "weighted_tardiness_h",
    "late_orders",
]


def run_comparison(
    problems,
    methods=None,
    lateness="aggregate",
    population_size=40,
    generations=60,
    seed=0,
    keep_population=False,
    progress=True,
):
    """Plan every problem with every method.

    Returns
    -------
    (pandas.DataFrame, dict)
        One row per (problem, method) with all judged objectives,
        n_objectives the search ranked on, runtime and validity; and a
        dict {(problem_id, method): optimiser result or greedy plan dict}
        for plotting.
    """
    from cutting_benchmark.planning.decoder import validate_plan

    methods = METHODS if methods is None else methods
    rows, results = [], {}
    for problem in problems:
        for name, scalarizer in methods.items():
            start = time.perf_counter()
            if scalarizer is None:
                plan = decode(problem, greedy_genome(problem))
                result = {"plan": plan, "objectives": plan["objectives"], "history": []}
                n_obj = ""
            else:
                result = optimise_plan(
                    problem,
                    population_size=population_size,
                    generations=generations,
                    seed=seed,
                    lateness=lateness,
                    scalarizer=scalarizer,
                    keep_population=keep_population,
                )
                plan = result["plan"]
                n_obj = len(result["objective_names"])
            results[(problem.problem_id, name)] = result
            rows.append(
                {
                    "problem_id": problem.problem_id,
                    "n_orders": len(problem.order_ids),
                    "lateness_mode": lateness,
                    "method": name,
                    "n_objectives": n_obj,
                    "runtime_seconds": time.perf_counter() - start,
                    "plan_valid": validate_plan(problem, plan)["layout_valid"],
                    **{k: plan["objectives"][k] for k in JUDGED},
                }
            )
        if progress:
            print(f"{lateness:9s} {problem.problem_id}: done", flush=True)
    return pd.DataFrame(rows), results


def normalised_regret(df, objectives=JUDGED):
    """Per-instance min-max regret for each objective, in [0, 1].

    0 = best value any method reached on that instance, 1 = worst.
    Adds mean_regret (average over objectives) and worst_regret (the
    largest single-objective regret: how badly the plan sacrifices its
    weakest objective).
    """
    out = df.copy()
    for obj in objectives:
        grouped = df.groupby("problem_id")[obj]
        lo, hi = grouped.transform("min"), grouped.transform("max")
        span = (hi - lo).replace(0, np.nan)
        out[f"regret_{obj}"] = ((df[obj] - lo) / span).fillna(0.0)
    cols = [f"regret_{o}" for o in objectives]
    out["mean_regret"] = out[cols].mean(axis=1)
    out["worst_regret"] = out[cols].max(axis=1)
    return out
