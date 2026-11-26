"""A day with changing orders: does a quality score survive changes in m?

For each simulated shift (orders arriving every hour through the morning,
so the number of objectives rises and then falls):

1. Calibration. At every re-plan, score batches of *random* plans. No plan
   is genuinely better than another, so a well-calibrated score should
   read the same at every m. Compared: raw HFF angle, ln p under the
   uniform-sphere (Beta-CDF) null, ln p under the TrueNorth null, and the
   empirical reference z-score.

2. Stopping policies. A quality target is fixed once, from the first
   re-plan of the day, and used to stop every later re-plan. The question
   is whether the target still means the same thing as m changes, measured
   by compute spent and the realised end-of-day outcome, against running
   the full budget every time and against greedy re-planning.
"""

from concurrent.futures import ProcessPoolExecutor
import random

import numpy as np
import pandas as pd

from cutting_benchmark.planning.decoder import decode, objective_names
from cutting_benchmark.planning.hff_optimizer import (
    ReferenceFrame,
    _random_genome,
    informative_columns,
    objective_matrix,
    hff_truenorth,
)
from cutting_benchmark.planning.rolling import make_shift_scenario, simulate_shift

ARRIVALS = (0, 60, 120, 180, 240)
CHECKPOINTS = (0, 60, 120, 180, 240, 300, 360, 420, 480)
SCORES = ("angle", "uniform_sphere", "truenorth", "reference_z")
POLICIES = {
    "full budget": None,
    "target: raw angle": "angle",
    "target: Beta-CDF p": "uniform_sphere",
    "target: TrueNorth p": "truenorth",
    "target: reference z": "reference_z",
    "greedy re-plan": "greedy",
}


def scenario(seed):
    return make_shift_scenario(seed, n_orders=46, initial_orders=6, checkpoints=ARRIVALS)


def random_baseline(problem, n_populations=15, population_size=40, seed=0):
    """Scores of random plans for one re-plan's sub-problem.

    Returns median-over-populations of each population's median and best
    score, for every score type, plus m (all objectives) and m_informative.
    """
    import hff

    names = objective_names(problem, "per_order")
    rng = random.Random(seed)
    ref = ReferenceFrame(
        [decode(problem, _random_genome(problem, rng))["objectives"] for _ in range(40)], names)
    stats = {}
    m_inf = []
    for _ in range(n_populations):
        rows = [decode(problem, _random_genome(problem, rng))["objectives"]
                for _ in range(population_size)]
        F = objective_matrix(rows, names)
        keep = informative_columns(F)
        m = int(keep.sum())
        m_inf.append(m)
        theta = hff_truenorth(F[:, keep])
        per = {
            "angle": theta,
            "uniform_sphere": hff.calculate_angle_significance(theta, m, null="uniform_sphere"),
            "truenorth": hff.calculate_angle_significance(theta, m, null="truenorth"),
            "reference_z": ref.z(rows, names),
        }
        for k, v in per.items():
            stats.setdefault(f"{k}_median", []).append(float(np.median(v)))
            stats.setdefault(f"{k}_best", []).append(float(np.min(v)))
    out = {k: float(np.median(v)) for k, v in stats.items()}
    out.update(m=len(names), m_informative=float(np.median(m_inf)),
               open_orders=len(problem.order_ids), time_min=problem.start_min)
    return out


def _run_seed(args):
    seed, max_generations, calib_generation, n_populations, policies = args
    full, release = scenario(seed)
    checkpoint_rows, outcome_rows, calibration_rows = [], [], []

    def record(policy, result):
        for c in result["checkpoints"]:
            checkpoint_rows.append({
                "seed": seed, "policy": policy,
                **{k: v for k, v in c.items() if k not in ("history", "problem")}})
        outcome_rows.append({
            "seed": seed, "policy": policy,
            "evaluations": sum(c["evaluations"] for c in result["checkpoints"]),
            **result["outcome"]})

    base = simulate_shift(full, release, checkpoints=CHECKPOINTS,
                          max_generations=max_generations, seed=seed)
    record("full budget", base)

    # Targets: what the top plan reached at the first re-plan after
    # calib_generation generations. Fixed for the rest of the day.
    first = base["checkpoints"][0]["history"]
    targets = {s: first[min(calib_generation, len(first)) - 1][s] for s in SCORES}

    for c in base["checkpoints"]:
        calibration_rows.append({"seed": seed, **random_baseline(
            c["problem"], n_populations=n_populations, seed=seed)})

    for policy, score in policies.items():
        if score is None:
            continue
        if score == "greedy":
            result = simulate_shift(full, release, checkpoints=CHECKPOINTS, planner="greedy")
        else:
            result = simulate_shift(full, release, checkpoints=CHECKPOINTS,
                                    max_generations=max_generations, seed=seed,
                                    stop_rule=(score, targets[score]))
        record(policy, result)

    return checkpoint_rows, outcome_rows, calibration_rows, {"seed": seed, **targets}


def run_shift_experiment(seeds=(0, 1, 2, 3), max_generations=60, calib_generation=20,
                         n_populations=15, policies=POLICIES, workers=4):
    """Run every seed (in parallel) and return four DataFrames.

    checkpoints: one row per (seed, policy, re-plan): m, generations, evaluations.
    outcomes: one row per (seed, policy): realised end-of-day objectives and
        total evaluations.
    calibration: one row per (seed, re-plan): random-plan scores.
    targets: the per-seed thresholds fixed at the first re-plan.
    """
    jobs = [(s, max_generations, calib_generation, n_populations, policies) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_seed, jobs))
    else:
        results = [_run_seed(j) for j in jobs]
    cps, outs, cals, tgts = [], [], [], []
    for c, o, k, t in results:
        cps += c
        outs += o
        cals += k
        tgts.append(t)
    return (pd.DataFrame(cps), pd.DataFrame(outs), pd.DataFrame(cals), pd.DataFrame(tgts))
