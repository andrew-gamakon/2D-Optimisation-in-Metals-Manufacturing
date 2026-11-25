# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Many-objective plan search ranked by HFF-TrueNorth
#
# A (mu + lambda) evolutionary loop over planning genomes. Survival follows
# the HFF paper: the combined parent + offspring objective matrix is min-max
# normalised per column across that population, and every plan is scored by
# its angular distance to the TrueNorth pole (all objectives at their
# population best). That gives one scalar per plan at O(MN) cost, however
# many objectives the order book produces.
#
# **Hard constraints stay out of the angle.** Survival sorts first by the
# `tiers` objectives (lexicographically), then by the HFF angle. The default
# tiers are `unplaced_parts` then `full_sheets`, so a plan never buys an
# extra sheet to improve the schedule.
#
# **Objective count acts as implicit weighting.** With `lateness="per_order"`
# each customer order is its own objective, so on a 30-order book lateness
# outnumbers the material objectives roughly 4:1 and dominates the angle.
# `lateness="aggregate"` (the default) keeps the set balanced.
#
# This file is both an importable module (`cutting_benchmark.planning.hff_optimizer`)
# and a jupytext notebook. The worked, visual walkthrough is
# `notebooks/06_hff_planning.py`.

# %%
"""Many-objective plan search ranked by HFF-TrueNorth (see markdown above)."""

import random
import time

import numpy as np

from cutting_benchmark.planning.decoder import (
    Genome,
    decode,
    greedy_genome,
    objective_names,
)


# %% [markdown]
# ## HFF-TrueNorth scoring
#
# `hff` normalises each objective column to [0, 1] across the population,
# then returns each plan's angle to the TrueNorth pole. A lower angle is better.

# %%
def _hff():
    try:
        import hff
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "The planning optimiser needs the `hff` package "
            "(Hyperspherical Fitness Functions). Install it from the hff "
            "repository with `maturin develop --release` or its built wheel."
        ) from exc
    return hff


def hff_truenorth(F):
    """HFF-TrueNorth angle per row of a minimisation objective matrix."""
    F = np.asarray(F, dtype=float)
    return np.asarray(
        _hff().calculate_fitness_hf1_enhanced(
            F, normalize=True, north_pole_method="truenorth"
        )
    )


# %% [markdown]
# ## Variation operators
#
# A genome holds priorities, not coordinates: part order, a key per stock
# item, a material-group order and a batch-or-due-date switch. Permutations
# use order crossover (OX) and swap/insert mutation. Stock keys use uniform
# crossover and Gaussian mutation.

# %%
def _random_genome(problem, rng):
    part_order = list(range(len(problem.parts)))
    rng.shuffle(part_order)
    group_order = list(range(len(problem.materials)))
    rng.shuffle(group_order)
    return Genome(
        part_order,
        [rng.random() for _ in problem.stock],
        group_order,
        rng.random() < 0.5,
    )


def _order_crossover(a, b, rng):
    n = len(a)
    if n < 2:
        return list(a)
    i, j = sorted(rng.sample(range(n), 2))
    middle = a[i:j]
    taken = set(middle)
    rest = [g for g in b if g not in taken]
    return rest[:i] + middle + rest[i:]


def _crossover(a, b, rng):
    return Genome(
        _order_crossover(a.part_order, b.part_order, rng),
        [x if rng.random() < 0.5 else y for x, y in zip(a.stock_keys, b.stock_keys)],
        _order_crossover(a.group_order, b.group_order, rng),
        a.batch if rng.random() < 0.5 else b.batch,
    )


def _mutate(g, rng, rate):
    n = len(g.part_order)
    for _ in range(max(1, int(rate * n))):
        if n < 2:
            break
        i, j = rng.sample(range(n), 2)
        if rng.random() < 0.5:
            g.part_order[i], g.part_order[j] = g.part_order[j], g.part_order[i]
        else:
            g.part_order.insert(j, g.part_order.pop(i))
    for k in range(len(g.stock_keys)):
        if rng.random() < rate:
            g.stock_keys[k] = min(1.0, max(0.0, g.stock_keys[k] + rng.gauss(0, 0.25)))
    if len(g.group_order) > 1 and rng.random() < rate:
        i, j = rng.sample(range(len(g.group_order)), 2)
        g.group_order[i], g.group_order[j] = g.group_order[j], g.group_order[i]
    if rng.random() < 0.05:
        g.batch = not g.batch
    return g


# %% [markdown]
# ## Ranking: tiers first, then the HFF angle

# %%
def scalarise(F, scalarizer="hff"):
    """One score per row of a minimisation matrix (lower is better).

    "hff": HFF-TrueNorth angle. "weighted_sum": equal-weight sum of
    min-max normalised columns (the classic baseline). "single:<k>":
    column k only, i.e. a single-objective optimiser.
    """
    F = np.asarray(F, dtype=float)
    if scalarizer == "hff":
        return hff_truenorth(F)
    if scalarizer == "weighted_sum":
        lo, hi = F.min(axis=0), F.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        return ((F - lo) / span).sum(axis=1)
    if isinstance(scalarizer, int):
        return F[:, scalarizer]
    raise ValueError(f"Unknown scalarizer {scalarizer!r}")


def rank_population(
    objective_rows,
    names,
    tiers=("unplaced_parts", "full_sheets"),
    scalarizer="hff",
):
    """Return (order, score): indices best-first and each row's score.

    scalarizer may also be "single:<objective name>".
    """
    F = np.array([[row[n] for n in names] for row in objective_rows], dtype=float)
    if isinstance(scalarizer, str) and scalarizer.startswith("single:"):
        scalarizer = names.index(scalarizer.split(":", 1)[1])
    theta = scalarise(F, scalarizer)
    tier_cols = [names.index(t) for t in tiers if t in names]
    order = sorted(
        range(len(objective_rows)),
        key=lambda i: tuple(F[i, c] for c in tier_cols) + (theta[i],),
    )
    return order, theta


# %% [markdown]
# ## The (mu + lambda) loop
#
# The greedy baseline is seeded into the first population. Because survival
# is elitist and tiers are lexicographic, the result can never be worse than
# the baseline on the tier objectives.

# %%
def optimise_plan(
    problem,
    population_size=40,
    generations=60,
    seed=0,
    lateness="aggregate",
    tiers=("unplaced_parts", "full_sheets"),
    mutation_rate=0.1,
    time_limit_s=None,
    seed_with_baseline=True,
    scalarizer="hff",
    keep_population=False,
):
    """Search for a production plan ranked by HFF-TrueNorth.

    Returns
    -------
    dict
        plan, genome and objectives of the top-ranked plan in the final
        population; objective_names; history (per-generation best
        objectives); generations_run; evaluations; runtime_seconds.

    Notes
    -----
    HFF normalisation is population-relative, so "top-ranked" means best
    relative to the final population, not against fixed weights. Report
    the raw objective vector alongside it, never the angle alone.

    scalarizer="weighted_sum" or "single:<objective>" swaps HFF for a
    comparison baseline with everything else identical.
    keep_population=True also returns the final population's objectives
    and scores (for trade-off plots).
    """
    rng = random.Random(seed)
    names = objective_names(problem, lateness)
    start = time.perf_counter()

    genomes = [_random_genome(problem, rng) for _ in range(population_size)]
    if seed_with_baseline:
        genomes[0] = greedy_genome(problem)
    plans = [decode(problem, g) for g in genomes]
    evaluations = len(plans)
    history = []

    generation = 0
    for generation in range(1, generations + 1):
        order, _ = rank_population([p["objectives"] for p in plans], names, tiers, scalarizer)
        position = {idx: r for r, idx in enumerate(order)}

        def pick():
            a, b = rng.sample(range(len(genomes)), 2)
            return genomes[a] if position[a] < position[b] else genomes[b]

        children = [
            _mutate(_crossover(pick(), pick(), rng), rng, mutation_rate)
            for _ in range(population_size)
        ]
        child_plans = [decode(problem, g) for g in children]
        evaluations += len(child_plans)

        pool_g = genomes + children
        pool_p = plans + child_plans
        order, _ = rank_population([p["objectives"] for p in pool_p], names, tiers, scalarizer)
        keep = order[:population_size]
        genomes = [pool_g[i] for i in keep]
        plans = [pool_p[i] for i in keep]
        history.append({"generation": generation, **plans[0]["objectives"]})

        if time_limit_s is not None and time.perf_counter() - start > time_limit_s:
            break

    order, theta = rank_population([p["objectives"] for p in plans], names, tiers, scalarizer)
    best = order[0]
    extra = {}
    if keep_population:
        extra = {
            "population_objectives": [p["objectives"] for p in plans],
            "population_scores": [float(t) for t in theta],
        }
    return {
        **extra,
        "scalarizer": scalarizer,
        "plan": plans[best],
        "genome": genomes[best],
        "objectives": plans[best]["objectives"],
        "theta": float(theta[best]),
        "objective_names": names,
        "history": history,
        "generations_run": generation,
        "evaluations": evaluations,
        "runtime_seconds": time.perf_counter() - start,
    }
