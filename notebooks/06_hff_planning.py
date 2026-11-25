# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Many-objective sheet planning with HFF
#
# The original benchmark asks one question: **how few sheets?** A real metals
# shop plans against many goals at once:
#
# - **Materials and stock:** grade and thickness matching, offcut reuse,
#   scrap and material cost.
# - **Traceability:** heat (mill batch) traceability for certified orders.
# - **Machine schedule:** changeovers, makespan, and lateness for every
#   customer order.
#
# This notebook compares four ways of choosing a plan. All use the **same**
# decoder, operators, search budget and random seed. Only the rule that
# turns a plan's objective vector into a rank changes:
#
# | Method | How it ranks plans |
# |---|---|
# | greedy rule | No search: due date first, offcuts first, batch by material |
# | single-objective (cost) | Material cost only |
# | weighted sum | Equal-weight sum of min-max normalised objectives |
# | **HFF-TrueNorth** | Angle to the ideal point on the hypersphere (GECCO '26) |
#
# Hard constraints rank first for every method: all parts placed, then
# fewest full sheets. The scalariser only orders plans that tie on those.
#
# **Regret** is used throughout. For each instance and objective, 0 is the
# best value any method reached and 1 is the worst.

# %%
from pathlib import Path

import pandas as pd
from IPython.display import display

from cutting_benchmark.planning import make_planning_problem, validate_plan
from cutting_benchmark.planning import visualization as viz
from cutting_benchmark.planning.experiments import JUDGED, normalised_regret, run_comparison

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RESULTS = ROOT / "results" / "planning"

# True = rerun the full 10-instance x 2-setting x 4-method experiment (~5 min).
# False = load the saved results written by scripts/make_planning_figures.py.
RUN_FULL = False

# %% [markdown]
# ## 1. How HFF-TrueNorth scores a plan
#
# Each objective is min-max normalised across the current population, so the
# ideal plan (every objective at its population best) sits at the origin.
# TrueNorth turns each plan into one number, its angle θ to that ideal. A
# lower θ is better. The calculation costs O(MN) however many objectives
# there are, and no weights are needed.

# %%
viz.plot_hff_geometry();

# %% [markdown]
# ## 2. The headline: does a multi-objective ranking beat single-objective, and when does HFF win?
#
# The comparison runs in two settings:
#
# - **10 objectives:** lateness is summarised as weighted tardiness plus
#   the number of late orders.
# - **18–38 objectives:** every customer order's lateness is its own
#   objective, so the objective count grows with the order book. This is
#   the many-objective case HFF was designed for.

# %%
if RUN_FULL:
    problems = [make_planning_problem(s, n) for n in (10, 30) for s in range(5)]
    frames = {}
    for mode in ("aggregate", "per_order"):
        frames[mode], _ = run_comparison(problems, lateness=mode)
    comparison = pd.concat(frames.values())
    comparison.to_csv(RESULTS / "method_comparison.csv", index=False)
else:
    comparison = pd.read_csv(RESULTS / "method_comparison.csv")

print(f"{len(comparison)} plans, all valid: {comparison['plan_valid'].all()}")
regrets = {
    "10 objectives\n(lateness aggregated)":
        normalised_regret(comparison[comparison.lateness_mode == "aggregate"]),
    "18–38 objectives\n(lateness per order)":
        normalised_regret(comparison[comparison.lateness_mode == "per_order"]),
}
viz.plot_regret_by_mode(regrets);

# %% [markdown]
# **Reading it:**
#
# - **Multi-objective vs single-objective.** Both multi-objective rankings
#   are far closer to the best on every objective than the greedy rule or
#   cost-only search. Optimising cost alone gets the cheapest plans, but its
#   weakest objective always ends at the worst value seen (worst-case regret
#   1.00).
# - **HFF vs weighted sum, 10 objectives.** Weighted sum has the lower
#   *average* regret. HFF has the lower *worst-case* regret: it sacrifices
#   its weakest objective less.
# - **HFF vs weighted sum, 18–38 objectives.** HFF wins on both average
#   and worst-case regret. As objectives multiply, equal weights spread thin
#   across many columns, while HFF's angle still rewards plans that are near
#   the ideal on *all* of them at once. This is the effect the GECCO paper
#   reports.
#
# The caveat is that this is 10 synthetic instances with one search seed per
# method. Treat it as a directional result, not proof.

# %%
summary = pd.concat(
    {k.replace("\n", " "): r.groupby("method")[["mean_regret", "worst_regret"]].mean()
     for k, r in regrets.items()}
).round(3)
summary

# %% [markdown]
# ### Where each method gives ground (many-objective setting)

# %%
viz.plot_regret_heatmap(
    regrets["18–38 objectives\n(lateness per order)"],
    "Mean regret per objective — per-order lateness (18–38 objectives)",
);

# %% [markdown]
# Cost-only search wins on material and loses on everything to do with
# time and traceability. Weighted sum and HFF share the material gains. HFF
# then pulls further ahead on lateness: weighted tardiness 0.11 vs 0.25 and
# late orders 0.06 vs 0.15. Heat mixing remains the hardest objective for
# every search method. If traceability is mandatory, make it a hard tier:
# `tiers=("unplaced_parts", "full_sheets", "heat_mixes")`.

# %%
viz.plot_regret_heatmap(
    regrets["10 objectives\n(lateness aggregated)"],
    "Mean regret per objective — 10 objectives",
);

# %% [markdown]
# ## 3. One order book up close
#
# This section reruns one 30-order instance live in the many-objective
# setting (about 30 s) to look inside the plans.

# %%
problem = make_planning_problem(seed=0, n_orders=30)
df_one, res_one = run_comparison([problem], lateness="per_order", keep_population=True)
per_method = {m: res_one[(problem.problem_id, m)] for m in viz.METHOD_COLORS}
plans = {m: r["plan"] for m, r in per_method.items()}
print(f"{len(problem.parts)} parts, {len(problem.order_ids)} orders, "
      f"{len(per_method['HFF-TrueNorth']['objective_names'])} objectives ranked by HFF")
df_one.set_index("method")[JUDGED + ["runtime_seconds", "plan_valid"]].T.round(2)

# %%
viz.plot_objective_profile(df_one);

# %% [markdown]
# ### The trade-off HFF navigates
#
# These are HFF's final 40 plans on two of the objectives, each coloured by
# its HFF angle. The angle accounts for all the objectives at once, so the
# darkest points are not simply the bottom-left of this 2-D slice. The
# diamonds mark the plan each method chose.

# %%
viz.plot_tradeoff(per_method["HFF-TrueNorth"], {m: r["objectives"] for m, r in per_method.items()});

# %% [markdown]
# ### Search progress
#
# The chart shows the top-ranked plan in each generation. The lines are
# jagged because ranking is population-relative: when the population moves,
# the normalisation moves with it, and a different plan can become "closest
# to ideal".

# %%
viz.plot_convergence(
    {m: r for m, r in per_method.items() if r["history"]},
    baseline=per_method["greedy rule"]["objectives"],
);

# %% [markdown]
# ### What the machine actually does
#
# Cost-only search scatters single sheets across materials, which costs a
# changeover each time and makes orders late. The multi-objective plans
# batch by material and finish earlier.

# %%
viz.plot_schedule(problem, plans);

# %% [markdown]
# ### The cutting layouts
#
# Kerf and edge margins are respected, and every layout here passed the
# independent validator. The first row shows the start of the cutting order;
# the second, later in the shift, is where lateness appears.

# %%
compare = {m: plans[m] for m in ["greedy rule", "HFF-TrueNorth"]}
viz.plot_layouts(problem, compare, max_sheets=6, first_sheet=0);

# %%
viz.plot_layouts(problem, compare, max_sheets=6, first_sheet=12);

# %%
assert all(validate_plan(problem, p)["layout_valid"] for p in plans.values())
print("All plans valid: no overlaps, kerf and margins kept, material matched.")

# %% [markdown]
# ## 4. Takeaways
#
# 1. **Multi-objective planning beats single-objective planning.** Planning
#    on cost alone saves a little material and gives up a lot of on-time
#    delivery, makespan and changeovers.
# 2. **HFF's edge grows with the objective count.** With 10 objectives a
#    tuned weighted sum is competitive on average. With one objective per
#    order (18–38), HFF wins on both average and worst-case regret, without
#    choosing any weights.
# 3. **HFF consistently protects the weakest objective.** It has the lowest
#    worst-case regret in both settings. That matters for automated
#    planning, where no human reviews each plan.
# 4. **Keep business rules outside the angle.** Hard rules (all parts
#    placed, sheet count, optionally traceability) go in `tiers`, and HFF
#    ranks what remains.
#
# The data is synthetic, with one search seed per method; the next step is
# real orders and repeated seeds.
