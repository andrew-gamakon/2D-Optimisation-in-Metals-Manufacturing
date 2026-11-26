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
# ## 1. How HFF works
#
# **Hyperspherical Fitness Functions** (HFF; Morgan, GECCO 2026; library at
# [github.com/Gamakon/HFF](https://github.com/Gamakon/HFF), a Rust core with
# Python and C bindings) solve a known problem in many-objective optimisation.
# With more than a few objectives, almost every solution becomes
# *non-dominated*: each is better than the others on *something*. Pareto
# ranking then stops separating good solutions from bad ones. The usual
# alternative, a weighted sum, needs someone to choose the weights, and those
# weights have to change whenever the objectives do.
#
# HFF replaces both with geometry. For a population of N plans scored on m
# objectives (all minimised):
#
# 1. **Normalise against the population.** Each objective is min-max scaled
#    to [0, 1] across the current population: 0 is the best value any plan
#    reached, 1 the worst. Scale differences disappear (pounds, hours,
#    counts), and the scale moves with the search. Objectives that are
#    constant across the population carry no information and are dropped.
# 2. **The ideal point is the origin.** A plan at x = (0, …, 0) would be
#    best on every objective at once.
# 3. **Lift onto a hypersphere (TrueNorth).** Each normalised vector x is
#    mapped to a point on the unit sphere in m + 1 dimensions, using an
#    extra "energy" coordinate e = 1 − ‖x‖²/m. The ideal plan maps to the
#    north pole (0, …, 0, 1).
# 4. **Score by angle.** A plan's fitness is its angle to the pole,
#    θ = arccos(1 − ‖x‖²/m), in [0°, 90°]. 0° is the ideal; lower is
#    better.
#
# θ grows with the *mean squared distance from the best value on every
# objective*. A plan can't buy a low angle by excelling at one objective
# and neglecting the others, which is why HFF protects the weakest
# objective. It needs **no weights**, gives a total ordering, costs **O(MN)**
# (one dot product per plan), and works unchanged whether m is 5 or 500.
#
# **Making scores comparable across m.** Within one population, the angle
# is all you need. Across *different* objective counts (orders arriving
# mid-shift, for example), a raw angle drifts. HFF can convert an angle
# into **ln P(Θ ≤ θ)**: how likely a *random* plan is to be at least this
# close to the ideal. The probability needs a null that matches the
# geometry:
#
# - The Beta-CDF I_{sin²θ}((m−1)/2, ½) fits uniformly spread directions.
#   That is right for the HIGD set metric, but it drifts with m on TrueNorth
#   angles.
# - The TrueNorth null, Φ((1 − cos θ − 1/3) / √(4/(45m))), comes from
#   1 − cos θ being the mean of m squared normalised objectives. It is
#   available as `hff.calculate_angle_significance(..., null="truenorth")`.
#
# Section 4 tests both on a simulated day of changing orders.
#
# The picture below shows the two-objective case: equal-angle contours are
# arcs around the ideal, and the chosen plan is the one closest to it.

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
# ## 4. A day with changing orders
#
# Real shops re-plan through the day. In this simulation:
#
# - **Orders arrive.** The shift starts with 6 orders, and about 10 more
#   arrive every hour for the first four hours.
# - **Work in progress is locked in.** At each hourly re-plan, sheets
#   already being cut are committed.
# - **The rest is re-planned warm.** Everything else is re-planned from the
#   current time, carrying the previous search population forward.
#
# Every open order is its own lateness objective, so **the number of
# objectives rises and falls through the day**. The question is whether a
# quality score means the same thing at m = 10 as at m = 40.
#
# The results come from `scripts/run_shift_experiment.py` (4 simulated
# shifts, about 4 minutes on 4 cores) and are loaded here.

# %%
shift_cp = pd.read_csv(RESULTS / "shift_checkpoints.csv")
shift_out = pd.read_csv(RESULTS / "shift_outcomes.csv")
shift_cal = pd.read_csv(RESULTS / "shift_calibration.csv")
viz.plot_shift_dimensions(shift_cp);

# %% [markdown]
# ### Which score survives a change in m?
#
# At every re-plan, batches of **random** plans were scored. None of them
# is genuinely better than another, so a score that means the same at every
# m should read the same all day. The dashed lines show where a calibrated
# score should sit: median p = ½ and best of 40 ≈ 1/41 (z: 0 and −2.25).
#
# - **Raw angle:** drifts with m.
# - **Beta-CDF null:** drifts badly. The best random plan looks about 20
#   nats (a factor of roughly 10⁸) more "significant" at the 4-hour peak
#   than at the start.
# - **TrueNorth null:** much better, but it still overstates quality while
#   the backlog builds. Lateness objectives are mostly zero and move
#   together (plans make the same orders late), which breaks its
#   independent-uniform assumption.
# - **Reference z (empirical null):** flat all day. At each re-plan, 40
#   random plans fix the scale, and a plan is scored by how many standard
#   deviations closer to the ideal it is than they are.

# %%
viz.plot_null_calibration(shift_cal);

# %%
(shift_cal[["uniform_sphere_best", "truenorth_best", "reference_z_best"]]
 .agg(["mean", "std", "min", "max"]).round(2))

# %% [markdown]
# ### Does it matter for decisions?
#
# Each policy fixes a "good enough" target once, from the first re-plan of
# the day, and stops every later re-plan when the top plan reaches it.
# They are compared with running the full budget every time and with
# re-planning by the greedy rule.

# %%
viz.plot_policy_generations(shift_cp);

# %%
viz.plot_policy_outcomes(shift_out);

# %%
shift_out.groupby("policy")[["evaluations", "weighted_tardiness_h", "late_orders",
                             "material_cost", "heat_mixes", "finish_h"]].mean().round(1)

# %% [markdown]
# **Reading it:**
#
# - **Raw angle:** the target becomes unreachable as m grows, so the search
#   runs almost the full budget all day.
# - **Beta-CDF and TrueNorth targets:** these are "reached" almost
#   immediately once m grows, because the scores inflate with m. Re-plans
#   stop after 3 generations, which saves about 90% of compute but costs
#   about 14% more weighted tardiness.
# - **Reference z:** search effort adapts. More generations go in while the
#   backlog builds and fewer afterwards. It used **a third of the compute**
#   for about the same weighted tardiness (310 h vs 308 h) and material
#   cost, though with more late orders (23.8 vs 20.2).
# - **HFF re-planning vs greedy re-planning:** every HFF policy beats the
#   greedy rule. The full-budget run has 15% less weighted tardiness, 13
#   fewer late orders and 4% lower material cost.
#
# These are 4 simulated shifts, so treat this as a direction, not proof. The
# general lesson holds, though: **when the number of objectives changes,
# judge plans against a null fitted to the current problem.** The
# closed-form TrueNorth null is a fast approximation and far better than the
# Beta-CDF, but on skewed, correlated objectives like lateness the
# empirical reference is what keeps a target meaningful all day.

# %% [markdown]
# ## 5. Takeaways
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
# 4. **HFF adapts mid-shift without reconfiguration.** Orders come and go,
#    objectives are added and dropped, and the search carries on warm. To
#    compare quality across those changes, score against a null fitted to
#    the current problem (the empirical reference), not a raw angle or the
#    Beta-CDF.
# 5. **Keep business rules outside the angle.** Hard rules (all parts
#    placed, sheet count, optionally traceability) go in `tiers`, and HFF
#    ranks what remains.
#
# The data is synthetic: one search seed per method in sections 2–3, and 4
# shifts in section 4. The next step is real orders and more seeds.
