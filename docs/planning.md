# Material-aware planning with HFF

`src/cutting_benchmark/planning/` extends the identical-sheet benchmark
toward the production-planning brief. It is a research prototype on
synthetic data, not a production scheduler.

## What is modelled

| Brief item | How it is modelled |
|---|---|
| Material grade / thickness matching | Hard constraint: parts only go on stock of the same `(grade, thickness)`. |
| Heat traceability | Stock items carry a `heat_id`; for orders with `requires_cert`, every extra heat an order is cut from counts as one `heat_mixes`. |
| Offcut inventory and reuse | Stock includes offcuts of varied sizes at a lower price. Each cut sheet's largest guillotine strip that meets `Machine.min_offcut` is recorded as a reusable remnant and excluded from scrap. |
| Kerf, clearance, edge margins | Parts are inflated by `kerf`; stock is shrunk by `edge_margin` on all sides. |
| Cutting sequence / scheduling | One machine: sheet setup time, cut time from part perimeter and a thickness-dependent speed, a changeover whenever material changes. Parts complete when their sheet finishes. |
| Due dates | Per-order due times and priorities; lateness in hours. |
| Cost-based planning | Material cost = area of stock consumed x price per m2. |

Still not modelled: irregular nesting, sheet defects, grain direction,
multiple machines, toolpaths, and integration with a real ERP.

## Objectives (all minimised)

`unplaced_parts`, `full_sheets`, `material_cost`, `scrap_m2`,
`offcuts_left_unused`, `changeovers`, `heat_mixes`, `makespan_h`, plus
lateness in one of two modes:

- `aggregate` (default): `weighted_tardiness_h` and `late_orders`,
  for 10 objectives.
- `per_order`: one `late_h[ORDER]` objective per customer order, so
  the objective count grows with the order book (38 objectives for 30
  orders).

## Search

A genome holds priorities rather than coordinates: part order, a key
per stock item (which offcut, sheet or heat to open first), a material
group order and a batch-or-due-date sequencing switch. `decode` builds
the plan using Rectpack (MaxRectsBssf, bin first fit, no sorting) for
each material, and `validate_plan` independently re-checks overlap,
kerf, margins, orientation, material and single use. It uses the
repository's shared rectangle validator.

`optimise_plan` runs a (mu + lambda) loop. The combined population's
objective matrix is min-max normalised per column and scored by
HFF-TrueNorth angle, as in the HFF GECCO 2026 paper. Survival sorts
lexicographically by `tiers` first (default
`("unplaced_parts", "full_sheets")`), then by angle. The greedy rule
is seeded into the first population, so the returned plan is never
worse than it on the tier objectives.

## Baseline

`greedy_genome`: earliest due date then largest part first; offcuts
before full sheets, heat by heat; material groups cut contiguously by
earliest due date.

## Pilot results

`python scripts/run_planning_benchmark.py` (10 and 30 orders, seeds
0-4, population 40, 60 generations, about 40 s in total). All 20 plans
passed validation. HFF vs greedy, counted per instance:

| Objective | Better | Equal | Worse | Mean greedy | Mean HFF |
|---|---:|---:|---:|---:|---:|
| full_sheets | 8 | 2 | 0 | 11.5 | 10.4 |
| material_cost | 10 | 0 | 0 | 4899 | 4460 |
| scrap_m2 | 9 | 0 | 1 | 8.01 | 6.46 |
| offcuts_left_unused | 4 | 3 | 3 | 5.2 | 5.1 |
| changeovers | 0 | 10 | 0 | 2.0 | 2.0 |
| heat_mixes | 4 | 2 | 4 | 5.3 | 6.6 |
| makespan_h | 6 | 2 | 2 | 4.55 | 4.41 |
| weighted_tardiness_h | 7 | 0 | 3 | 87.5 | 70.3 |
| late_orders | 5 | 1 | 4 | 7.3 | 6.6 |

Caveats:

- These results come from one run per instance on synthetic data.
- A single scalar ranking trades objectives against each other. The
  chosen plan can be worse than greedy on some objectives, and heat
  mixing is the weakest. If traceability is mandatory, add
  `"heat_mixes"` to `tiers`.
- Objective count acts as implicit weighting. In `per_order` mode,
  lateness outnumbers the material objectives and the search trades
  sheets for punctuality unless `full_sheets` is a tier.
- HFF normalisation is population-relative. Report the raw objective
  vector, not the angle.

## Method comparison: does the ranking rule matter?

`python scripts/make_planning_figures.py` (about 5 minutes) plans the same
10 instances with four methods. Each uses the same decoder, operators,
budget (population 40, 60 generations), seed and hard tiers; only the
ranking rule differs. The notebook `notebooks/06_hff_planning.ipynb`
walks through every figure in `docs/figures/planning/`.

Normalised regret is 0 for the best value any method reached on an
instance and 1 for the worst. The table shows average / worst-case
regret; lower is better.

| Method | 10 objectives | 18–38 objectives (lateness per order) |
|---|---|---|
| greedy rule | 0.55 / 1.00 | 0.56 / 1.00 |
| single-objective (cost) | 0.48 / 1.00 | 0.48 / 1.00 |
| weighted sum (equal weights) | **0.17** / 0.91 | 0.25 / 0.94 |
| HFF-TrueNorth | 0.25 / **0.83** | **0.23 / 0.80** |

- **Multi-objective vs single-objective:** multi-objective ranking clearly
  beats single-objective ranking in both settings.
- **HFF vs weighted sum:** HFF has the lowest worst-case regret in both
  settings. Its average-regret advantage over weighted sum appears only
  in the many-objective setting.
- **Evidence:** 10 synthetic instances with one seed per method, and no
  significance testing.

## A day with changing orders (rolling re-planning)

`cutting_benchmark.planning.rolling` re-plans hourly through a simulated
shift:

- **Orders arrive** through the morning: 6 at the start, then about 10
  every hour.
- **Sheets already started are committed.**
- **The rest is re-planned** from the current time, warm-starting from the
  previous search population.

With per-order lateness, the number of objectives rises from 14 to about
40 and falls back to about 15. To reproduce:

```bash
python scripts/run_shift_experiment.py   # 4 shifts, ~4 min on 4 cores
python scripts/make_shift_figures.py     # figures 09-12 in docs/figures/planning/
```

**Calibration.** Batches of random plans were scored at every re-plan; a
score that means the same at every m stays flat. The table shows
best-of-40 random plans across the day, with the ideal given in each
column.

| Score | Range through the day | Std | Ideal |
|---|---|---|---|
| ln p, Beta-CDF null | −6 to −33 | 7.5 | −3.7 |
| ln p, TrueNorth null | −1.5 to −14 | 3.1 | −3.7 |
| reference z (empirical null) | −1.4 to −2.5 | 0.36 | −2.25 |

**Stopping policies.** Each target was fixed at the first re-plan and used
all day. Means over 4 shifts:

| Policy | Plans evaluated | Weighted tardiness (h) | Late orders | Material cost |
|---|---|---|---|---|
| full budget (60 generations) | 22,320 | 308 | 20.2 | 13,083 |
| target: reference z | 7,420 | 310 | 23.8 | 13,032 |
| target: TrueNorth p | 2,740 | 352 | 20.0 | 12,837 |
| target: Beta-CDF p | 2,380 | 352 | 20.5 | 12,839 |
| target: raw angle | 18,140 | 342 | 22.2 | 12,916 |
| greedy re-plan | 9 | 363 | 33.0 | 13,609 |

- **Raw angle:** its target becomes unreachable as m grows, so the search
  runs nearly the full budget.
- **Beta-CDF and TrueNorth:** their targets are met trivially at high m
  and stop too early, costing about 14% more tardiness.
- **Reference z:** search effort adapts, using a third of the compute for
  similar tardiness and cost, though with more late orders.
- **HFF vs greedy re-planning:** every HFF policy beats greedy
  re-planning.

Constant objectives are dropped before scoring (rankings are unchanged).
The evidence is 4 simulated shifts, so treat this as directional.
