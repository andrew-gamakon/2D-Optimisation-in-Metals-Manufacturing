import pytest

from cutting_benchmark.planning import (
    Machine,
    PlanningProblem,
    PlanPart,
    StockItem,
    decode,
    greedy_genome,
    load_problems,
    make_planning_problem,
    objective_names,
    save_problems,
    validate_plan,
)


def _tiny_problem():
    parts = (
        PlanPart("A", "O1", 1000, 500, "S275", 3.0, due_min=30, requires_cert=True),
        PlanPart("B", "O1", 1000, 500, "S275", 3.0, due_min=30, requires_cert=True),
        PlanPart("C", "O2", 400, 300, "304SS", 6.0, due_min=10),
    )
    stock = (
        StockItem("S1", 2500, 1250, "S275", 3.0, "H1", 27.0),
        StockItem("S2", 2500, 1250, "S275", 3.0, "H2", 27.0),
        StockItem("S3", 800, 600, "304SS", 6.0, "H3", 100.0, is_offcut=True),
    )
    return PlanningProblem("tiny", parts, stock, Machine())


def test_generator_is_reproducible_and_round_trips(tmp_path):
    a = make_planning_problem(3, 6)
    assert a == make_planning_problem(3, 6)
    path = tmp_path / "p.json"
    save_problems([a], path)
    assert load_problems(path) == [a]


def test_decode_respects_material_kerf_and_margin():
    problem = _tiny_problem()
    plan = decode(problem, greedy_genome(problem))
    assert plan["unplaced"] == []
    assert validate_plan(problem, plan)["layout_valid"]
    for sheet in plan["sheets"]:
        material = problem.stock[sheet["stock"]].material
        for x, y, w, h, i in sheet["placements"]:
            assert problem.parts[i].material == material
            assert x >= problem.machine.edge_margin
            assert y >= problem.machine.edge_margin


def test_certified_order_on_one_sheet_has_no_heat_mix():
    problem = _tiny_problem()
    obj = decode(problem, greedy_genome(problem))["objectives"]
    assert obj["heat_mixes"] == 0
    assert obj["full_sheets"] == 1
    assert obj["offcuts_left_unused"] == 0  # the 304SS part uses the offcut


def test_part_without_compatible_stock_is_reported_unplaced():
    problem = _tiny_problem()
    problem = PlanningProblem(
        "nostock",
        problem.parts + (PlanPart("D", "O3", 100, 100, "S355", 10.0, due_min=5),),
        problem.stock,
        problem.machine,
    )
    plan = decode(problem, greedy_genome(problem))
    assert plan["objectives"]["unplaced_parts"] == 1
    assert validate_plan(problem, plan)["layout_valid"]


def test_validator_catches_overlap():
    problem = _tiny_problem()
    plan = decode(problem, greedy_genome(problem))
    sheet = next(s for s in plan["sheets"] if len(s["placements"]) == 2)
    first = sheet["placements"][0]
    sheet["placements"][1] = first[:4] + (sheet["placements"][1][4],)
    assert not validate_plan(problem, plan)["layout_valid"]


def test_objective_count_grows_with_orders_in_per_order_mode():
    small, large = make_planning_problem(0, 5), make_planning_problem(0, 12)
    assert len(objective_names(large, "per_order")) - len(objective_names(small, "per_order")) == 7
    assert len(objective_names(small, "aggregate")) == len(objective_names(large, "aggregate"))


def test_hff_optimiser_returns_valid_plan_no_worse_on_tiers():
    pytest.importorskip("hff")
    from cutting_benchmark.planning.hff_optimizer import optimise_plan

    problem = make_planning_problem(1, 8)
    base = decode(problem, greedy_genome(problem))["objectives"]
    result = optimise_plan(problem, population_size=12, generations=8, seed=0)
    assert validate_plan(problem, result["plan"])["layout_valid"]
    # Baseline is seeded and tiers are lexicographic, so these cannot regress.
    assert result["objectives"]["unplaced_parts"] <= base["unplaced_parts"]
    assert result["objectives"]["full_sheets"] <= base["full_sheets"]


def test_comparison_and_every_figure_render(tmp_path):
    pytest.importorskip("hff")
    import matplotlib

    matplotlib.use("Agg")
    from cutting_benchmark.planning import visualization as viz
    from cutting_benchmark.planning.experiments import normalised_regret, run_comparison

    problem = make_planning_problem(2, 5)
    df, results = run_comparison([problem], population_size=8, generations=3,
                                 keep_population=True, progress=False)
    assert df["plan_valid"].all() and len(df) == 4
    regret = normalised_regret(df)
    assert regret["mean_regret"].between(0, 1).all()

    per_method = {m: results[(problem.problem_id, m)] for m in viz.METHOD_COLORS}
    plans = {m: r["plan"] for m, r in per_method.items()}
    viz.plot_hff_geometry(tmp_path / "a.png")
    viz.plot_regret_by_mode({"x": regret, "y": regret}, tmp_path / "b.png")
    viz.plot_regret_heatmap(regret, path=tmp_path / "c.png")
    viz.plot_objective_profile(df, tmp_path / "d.png")
    viz.plot_tradeoff(per_method["HFF-TrueNorth"], {m: r["objectives"] for m, r in per_method.items()},
                      path=tmp_path / "e.png")
    viz.plot_convergence({m: r for m, r in per_method.items() if r["history"]},
                         baseline=per_method["greedy rule"]["objectives"], path=tmp_path / "f.png")
    viz.plot_schedule(problem, plans, tmp_path / "g.png")
    viz.plot_layouts(problem, plans, max_sheets=3, first_sheet=1, path=tmp_path / "h.png")
    assert len(list(tmp_path.glob("*.png"))) == 8


def test_scalarisers_agree_on_a_dominating_row():
    pytest.importorskip("hff")
    import numpy as np
    from cutting_benchmark.planning.hff_optimizer import scalarise

    F = np.array([[1.0, 1.0, 1.0], [2.0, 3.0, 2.0], [3.0, 2.0, 4.0]])
    for method in ("hff", "weighted_sum", 0):
        assert int(np.argmin(scalarise(F, method))) == 0


def test_optimiser_works_with_hff_lacking_angle_significance(monkeypatch):
    pytest.importorskip("hff")
    import types

    import hff as real
    from cutting_benchmark.planning import hff_optimizer

    old = types.SimpleNamespace(calculate_fitness_hf1_enhanced=real.calculate_fitness_hf1_enhanced)
    monkeypatch.setattr(hff_optimizer, "_hff", lambda: old)
    problem = make_planning_problem(1, 4)
    result = hff_optimizer.optimise_plan(problem, population_size=8, generations=2)
    assert "angle" in result["history"][-1] and "truenorth" not in result["history"][-1]
    with pytest.raises(ImportError):
        hff_optimizer.optimise_plan(problem, population_size=8, generations=2,
                                    stop_rule=("truenorth", -5.0))


def test_rolling_shift_commits_every_part_and_respects_time():
    pytest.importorskip("hff")
    from cutting_benchmark.planning.rolling import make_shift_scenario, simulate_shift

    full, release = make_shift_scenario(0, n_orders=8, initial_orders=3, checkpoints=(0, 60))
    result = simulate_shift(full, release, checkpoints=(0, 60, 120), max_generations=3,
                            population_size=8)
    assert result["outcome"]["unplaced_parts"] == 0
    sheets = result["committed"]
    assert all(a["end_min"] <= b["start_min"] + 1e-9 for a, b in zip(sheets, sheets[1:]))
    for s in sheets:  # nothing is cut before its order was released
        assert all(release[p.order_id] <= s["start_min"] + 1e-9 for p in s["parts"])
    ms = [c["n_objectives"] for c in result["checkpoints"]]
    assert len(ms) >= 2


def test_dropping_constant_columns_keeps_hff_ranking():
    pytest.importorskip("hff")
    import numpy as np
    from cutting_benchmark.planning.hff_optimizer import hff_truenorth, scalarise

    rng = np.random.default_rng(0)
    F = rng.random((30, 6))
    F_const = np.column_stack([F, np.full(30, 7.0), np.zeros(30)])
    with_const = hff_truenorth(F_const)          # what hff sees without the fix
    dropped = scalarise(F_const, "hff")          # the fix
    np.testing.assert_allclose(dropped, hff_truenorth(F))
    assert (np.argsort(with_const) == np.argsort(dropped)).all()


def test_reference_frame_centres_random_plans_and_rewards_good_ones():
    pytest.importorskip("hff")
    import random

    import numpy as np
    from cutting_benchmark.planning.hff_optimizer import ReferenceFrame, _random_genome, optimise_plan

    problem = make_planning_problem(3, 10)
    names = objective_names(problem, "per_order")
    rng = random.Random(1)
    sample = [decode(problem, _random_genome(problem, rng))["objectives"] for _ in range(60)]
    frame = ReferenceFrame(sample, names)
    z_ref = frame.z(sample, names)
    assert abs(z_ref.mean()) < 1e-9 and abs(z_ref.std() - 1) < 1e-9
    fresh = [decode(problem, _random_genome(problem, rng))["objectives"] for _ in range(60)]
    assert abs(np.median(frame.z(fresh, names))) < 0.7
    result = optimise_plan(problem, population_size=16, generations=10, lateness="per_order",
                           stop_rule=("reference_z", -2.0), reference_size=40)
    assert result["history"][-1]["reference_z"] < 0


def test_shift_experiment_smoke(monkeypatch):
    pytest.importorskip("hff")
    from cutting_benchmark.planning import shift_experiment as se
    from cutting_benchmark.planning.rolling import make_shift_scenario

    monkeypatch.setattr(se, "scenario", lambda seed: make_shift_scenario(
        seed, n_orders=8, initial_orders=3, checkpoints=(0, 60)))
    monkeypatch.setattr(se, "CHECKPOINTS", (0, 60, 120))
    cps, outs, cal, tgt = se.run_shift_experiment(
        seeds=(0,), max_generations=4, calib_generation=2, n_populations=2, workers=1)
    assert set(outs.policy) == set(se.POLICIES)
    assert (outs.unplaced_parts == 0).all()
    assert {"angle_best", "reference_z_median", "m_informative"} <= set(cal.columns)
    greedy = outs.set_index("policy").loc["greedy re-plan", "evaluations"]
    assert greedy == cps[cps.policy == "greedy re-plan"].shape[0]


def test_day_record_and_day_figures(tmp_path):
    pytest.importorskip("hff")
    import json

    import matplotlib

    matplotlib.use("Agg")
    from cutting_benchmark.planning import visualization as viz
    from cutting_benchmark.planning.rolling import day_record, make_shift_scenario, simulate_shift

    full, release = make_shift_scenario(0, n_orders=8, initial_orders=3, checkpoints=(0, 60))
    cps = (0, 60, 120)
    result = simulate_shift(full, release, checkpoints=cps, max_generations=3, population_size=8)
    record = json.loads(json.dumps(day_record(full, release, result, cps)))  # JSON round trip
    assert len(record["orders"]) == 8 and all(o["finish_min"] is not None for o in record["orders"])
    for s in record["sheets"]:
        assert 0 <= s["waste_pct"] < 100
        assert s["late_parts"] == sum(p["late"] for p in s["parts"])
        assert s["replan_min"] <= s["start_min"] + 1e-9
    assert [s["sequence"] for s in record["sheets"]] == list(range(1, len(record["sheets"]) + 1))
    viz.plot_day_timeline(record, tmp_path / "t.png")
    viz.plot_day_sheets(record, path=tmp_path / "s.png")
    assert (tmp_path / "t.png").exists() and (tmp_path / "s.png").exists()
