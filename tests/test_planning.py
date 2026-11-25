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
