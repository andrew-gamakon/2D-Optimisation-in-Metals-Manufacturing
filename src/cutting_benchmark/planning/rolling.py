"""Rolling re-planning through a shift, with orders arriving mid-day.

At each checkpoint:

1. Sheets the machine has already started are committed (cut or being cut).
2. Newly arrived orders join the remaining parts.
3. The rest is re-planned from the current time, warm-started from the
   previous search population (genomes remapped to the new part list).

With per-order lateness, every open order is an objective, so the number of
objectives m rises as orders arrive and falls as orders are fully cut. That
is exactly where a dimension-free quality score matters: a target fixed once
at the start of the shift has to mean the same thing at every later m.
"""

from dataclasses import replace
import random

from cutting_benchmark.planning.decoder import Genome, decode, greedy_genome
from cutting_benchmark.planning.generator import make_planning_problem
from cutting_benchmark.planning.hff_optimizer import optimise_plan
from cutting_benchmark.planning.model import PlanningProblem


def make_shift_scenario(seed, n_orders=28, initial_orders=10, checkpoints=(0, 90, 180, 270, 360)):
    """One shift's order stream.

    Orders are drawn from one planning instance. The first initial_orders
    are known at the start of the shift; the rest arrive in roughly equal
    batches at the later checkpoints (minutes). An order arriving at time r
    is due no earlier than r + 90 minutes.

    Returns
    -------
    (PlanningProblem, dict)
        The full instance (all parts, all stock) and {order_id: release_min}.
    """
    base = make_planning_problem(seed, n_orders)
    orders = base.order_ids
    rng = random.Random(seed + 1000)
    later = orders[initial_orders:]
    rng.shuffle(later)
    release = {o: 0.0 for o in orders[:initial_orders]}
    arrivals = list(checkpoints[1:])
    for k, o in enumerate(later):
        release[o] = float(arrivals[k * len(arrivals) // max(1, len(later))])
    parts = tuple(
        replace(p, due_min=max(p.due_min, release[p.order_id] + 90.0)) for p in base.parts
    )
    return replace(base, parts=parts), release


def remap_genome(genome, old, new):
    """Carry a genome from an old sub-problem to a new one.

    Surviving parts keep their relative order; new parts are appended by due
    date then largest area. Stock keeps its keys; material groups keep their
    relative order.
    """
    new_index = {p.part_id: i for i, p in enumerate(new.parts)}
    order = [new_index[old.parts[i].part_id] for i in genome.part_order
             if old.parts[i].part_id in new_index]
    seen = set(order)
    fresh = sorted((i for i in range(len(new.parts)) if i not in seen),
                   key=lambda i: (new.parts[i].due_min, -new.parts[i].width * new.parts[i].height))
    old_keys = {old.stock[i].stock_id: k for i, k in enumerate(genome.stock_keys)}
    stock_keys = [old_keys.get(s.stock_id, 1.0) for s in new.stock]
    old_rank = {old.materials[g]: r for r, g in enumerate(genome.group_order)}
    group_order = sorted(range(len(new.materials)),
                         key=lambda g: old_rank.get(new.materials[g], len(old_rank) + g))
    return Genome(order + fresh, stock_keys, group_order, genome.batch)


def simulate_shift(
    full,
    release,
    checkpoints=(0, 90, 180, 270, 360),
    stop_rule=None,
    max_generations=60,
    population_size=40,
    seed=0,
    planner="hff",
    reference_size=40,
):
    """Run one shift under one stopping policy.

    stop_rule is passed to optimise_plan: None = full budget at every
    checkpoint, or (score, threshold) to stop each re-plan once the top
    plan reaches the target.

    planner="greedy" replaces the search with the greedy rule at every
    checkpoint (no warm start, one evaluation per checkpoint).
    reference_size random plans per checkpoint build the empirical null
    (reference_z); they count towards evaluations.

    Returns
    -------
    dict
        checkpoints: per-checkpoint records (time, open orders, m,
            generations used, scores of the chosen plan);
        outcome: realised objectives of what was actually cut;
        committed: the realised sheets, in cutting order.
    """
    committed = []  # sheets actually cut, with absolute times and full-problem part ids
    used_stock = set()
    done_parts = set()
    machine_free = 0.0
    last_material = None
    genomes, prev_problem = None, None
    records = []

    for k, t in enumerate(checkpoints):
        released = {o for o, r in release.items() if r <= t}
        parts = tuple(p for p in full.parts
                      if p.order_id in released and p.part_id not in done_parts)
        stock = tuple(s for s in full.stock if s.stock_id not in used_stock)
        if not parts:
            continue
        problem = PlanningProblem(
            problem_id=f"{full.problem_id}@{t:g}",
            parts=parts,
            stock=stock,
            machine=full.machine,
            rotation=full.rotation,
            start_min=max(t, machine_free),
            initial_material=last_material,
        )
        seeds = None
        if genomes is not None:
            seeds = [remap_genome(g, prev_problem, problem) for g in genomes]
        if planner == "greedy":
            plan = decode(problem, greedy_genome(problem))
            result = {"plan": plan, "objective_names": [None] * (8 + len(problem.order_ids)),
                      "generations_run": 0, "evaluations": 1, "history": [{}],
                      "population_genomes": None}
        else:
            result = optimise_plan(
                problem,
                population_size=population_size,
                generations=max_generations,
                seed=seed + k,
                lateness="per_order",
                initial_genomes=seeds,
                stop_rule=stop_rule,
                keep_population=True,
                reference_size=reference_size,
            )
            plan = result["plan"]
        last = result["history"][-1]
        records.append({
            "checkpoint_min": t,
            "open_orders": len(problem.order_ids),
            "n_objectives": len(result["objective_names"]),
            "generations": result["generations_run"],
            "evaluations": result["evaluations"],
            "m_informative": last.get("m_informative"),
            "angle": last.get("angle"),
            "reference_z": last.get("reference_z"),
            "truenorth": last.get("truenorth"),
            "uniform_sphere": last.get("uniform_sphere"),
            "history": result["history"],
            "problem": problem,
        })

        # Commit sheets started before the next checkpoint (or all, at day end).
        horizon = checkpoints[k + 1] if k + 1 < len(checkpoints) else float("inf")
        for sheet in plan["sheets"]:
            if sheet["start_min"] >= horizon:
                break
            committed.append({
                "stock": problem.stock[sheet["stock"]],
                "replan_min": t,
                "material": sheet["material"],
                "start_min": sheet["start_min"],
                "end_min": sheet["end_min"],
                "parts": [problem.parts[p[4]] for p in sheet["placements"]],
                "placements": sheet["placements"],
                "remnant": sheet["remnant"],
            })
            used_stock.add(problem.stock[sheet["stock"]].stock_id)
            done_parts.update(problem.parts[p[4]].part_id for p in sheet["placements"])
            machine_free = sheet["end_min"]
            last_material = sheet["material"]

        if result["population_genomes"] is not None:
            genomes, prev_problem = result["population_genomes"], problem

    return {
        "checkpoints": records,
        "outcome": realised_outcome(full, committed, done_parts),
        "committed": committed,
    }


def realised_outcome(full, committed, done_parts):
    """Objectives of what was actually cut over the whole shift."""
    completion = {}
    heats = {}
    changeovers = 0
    previous = None
    for sheet in committed:
        if previous is not None and sheet["material"] != previous:
            changeovers += 1
        previous = sheet["material"]
        for part in sheet["parts"]:
            completion[part.part_id] = sheet["end_min"]
            if part.requires_cert:
                heats.setdefault(part.order_id, set()).add(sheet["stock"].heat_id)
    late_orders = set()
    tardiness = 0.0
    for part in full.parts:
        if part.part_id in completion:
            late = max(0.0, completion[part.part_id] - part.due_min) / 60.0
            tardiness += part.priority * late
            if late > 0:
                late_orders.add(part.order_id)
    part_m2 = sum(p.width * p.height for s in committed for p in s["parts"]) / 1e6
    remnant_m2 = sum(s["remnant"][0] * s["remnant"][1] / 1e6 for s in committed if s["remnant"])
    return {
        "unplaced_parts": len(full.parts) - len(done_parts),
        "full_sheets": sum(1 for s in committed if not s["stock"].is_offcut),
        "material_cost": sum(s["stock"].area_m2 * s["stock"].price_per_m2 for s in committed),
        "scrap_m2": sum(s["stock"].area_m2 for s in committed) - part_m2 - remnant_m2,
        "changeovers": changeovers,
        "heat_mixes": sum(len(h) - 1 for h in heats.values()),
        "weighted_tardiness_h": tardiness,
        "late_orders": len(late_orders),
        "finish_h": (committed[-1]["end_min"] / 60.0) if committed else 0.0,
    }


def day_record(full, release, result, checkpoints):
    """Plain, JSON-ready record of everything cut during one shift.

    One entry per sheet in cutting order: when it was cut, which re-plan laid
    it out, the stock it came from, every placed part (with whether it
    finished after its order's due time), the reusable remnant, and the
    waste: stock area not covered by parts or remnant (kerf, margins and
    unusable offcut).
    """
    arrivals = {}
    for o, r in release.items():
        arrivals[r] = arrivals.get(r, 0) + 1
    sheets = []
    for k, c in enumerate(result["committed"]):
        s = c["stock"]
        parts = []
        for (x, y, w, h, _), p in zip(c["placements"], c["parts"]):
            parts.append({"x": x, "y": y, "w": w, "h": h, "part_id": p.part_id,
                          "order_id": p.order_id, "due_min": p.due_min,
                          "late": c["end_min"] > p.due_min, "certified": p.requires_cert})
        area = s.width * s.height
        part_area = sum(p["w"] * p["h"] for p in parts)
        rem = c["remnant"]
        rem_area = rem[0] * rem[1] if rem else 0
        sheets.append({
            "sequence": k + 1, "start_min": c["start_min"], "end_min": c["end_min"],
            "replan_min": c["replan_min"],
            "stock": {"id": s.stock_id, "width": s.width, "height": s.height, "grade": s.grade,
                      "thickness": s.thickness, "heat": s.heat_id, "offcut": s.is_offcut},
            "parts": parts, "remnant": list(rem) if rem else None,
            "waste_pct": 100.0 * (area - part_area - rem_area) / area,
            "late_parts": sum(p["late"] for p in parts),
        })
    finish = {}
    for c in result["committed"]:
        for p in c["parts"]:
            finish[p.order_id] = max(finish.get(p.order_id, 0.0), c["end_min"])
    orders = {}
    for p in full.parts:
        o = orders.setdefault(p.order_id, {"order_id": p.order_id, "release_min": release[p.order_id],
                                           "due_min": p.due_min, "parts": 0,
                                           "finish_min": finish.get(p.order_id)})
        o["parts"] += 1
    return {
        "problem_id": full.problem_id,
        "orders": sorted(orders.values(), key=lambda o: (o["release_min"], o["due_min"])),
        "checkpoints_min": list(checkpoints),
        "orders_arriving": {str(k): v for k, v in sorted(arrivals.items())},
        "sheets": sheets,
        "outcome": result["outcome"],
    }
