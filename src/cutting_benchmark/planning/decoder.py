"""Turn a genome into a validated production plan and its objectives.

A genome is a set of priorities, not a layout:

- part_order: the order parts are offered to the packer.
- stock_keys: one float per stock item; within a material, stock is
  opened in ascending key order (so the search chooses offcuts vs
  full sheets and which heat to cut from).
- group_order: a priority over material groups for sequencing.
- batch: if True, sheets are cut material-group by material-group
  (fewer changeovers); otherwise by earliest due date (less lateness).

Rectpack (MaxRectsBssf, bin-first-fit, no sorting) is the decoder:
parts are inflated by the kerf and stock is shrunk by the edge margin,
so every layout it returns respects both.
"""

from dataclasses import dataclass

from rectpack import (
    MaxRectsBssf,
    PackingBin,
    PackingMode,
    SORT_NONE,
    newPacker,
)

from cutting_benchmark.rectangle_validation import validate_rectangle_layout


@dataclass
class Genome:
    part_order: list
    stock_keys: list
    group_order: list
    batch: bool

    def copy(self):
        return Genome(
            list(self.part_order),
            list(self.stock_keys),
            list(self.group_order),
            self.batch,
        )


def greedy_genome(problem):
    """A sensible hand-written planning rule, used as the baseline.

    Parts by earliest due date then largest area; offcuts before full
    sheets (smallest first), full sheets heat by heat; groups sequenced
    contiguously by their earliest due date.
    """
    parts = problem.parts
    part_order = sorted(
        range(len(parts)),
        key=lambda i: (parts[i].due_min, -parts[i].width * parts[i].height),
    )
    ranked = sorted(
        range(len(problem.stock)),
        key=lambda i: (
            not problem.stock[i].is_offcut,
            problem.stock[i].heat_id,
            problem.stock[i].width * problem.stock[i].height,
        ),
    )
    stock_keys = [0.0] * len(problem.stock)
    for rank, i in enumerate(ranked):
        stock_keys[i] = rank / max(1, len(ranked) - 1)

    materials = problem.materials
    earliest = {
        m: min(p.due_min for p in parts if p.material == m)
        for m in materials
    }
    group_order = sorted(range(len(materials)), key=lambda g: earliest[materials[g]])
    return Genome(part_order, stock_keys, group_order, batch=True)


def _remnant(stock, used_right, used_top, machine):
    """Largest reusable guillotine strip left on a cut sheet.

    used_right / used_top are the furthest extents of placed (kerf-
    inflated) parts in sheet coordinates. Returns (width, height) or
    None if neither strip meets the minimum offcut size.
    """
    short_min, long_min = machine.min_offcut
    candidates = [
        (stock.width - used_right, stock.height),
        (stock.width, stock.height - used_top),
    ]
    best = None
    for w, h in candidates:
        if min(w, h) >= short_min and max(w, h) >= long_min:
            if best is None or w * h > best[0] * best[1]:
                best = (w, h)
    return best


def decode(problem, genome):
    """Build a plan from a genome.

    Returns
    -------
    dict
        sheets: list of dicts with stock index, placements
            (x, y, width, height, part index) in real part size and
            sheet coordinates, remnant, cut start and end.
        unplaced: part indices that no compatible stock could take.
        completion: part index -> completion time (minutes).
        objectives: dict of raw objective values (see objective_names).
    """
    parts = problem.parts
    stock = problem.stock
    machine = problem.machine
    kerf = machine.kerf
    margin = machine.edge_margin
    materials = problem.materials

    sheets = []
    unplaced = []

    for material in materials:
        part_idx = [i for i in genome.part_order if parts[i].material == material]
        stock_idx = sorted(
            (i for i, s in enumerate(stock) if s.material == material),
            key=lambda i: genome.stock_keys[i],
        )

        packer = newPacker(
            mode=PackingMode.Offline,
            bin_algo=PackingBin.BFF,
            pack_algo=MaxRectsBssf,
            sort_algo=SORT_NONE,
            rotation=problem.rotation,
        )
        for i in part_idx:
            packer.add_rect(parts[i].width + kerf, parts[i].height + kerf, rid=i)
        for i in stock_idx:
            usable_w = stock[i].width - 2 * margin
            usable_h = stock[i].height - 2 * margin
            if usable_w > 0 and usable_h > 0:
                packer.add_bin(usable_w + kerf, usable_h + kerf, count=1, bid=i)
        if part_idx and stock_idx:
            packer.pack()

        placed = set()
        for abin in packer:
            if not len(abin):
                continue
            s = abin.bid
            placements = []
            used_right = used_top = 0.0
            for r in abin:
                placements.append(
                    (r.x + margin, r.y + margin, r.width - kerf, r.height - kerf, r.rid)
                )
                used_right = max(used_right, r.x + r.width + margin)
                used_top = max(used_top, r.y + r.height + margin)
                placed.add(r.rid)
            sheets.append(
                {
                    "stock": s,
                    "material": material,
                    "group_rank": genome.group_order.index(materials.index(material)),
                    "placements": placements,
                    "remnant": _remnant(stock[s], used_right, used_top, machine),
                }
            )
        unplaced.extend(i for i in part_idx if i not in placed)

    # --- sequence the sheets on the single cutting machine ---------------
    for sheet in sheets:
        sheet["min_due"] = min(parts[p[4]].due_min for p in sheet["placements"])
        perimeter = sum(2 * (p[2] + p[3]) for p in sheet["placements"])
        sheet["cut_min"] = machine.sheet_setup_min + perimeter / machine.cut_speed(
            sheet["material"][1]
        )

    if genome.batch:
        key = lambda s: (s["group_rank"], s["min_due"], genome.stock_keys[s["stock"]])
    else:
        key = lambda s: (s["min_due"], s["group_rank"], genome.stock_keys[s["stock"]])
    sheets.sort(key=key)

    t = problem.start_min
    changeovers = 0
    completion = {}
    previous = problem.initial_material
    for sheet in sheets:
        if previous is not None and sheet["material"] != previous:
            t += machine.changeover_min
            changeovers += 1
        sheet["start_min"] = t
        t += sheet["cut_min"]
        sheet["end_min"] = t
        previous = sheet["material"]
        for p in sheet["placements"]:
            completion[p[4]] = t

    plan = {
        "sheets": sheets,
        "unplaced": sorted(unplaced),
        "completion": completion,
        "makespan_min": t - problem.start_min,
        "changeovers": changeovers,
    }
    plan["objectives"] = _objectives(problem, plan)
    return plan


def _objectives(problem, plan):
    parts = problem.parts
    stock = problem.stock
    sheets = plan["sheets"]

    part_area_m2 = sum(
        parts[p[4]].width * parts[p[4]].height for s in sheets for p in s["placements"]
    ) / 1e6
    consumed_m2 = sum(stock[s["stock"]].area_m2 for s in sheets)
    remnant_m2 = sum(
        s["remnant"][0] * s["remnant"][1] / 1e6 for s in sheets if s["remnant"]
    )

    lateness_by_order = {o: 0.0 for o in problem.order_ids}
    late_orders = set()
    weighted_tardiness = 0.0
    for i, part in enumerate(parts):
        if i not in plan["completion"]:
            continue
        late = max(0.0, plan["completion"][i] - part.due_min) / 60.0
        if late > 0:
            late_orders.add(part.order_id)
        lateness_by_order[part.order_id] = max(lateness_by_order[part.order_id], late)
        weighted_tardiness += part.priority * late

    heats_by_order = {}
    for s in sheets:
        for p in s["placements"]:
            part = parts[p[4]]
            if part.requires_cert:
                heats_by_order.setdefault(part.order_id, set()).add(stock[s["stock"]].heat_id)
    heat_mixes = sum(len(h) - 1 for h in heats_by_order.values())

    return {
        "unplaced_parts": len(plan["unplaced"]),
        "full_sheets": sum(1 for s in sheets if not stock[s["stock"]].is_offcut),
        "material_cost": sum(stock[s["stock"]].area_m2 * stock[s["stock"]].price_per_m2 for s in sheets),
        "scrap_m2": consumed_m2 - part_area_m2 - remnant_m2,
        "offcuts_left_unused": sum(1 for s in stock if s.is_offcut)
        - sum(1 for s in sheets if stock[s["stock"]].is_offcut),
        "changeovers": plan["changeovers"],
        "heat_mixes": heat_mixes,
        "weighted_tardiness_h": weighted_tardiness,
        "late_orders": len(late_orders),
        "makespan_h": plan["makespan_min"] / 60.0,
        **{f"late_h[{o}]": v for o, v in lateness_by_order.items()},
    }


GLOBAL_OBJECTIVES = (
    "unplaced_parts",
    "full_sheets",
    "material_cost",
    "scrap_m2",
    "offcuts_left_unused",
    "changeovers",
    "heat_mixes",
    "makespan_h",
)


def objective_names(problem, lateness="per_order"):
    """Objectives the optimiser ranks on; all are minimised.

    lateness="per_order" adds one lateness objective per customer order,
    so the objective count grows with the order book (the many-objective
    case HFF is designed for). lateness="aggregate" uses priority-weighted
    tardiness and late-order count instead.
    """
    if lateness == "per_order":
        return list(GLOBAL_OBJECTIVES) + [f"late_h[{o}]" for o in problem.order_ids]
    if lateness == "aggregate":
        return list(GLOBAL_OBJECTIVES) + ["weighted_tardiness_h", "late_orders"]
    raise ValueError("lateness must be 'per_order' or 'aggregate'")


def validate_plan(problem, plan):
    """Independently check a plan against every hard constraint.

    Uses the repository's shared rectangle validator on each sheet with
    kerf-inflated parts inside the margin-shrunk stock, so passing means
    no overlap, kerf spacing kept, edge margins kept and orientations
    allowed. Also checks material compatibility, single use of each stock
    item and each part.

    Returns
    -------
    dict
        layout_valid and a list of validation errors.
    """
    parts = problem.parts
    stock = problem.stock
    kerf = problem.machine.kerf
    margin = problem.machine.edge_margin
    errors = []
    seen_parts = set()
    seen_stock = set()

    for sheet in plan["sheets"]:
        s = stock[sheet["stock"]]
        if sheet["stock"] in seen_stock:
            errors.append(f"Stock {s.stock_id} used twice")
        seen_stock.add(sheet["stock"])

        sheet_parts = []
        placements = []
        for x, y, w, h, i in sheet["placements"]:
            part = parts[i]
            if i in seen_parts:
                errors.append(f"Part {part.part_id} placed twice")
            seen_parts.add(i)
            if part.material != s.material:
                errors.append(f"Part {part.part_id} on incompatible stock {s.stock_id}")
            sheet_parts.append((part.part_id, part.width + kerf, part.height + kerf))
            placements.append((0, x - margin, y - margin, w + kerf, h + kerf, part.part_id))

        inner = (s.width - 2 * margin + kerf, s.height - 2 * margin + kerf)
        result = validate_rectangle_layout(
            parts=sheet_parts,
            placements=placements,
            used_sheets=[inner],
            sheet_size=inner,
            rotation=problem.rotation,
        )
        errors.extend(f"{s.stock_id}: {e}" for e in result["validation_errors"])

    missing = set(range(len(parts))) - seen_parts - set(plan["unplaced"])
    if missing:
        errors.append(f"{len(missing)} parts neither placed nor reported unplaced")

    return {"layout_valid": not errors, "validation_errors": errors}
