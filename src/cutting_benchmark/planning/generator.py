"""Reproducible synthetic planning instances.

These are test scenarios, not validated manufacturing demand: grades,
prices, cut speeds and due-date spreads are plausible placeholders.
"""

import math
import random
from dataclasses import replace

from cutting_benchmark.planning.model import (
    Machine,
    PlanningProblem,
    PlanPart,
    StockItem,
)

GRADES = {
    # grade: base price per m2 at 1 mm, scaled by thickness
    "S275": 9.0,
    "S355": 11.0,
    "304SS": 38.0,
}
THICKNESSES = (3.0, 6.0, 10.0)


def make_planning_problem(
    seed,
    n_orders,
    sheet_size=(2500, 1250),
    n_materials=3,
    cert_fraction=0.5,
    offcuts_per_material=4,
    heats_per_material=3,
    due_tightness=1.0,
):
    """Generate one planning instance.

    Each customer order has 2-8 part lines of a single material,
    a priority of 1-3 and, with probability cert_fraction, a
    heat-traceability requirement. Due times are drawn between 15% and
    110% of an estimate of the total machine workload, divided by
    due_tightness (higher = tighter), so lateness is a live trade-off
    against changeovers and material use.

    Stock per material: enough full sheets (spread over several heats)
    to place every part with slack, plus a few inventory offcuts priced
    at half the full-sheet rate.
    """
    rng = random.Random(seed)
    sheet_w, sheet_h = sheet_size
    machine = Machine()

    all_materials = [(g, t) for g in GRADES for t in THICKNESSES]
    materials = rng.sample(all_materials, n_materials)

    usable_w = sheet_w - 2 * machine.edge_margin
    usable_h = sheet_h - 2 * machine.edge_margin

    parts = []
    for o in range(n_orders):
        order_id = f"O{o:03d}"
        grade, thickness = rng.choice(materials)
        priority = rng.choice((1, 1, 2, 3))
        cert = rng.random() < cert_fraction
        for _ in range(rng.randint(2, 8)):
            w = rng.randint(80, int(0.6 * usable_w))
            h = rng.randint(80, int(0.7 * usable_h))
            if rng.random() < 0.25:  # strip-like parts
                h = rng.randint(60, 200)
            parts.append(
                PlanPart(
                    part_id=f"P{len(parts):05d}",
                    order_id=order_id,
                    width=w,
                    height=h,
                    grade=grade,
                    thickness=thickness,
                    due_min=0.0,
                    priority=priority,
                    requires_cert=cert,
                )
            )

    # Rough workload: one setup per estimated sheet, cutting time from
    # part perimeters, one changeover per material.
    workload = 0.0
    for material in sorted({p.material for p in parts}):
        group = [p for p in parts if p.material == material]
        area = sum(p.width * p.height for p in group)
        n_sheets = math.ceil(area / (0.75 * usable_w * usable_h))
        perimeter = sum(2 * (p.width + p.height) for p in group)
        workload += (
            n_sheets * machine.sheet_setup_min
            + perimeter / machine.cut_speed(material[1])
            + machine.changeover_min
        )
    due_by_order = {
        o: round(rng.uniform(0.15, 1.1) * workload / due_tightness, 1)
        for o in sorted({p.order_id for p in parts})
    }
    parts = [replace(p, due_min=due_by_order[p.order_id]) for p in parts]

    stock = []
    for grade, thickness in materials:
        area = sum(
            p.width * p.height
            for p in parts
            if p.material == (grade, thickness)
        )
        if area == 0:
            continue
        price = GRADES[grade] * thickness
        n_full = 2 * math.ceil(area / (usable_w * usable_h)) + 2
        heats = [
            f"H{grade}-{int(thickness)}-{chr(65 + h)}"
            for h in range(heats_per_material)
        ]
        for i in range(n_full):
            stock.append(
                StockItem(
                    stock_id=f"S{len(stock):04d}",
                    width=sheet_w,
                    height=sheet_h,
                    grade=grade,
                    thickness=thickness,
                    heat_id=heats[i % heats_per_material],
                    price_per_m2=price,
                )
            )
        for _ in range(offcuts_per_material):
            stock.append(
                StockItem(
                    stock_id=f"S{len(stock):04d}",
                    width=rng.randint(500, 1800),
                    height=rng.randint(350, 1100),
                    grade=grade,
                    thickness=thickness,
                    heat_id=rng.choice(heats),
                    price_per_m2=0.5 * price,
                    is_offcut=True,
                )
            )

    return PlanningProblem(
        problem_id=(
            f"plan_v1_o{n_orders}_m{n_materials}"
            f"_sheet{sheet_w}x{sheet_h}_seed{seed}"
        ),
        parts=tuple(parts),
        stock=tuple(stock),
        machine=machine,
        rotation=True,
    )
