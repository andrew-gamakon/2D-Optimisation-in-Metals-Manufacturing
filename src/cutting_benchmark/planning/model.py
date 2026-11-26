"""Data model for material-aware sheet planning.

Extends the identical-sheet packing problem with the production-planning
concerns the original brief listed: material grade and thickness
matching, heat traceability, an inventory of offcuts, kerf and edge
margins, cutting-machine sequencing and customer due dates.

All lengths are millimetres, all times are minutes and prices are per
square metre of stock.
"""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path


@dataclass(frozen=True)
class PlanPart:
    """One requested physical part."""

    part_id: str
    order_id: str
    width: int
    height: int
    grade: str
    thickness: float
    due_min: float
    priority: int = 1
    requires_cert: bool = False

    @property
    def material(self):
        return (self.grade, self.thickness)


@dataclass(frozen=True)
class StockItem:
    """One physical piece of stock: a full sheet or an inventory offcut.

    heat_id identifies the mill heat (cast) the material came from and
    is what certified orders must be traceable to.
    """

    stock_id: str
    width: int
    height: int
    grade: str
    thickness: float
    heat_id: str
    price_per_m2: float
    is_offcut: bool = False

    @property
    def material(self):
        return (self.grade, self.thickness)

    @property
    def area_m2(self):
        return self.width * self.height / 1e6


@dataclass(frozen=True)
class Machine:
    """A single cutting machine and its process constraints.

    kerf is the width of material removed by the cut; parts are kept
    at least one kerf apart. edge_margin is an unusable border on every
    stock item. A remnant is kept as reusable stock only if its short
    side is at least min_offcut[0] and its long side at least
    min_offcut[1].
    """

    kerf: float = 2.0
    edge_margin: float = 10.0
    sheet_setup_min: float = 8.0
    changeover_min: float = 20.0
    cut_speed_mm_per_min: dict = field(
        default_factory=lambda: {3.0: 6000.0, 6.0: 3000.0, 10.0: 1500.0}
    )
    min_offcut: tuple = (300, 500)

    def cut_speed(self, thickness):
        return self.cut_speed_mm_per_min[float(thickness)]


@dataclass(frozen=True)
class PlanningProblem:
    """A complete planning instance."""

    problem_id: str
    parts: tuple
    stock: tuple
    machine: Machine
    rotation: bool = True
    # Rolling re-planning: the machine is free from start_min, and the last
    # material it cut (for changeover counting) is initial_material.
    start_min: float = 0.0
    initial_material: tuple = None

    @property
    def materials(self):
        """Distinct (grade, thickness) groups, in first-seen part order."""
        seen = {}
        for part in self.parts:
            seen.setdefault(part.material, None)
        return list(seen)

    @property
    def order_ids(self):
        seen = {}
        for part in self.parts:
            seen.setdefault(part.order_id, None)
        return list(seen)


def problem_to_dict(problem):
    return {
        "problem_id": problem.problem_id,
        "rotation": problem.rotation,
        "start_min": problem.start_min,
        "initial_material": problem.initial_material,
        "machine": {
            **asdict(problem.machine),
            "cut_speed_mm_per_min": {
                str(k): v
                for k, v in problem.machine.cut_speed_mm_per_min.items()
            },
        },
        "parts": [asdict(p) for p in problem.parts],
        "stock": [asdict(s) for s in problem.stock],
    }


def problem_from_dict(data):
    machine = dict(data["machine"])
    machine["cut_speed_mm_per_min"] = {
        float(k): float(v)
        for k, v in machine["cut_speed_mm_per_min"].items()
    }
    machine["min_offcut"] = tuple(machine["min_offcut"])
    return PlanningProblem(
        problem_id=data["problem_id"],
        rotation=data["rotation"],
        start_min=data.get("start_min", 0.0),
        initial_material=tuple(data["initial_material"]) if data.get("initial_material") else None,
        machine=Machine(**machine),
        parts=tuple(PlanPart(**p) for p in data["parts"]),
        stock=tuple(StockItem(**s) for s in data["stock"]),
    )


def save_problems(problems, path):
    """Save planning problems to JSON (schema planning_v1)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "planning_v1",
        "units": {"length": "mm", "time": "min", "price": "per_m2"},
        "problems": [problem_to_dict(p) for p in problems],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_problems(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["schema_version"] != "planning_v1":
        raise ValueError("Unsupported planning schema version")
    return [problem_from_dict(p) for p in payload["problems"]]
