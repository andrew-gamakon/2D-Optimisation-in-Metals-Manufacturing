"""Figures for material-aware planning and the HFF comparison.

Every function returns a matplotlib Figure and optionally saves it.
Colours follow fixed roles: methods keep the same colour in every
figure, materials use the first categorical slots, and on-time/late use
the reserved status colours, always with a text label or hatch as well.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from cutting_benchmark.planning.experiments import JUDGED

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"
SURFACE = "#ffffff"

# Methods: fixed colour per entity, never by rank.
METHOD_COLORS = {
    "greedy rule": NEUTRAL,
    "single-objective (cost)": "#00b894",  # aqua
    "weighted sum": "#f47230",  # orange
    "HFF-TrueNorth": "#257de0",  # blue
}
MATERIAL_COLORS = ["#257de0", "#f47230", "#00b894"]
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

PRETTY = {
    "full_sheets": "full sheets",
    "material_cost": "material cost",
    "scrap_m2": "scrap (m²)",
    "offcuts_left_unused": "offcuts left unused",
    "changeovers": "changeovers",
    "heat_mixes": "heat mixes (traceability)",
    "makespan_h": "makespan (h)",
    "weighted_tardiness_h": "weighted tardiness (h)",
    "late_orders": "late orders",
}


def apply_style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2,
            "font.size": 9,
        }
    )


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches="tight")
    return fig


def _method_legend(ax, methods, **kw):
    handles = [Patch(color=METHOD_COLORS[m], label=m) for m in methods]
    ax.legend(handles=handles, **kw)


# ---------------------------------------------------------------- headline


def plot_regret_by_mode(regret_frames, path=None):
    """Headline: mean and worst-case regret per method, per objective setting.

    regret_frames: {label: normalised_regret DataFrame}, e.g.
    {"10 objectives (aggregate)": ..., "18-38 objectives (per order)": ...}.
    """
    apply_style()
    labels = list(regret_frames)
    methods = [m for m in METHOD_COLORS if m in regret_frames[labels[0]]["method"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    width = 0.8 / len(methods)
    for ax, metric, title in zip(
        axes,
        ["mean_regret", "worst_regret"],
        ["Average regret across objectives", "Worst-case regret (weakest objective)"],
    ):
        for k, m in enumerate(methods):
            vals = [
                regret_frames[lab].loc[lambda d: d.method == m, metric].mean()
                for lab in labels
            ]
            x = np.arange(len(labels)) + (k - (len(methods) - 1) / 2) * width
            bars = ax.bar(x, vals, width * 0.92, color=METHOD_COLORS[m], label=m)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7, color=INK_2)
        ax.set_xticks(np.arange(len(labels)), labels)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("normalised regret (0 = best any method reached)")
    _method_legend(axes[1], methods, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Lower is better: how far each method's plan is from the best per objective",
                 x=0.01, ha="left", fontsize=10, color=INK_2)
    fig.tight_layout()
    return _save(fig, path)


def plot_regret_heatmap(regret_df, title="", path=None):
    """Methods x objectives, mean regret, one-hue sequential scale."""
    apply_style()
    from matplotlib.colors import LinearSegmentedColormap

    methods = [m for m in METHOD_COLORS if m in regret_df["method"].unique()]
    M = np.array([
        [regret_df.loc[regret_df.method == m, f"regret_{o}"].mean() for o in JUDGED]
        for m in methods
    ])
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(methods) + 1.6))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(JUDGED)), [PRETTY[o] for o in JUDGED], rotation=30, ha="right")
    ax.set_yticks(range(len(methods)), methods)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(methods)):
        for j in range(len(JUDGED)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if M[i, j] > 0.55 else INK)
    ax.set_xticks(np.arange(-0.5, len(JUDGED)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(methods)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("mean regret (lower is better)")
    cb.outline.set_visible(False)
    ax.set_title(title or "Where each method gives ground", loc="left")
    fig.tight_layout()
    return _save(fig, path)


def plot_objective_profile(df_one_problem, path=None):
    """Dot plot for one instance: each objective scaled 0 (best) to 1 (worst)."""
    apply_style()
    methods = [m for m in METHOD_COLORS if m in df_one_problem["method"].unique()]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(JUDGED) + 1.2))
    for j, o in enumerate(JUDGED):
        vals = df_one_problem.set_index("method")[o]
        lo, hi = vals.min(), vals.max()
        ax.hlines(j, 0, 1, color=GRID, linewidth=1, zorder=0)
        for k, m in enumerate(methods):
            v = 0.0 if hi == lo else (vals[m] - lo) / (hi - lo)
            ax.scatter(v, j + (k - (len(methods) - 1) / 2) * 0.13, s=60,
                       color=METHOD_COLORS[m], edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.text(1.03, j, f"{lo:,.4g} – {hi:,.4g}" if hi < 1000 else f"{lo:,.0f} – {hi:,.0f}", va="center", fontsize=7, color=INK_2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(JUDGED)), [PRETTY[o] for o in JUDGED])
    ax.invert_yaxis()
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0, 0.5, 1], ["best", "", "worst"])
    ax.grid(axis="y", visible=False)
    _method_legend(ax, methods, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=len(methods))
    ax.set_title(f"Objective profile — {df_one_problem['problem_id'].iloc[0]}", loc="left")
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- search


def plot_tradeoff(result, others, x="material_cost", y="weighted_tardiness_h", path=None):
    """Final HFF population on two objectives, coloured by HFF angle.

    others: {method: objectives dict} plotted as labelled markers.
    """
    apply_style()
    from matplotlib.colors import LinearSegmentedColormap

    pop = result["population_objectives"]
    theta = np.array(result["population_scores"])
    cmap = LinearSegmentedColormap.from_list("blue_r", BLUE_RAMP[::-1])
    fig, ax = plt.subplots(figsize=(7, 4.6))
    sc = ax.scatter([p[x] for p in pop], [p[y] for p in pop], c=theta, cmap=cmap, s=42,
                    edgecolor=SURFACE, linewidth=1, zorder=2)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.01)
    cb.set_label("HFF-TrueNorth angle θ (lower = closer to ideal)")
    cb.outline.set_visible(False)
    for name, obj in others.items():
        ax.scatter(obj[x], obj[y], s=150, marker="D", color=METHOD_COLORS[name],
                   edgecolor=INK, linewidth=1, zorder=4)
        ax.annotate(name, (obj[x], obj[y]), xytext=(7, 6), textcoords="offset points",
                    fontsize=8, color=INK)
    ax.margins(x=0.12, y=0.08)
    ax.set_xlabel(PRETTY[x])
    ax.set_ylabel(PRETTY[y])
    ax.set_title("HFF's final population: every plan scored by one angle", loc="left")
    fig.tight_layout()
    return _save(fig, path)


def plot_convergence(results, keys=("material_cost", "weighted_tardiness_h", "heat_mixes", "scrap_m2"),
                     baseline=None, path=None):
    """Best plan per generation, small multiples, one line per method."""
    apply_style()
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3))
    for ax, key in zip(axes, keys):
        for name, res in results.items():
            if not res.get("history"):
                continue
            ax.plot([h["generation"] for h in res["history"]], [h[key] for h in res["history"]],
                    color=METHOD_COLORS[name], label=name)
        if baseline is not None:
            ax.axhline(baseline[key], color=NEUTRAL, linestyle="--", linewidth=1.2, label="greedy rule")
        ax.set_title(PRETTY[key], loc="left")
        ax.set_xlabel("generation")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    return _save(fig, path)


def plot_hff_geometry(path=None):
    """How TrueNorth scores plans, shown for two normalised objectives.

    After min-max normalisation the ideal plan is the origin. TrueNorth
    angle is arccos(1 - |x|^2 / m), so equal-angle contours are arcs
    around the ideal: closer to (0, 0) in every objective = better.
    """
    apply_style()
    from matplotlib.colors import LinearSegmentedColormap

    rng = np.random.default_rng(3)
    t = rng.uniform(0, np.pi / 2, 60)
    r = rng.uniform(0.35, 1.0, 60)
    pts = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, 0.05, (60, 2))
    pts = np.clip(pts, 0, 1)
    m = 2
    theta = np.degrees(np.arccos(np.clip(1 - (pts ** 2).sum(1) / m, 0, 1)))
    cmap = LinearSegmentedColormap.from_list("blue_r", BLUE_RAMP[::-1])

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    g = np.linspace(0, 1, 200)
    X, Y = np.meshgrid(g, g)
    Z = np.degrees(np.arccos(np.clip(1 - (X ** 2 + Y ** 2) / m, 0, 1)))
    cs = ax.contour(X, Y, Z, levels=[20, 40, 60, 80], colors=NEUTRAL, linewidths=1)
    ax.clabel(cs, fmt="θ=%d°", fontsize=7)
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=theta, cmap=cmap, s=40, edgecolor=SURFACE, zorder=3)
    best = theta.argmin()
    ax.scatter(*pts[best], s=180, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=4)
    ax.annotate("chosen plan", pts[best], xytext=(12, -14), textcoords="offset points", fontsize=8)
    ax.scatter(0, 0, marker="*", s=220, color=INK, zorder=5, clip_on=False)
    ax.annotate("ideal (every objective at\npopulation best) = TrueNorth", (0, 0),
                xytext=(14, 10), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("objective 1, min-max normalised (e.g. cost)")
    ax.set_ylabel("objective 2, normalised (e.g. lateness)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("angle θ to TrueNorth (°)")
    cb.outline.set_visible(False)
    ax.set_title("HFF-TrueNorth in two dimensions", loc="left")
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- plans


def plan_sheets(problem, plan):
    """A plan's sheets in the same plain form as day_record, for drawing."""
    out = []
    for k, sheet in enumerate(plan["sheets"]):
        st = problem.stock[sheet["stock"]]
        parts = []
        for x, y, w, h, i in sheet["placements"]:
            p = problem.parts[i]
            parts.append({"x": x, "y": y, "w": w, "h": h, "part_id": p.part_id,
                          "late": plan["completion"][i] > p.due_min, "certified": p.requires_cert})
        rem = sheet["remnant"]
        area = st.width * st.height
        out.append({
            "sequence": k + 1, "start_min": sheet["start_min"], "end_min": sheet["end_min"],
            "stock": {"id": st.stock_id, "width": st.width, "height": st.height, "grade": st.grade,
                      "thickness": st.thickness, "heat": st.heat_id, "offcut": st.is_offcut},
            "parts": parts, "remnant": list(rem) if rem else None,
            "waste_pct": 100.0 * (area - sum(p["w"] * p["h"] for p in parts)
                                  - (rem[0] * rem[1] if rem else 0)) / area,
            "late_parts": sum(p["late"] for p in parts),
        })
    return out


def plot_layouts(problem, plans, max_sheets=6, first_sheet=0, path=None):
    """Sheet layouts in cutting order, one row per method.

    Red is waste, light blue is a part, a thick dark outline marks a part
    finishing after its order's due time.
    """
    apply_style()
    names = list(plans)
    fig, axes = plt.subplots(len(names), max_sheets, figsize=(2.3 * max_sheets, 1.9 * len(names) + 0.9),
                             squeeze=False)
    for row, name in zip(axes, names):
        for ax in row:
            ax.set_axis_off()
        row[0].text(-0.08, 0.5, name, transform=row[0].transAxes, rotation=90, ha="right",
                    va="center", fontsize=9, fontweight="bold", color=METHOD_COLORS.get(name, INK))
        all_sheets = plan_sheets(problem, plans[name])
        shown = all_sheets[first_sheet:first_sheet + max_sheets]
        for ax, sh in zip(row, shown):
            _draw_sheet(ax, sh)
            st = sh["stock"]
            ax.set_title(f"#{sh['sequence']} · cut {sh['start_min'] / 60:.1f}–{sh['end_min'] / 60:.1f} h\n"
                         f"{st['grade']} {st['thickness']:g}mm · waste {sh['waste_pct']:.0f}% · "
                         f"{sh['late_parts']}/{len(sh['parts'])} late", fontsize=6.3, color=INK_2, pad=2)
        more = len(all_sheets) - first_sheet - len(shown)
        if more > 0:
            row[-1].text(1.02, 0.5, f"+{more}\nmore", fontsize=8, color=INK_2,
                         transform=row[-1].transAxes, va="center")
    _sheet_legend(fig, y=-0.06)
    n_shown = len(plan_sheets(problem, next(iter(plans.values())))[first_sheet:first_sheet + max_sheets])
    fig.suptitle(f"Cutting layouts: sheets {first_sheet + 1}–{first_sheet + n_shown} in cutting order "
                 f"(one plan per row, made at time 0 with all orders known)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0.02, 0.06, 0.97, 0.97))
    return _save(fig, path)


def plot_schedule(problem, plans, path=None):
    """Machine Gantt per method: sheets coloured by material, red-edged if late."""
    apply_style()
    materials = problem.materials
    names = list(plans)
    fig, ax = plt.subplots(figsize=(12, 0.7 * len(names) + 1.6))
    for r, name in enumerate(names):
        plan = plans[name]
        for sheet in plan["sheets"]:
            late = any(plan["completion"][p[4]] > problem.parts[p[4]].due_min
                       for p in sheet["placements"])
            ax.barh(r, (sheet["end_min"] - sheet["start_min"]) / 60, left=sheet["start_min"] / 60,
                    height=0.6, color=MATERIAL_COLORS[materials.index(sheet["material"]) % 3],
                    edgecolor="#f18a59" if late else SURFACE, linewidth=2.2 if late else 1)
    dues = sorted({p.due_min / 60 for p in problem.parts})
    ax.scatter(dues, [-0.75] * len(dues), marker="|", s=80, color=INK_2)
    ax.text(0, -0.75, "order due times ", ha="right", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.4, -1.2)
    ax.set_xlabel("hours from shift start")
    ax.grid(axis="y", visible=False)
    handles = [Patch(color=MATERIAL_COLORS[i % 3], label=f"{g} {t:g}mm") for i, (g, t) in enumerate(materials)]
    handles.append(Patch(facecolor="white", edgecolor="#f18a59", linewidth=2.2, label="sheet has a part finishing late"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Cutting-machine schedule (gaps = material changeovers)", loc="left")
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- a day with changing orders

POLICY_COLORS = {
    "full budget": "#257de0",            # blue
    "target: raw angle": "#f47230",      # orange
    "target: reference z": "#6a4ce2",    # violet
    "greedy re-plan": NEUTRAL,
}
SCORE_LABELS = {
    "angle": "raw HFF angle θ (rad)",
    "reference_z": "reference z (empirical null)",
}



def plot_shift_dimensions(checkpoints_df, path=None):
    """How many objectives the planner faces through the shift."""
    apply_style()
    df = checkpoints_df[checkpoints_df.policy == "full budget"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for col, color, label in [("n_objectives", "#257de0", "all objectives (m)"),
                              ("m_informative", "#f47230", "informative objectives")]:
        for _, g in df.groupby("seed"):
            ax.plot(g.checkpoint_min / 60, g[col], color=color, alpha=0.25, linewidth=1)
        mean = df.groupby("checkpoint_min")[col].mean()
        ax.plot(mean.index / 60, mean.values, color=color, linewidth=2.5, label=label, marker="o",
                markersize=5, markeredgecolor=SURFACE)
    for h in (1, 2, 3, 4):
        ax.axvline(h, color=GRID, linewidth=1, zorder=0)
    ax.text(2.5, ax.get_ylim()[1] * 0.97, "new orders arrive every hour", ha="center", va="top",
            fontsize=8, color=INK_2)
    ax.set_xlabel("hours into the shift")
    ax.set_ylabel("objectives at re-plan")
    ax.legend(loc="upper right")
    ax.set_title("The problem's dimension changes all day", loc="left")
    fig.tight_layout()
    return _save(fig, path)




def plot_policy_outcomes(outcomes_df, path=None,
                         metrics=("evaluations", "weighted_tardiness_h", "late_orders", "material_cost")):
    """End-of-day results per stopping policy (bars = mean, dots = seeds)."""
    apply_style()
    pretty = {"evaluations": "plans evaluated (compute)", **PRETTY}
    policies = [p for p in POLICY_COLORS if p in set(outcomes_df.policy)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 0.42 * len(policies) + 1.6),
                             sharey=True)
    for ax, metric in zip(axes, metrics):
        for i, p in enumerate(policies):
            vals = outcomes_df.loc[outcomes_df.policy == p, metric]
            ax.barh(i, vals.mean(), color=POLICY_COLORS[p], height=0.7)
            ax.scatter(vals, [i] * len(vals), s=12, color=INK, zorder=3, alpha=0.6)
            ax.text(vals.mean(), i, f" {vals.mean():,.0f}" if vals.mean() > 50 else f" {vals.mean():.1f}",
                    va="center", fontsize=7, color=INK_2)
        ax.set_title(pretty.get(metric, metric), loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(policies)), policies)
    axes[0].invert_yaxis()
    fig.suptitle("End of shift: what each re-planning policy cost and delivered (lower is better)",
                 x=0.01, ha="left", fontsize=10, color=INK_2)
    fig.tight_layout()
    return _save(fig, path)


def plot_policy_generations(checkpoints_df, path=None):
    """Search effort per re-plan for each target-based policy."""
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for p, color in POLICY_COLORS.items():
        if p == "greedy re-plan" or p not in set(checkpoints_df.policy):
            continue
        g = checkpoints_df[checkpoints_df.policy == p].groupby("checkpoint_min")["generations"].mean()
        ax.plot(g.index / 60, g.values, color=color, label=p, marker="o", markersize=5,
                markeredgecolor=SURFACE)
    ax.set_xlabel("hours into the shift")
    ax.set_ylabel("generations used (mean over seeds)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Search effort per re-plan under a target fixed at the start of the day", loc="left")
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- the day, sheet by sheet

WASTE = "#dc3c3d"          # red: material cut away and not kept
PART = "#9dc8f7"           # light blue: a placed part
LATE_EDGE = INK            # thick dark outline: part finishes after its due time


def _replan_colors(record):
    """One colour per re-plan, light (early) to dark (late) on the blue ramp."""
    replans = sorted({s["replan_min"] for s in record["sheets"]})
    ramp = BLUE_RAMP[1:]
    return {r: ramp[min(len(ramp) - 1, round(k * (len(ramp) - 1) / max(1, len(replans) - 1)))]
            for k, r in enumerate(replans)}


def _draw_sheet(ax, sheet, band_color=None):
    st = sheet["stock"]
    W, H = st["width"], st["height"]
    ax.add_patch(Rectangle((0, 0), W, H, facecolor=WASTE, alpha=0.55, edgecolor=INK_2,
                           linewidth=1.0, linestyle="--" if st["offcut"] else "-"))
    if sheet["remnant"]:
        rw, rh = sheet["remnant"]
        ax.add_patch(Rectangle((W - rw, H - rh), rw, rh, facecolor=SURFACE, edgecolor=NEUTRAL,
                               hatch="....", linewidth=0.6))
    for p in sheet["parts"]:
        ax.add_patch(Rectangle((p["x"], p["y"]), p["w"], p["h"], facecolor=PART,
                               edgecolor=LATE_EDGE if p["late"] else SURFACE,
                               linewidth=1.8 if p["late"] else 0.6,
                               hatch="///" if p["certified"] else None, zorder=3))
    if band_color:
        ax.add_patch(Rectangle((0, H + 25), W, 70, facecolor=band_color, edgecolor="none",
                               clip_on=False))
    ax.set_xlim(-20, W + 20)
    ax.set_ylim(-20, H + 110)
    ax.set_aspect("equal")
    ax.set_axis_off()


def _sheet_legend(fig, y=-0.02, extra=()):
    handles = [
        Patch(facecolor=PART, edgecolor=SURFACE, label="part"),
        Patch(facecolor=PART, edgecolor=LATE_EDGE, linewidth=1.8,
              label="part finishing after its order's due time"),
        Patch(facecolor=WASTE, alpha=0.55, label="waste (cut away, not kept)"),
        Patch(facecolor=SURFACE, edgecolor=NEUTRAL, hatch="....", label="reusable remnant (kept)"),
        Patch(facecolor=PART, edgecolor=INK_2, hatch="///", label="certified order"),
        Patch(facecolor="none", edgecolor=INK_2, linestyle="--", label="inventory offcut used as stock"),
        *extra,
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, y))


LATE = "#f18a59"            # orange: lateness (kept distinct from red waste)


def plot_day_timeline(record, path=None):
    """The whole shift on one time axis: the machine's sheets, every order's
    arrival, due time and finish (lateness shown as an orange segment), and
    waste per sheet."""
    apply_style()
    sheets, orders = record["sheets"], record["orders"]
    colors = _replan_colors(record)
    n = len(orders)
    fig, (ax, axw) = plt.subplots(2, 1, figsize=(13, 0.19 * n + 4.2), sharex=True,
                                  gridspec_kw={"height_ratios": [0.19 * n + 1.6, 1.3]})
    machine_y = -2.0
    for prev, nxt in zip(sheets, sheets[1:]):
        gap_a, gap_b = prev["end_min"] / 60, nxt["start_min"] / 60
        if gap_b - gap_a > 1e-6:
            same = (prev["stock"]["grade"], prev["stock"]["thickness"]) == \
                   (nxt["stock"]["grade"], nxt["stock"]["thickness"])
            ax.barh(machine_y, gap_b - gap_a, left=gap_a, height=0.7, color=SURFACE,
                    edgecolor=NEUTRAL, hatch="////" if not same else "....", linewidth=0.6)
    for s in sheets:
        a, b = s["start_min"] / 60, s["end_min"] / 60
        ax.barh(machine_y, b - a, left=a, height=1.4, color=colors[s["replan_min"]],
                edgecolor=SURFACE, linewidth=1)
        if s["sequence"] % 5 == 1 or s is sheets[-1]:
            ax.text((a + b) / 2, machine_y - 0.95, f"#{s['sequence']}", ha="center", va="bottom",
                    fontsize=7, color=INK_2)
        axw.bar((a + b) / 2, s["waste_pct"], width=(b - a) * 0.9, color=WASTE, alpha=0.75)
    for i, o in enumerate(orders):
        r, d, f = o["release_min"] / 60, o["due_min"] / 60, o["finish_min"] / 60
        ax.plot([r, d], [i, i], color=NEUTRAL, linewidth=1.2, solid_capstyle="butt")
        ax.plot([r], [i], marker="|", color=NEUTRAL, markersize=6)
        ax.plot([d], [i], marker="|", color=INK_2, markersize=8)
        if f > d:
            ax.plot([d, f], [i, i], color=LATE, linewidth=4, solid_capstyle="butt")
        ax.plot([f], [i], marker="o", markersize=4.5, color=LATE if f > d else INK,
                markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=4)
    for cp in record["checkpoints_min"]:
        for a_ in (ax, axw):
            a_.axvline(cp / 60, color=GRID, linewidth=1.2, zorder=0)
        k = record["orders_arriving"].get(str(float(cp)), 0) or record["orders_arriving"].get(str(cp), 0)
        ax.text(cp / 60 + 0.04, -3.55, f"+{k} orders" if k else "", fontsize=7, color=INK_2,
                va="bottom")
    ax.set_yticks([machine_y] + list(range(n)),
                  ["cutting machine"] + [f"{o['order_id']} ({o['parts']} parts)" for o in orders],
                  fontsize=6.5)
    ax.set_ylim(n, -3.8)
    ax.grid(axis="y", visible=False)
    late_n = sum(o["finish_min"] > o["due_min"] for o in orders)
    ax.set_title(f"The shift on one timeline: {n} orders, {late_n} finished after their due time",
                 loc="left")
    axw.set_ylabel("waste % of sheet")
    axw.set_title("Waste per sheet (red)", loc="left")
    axw.set_xlabel("hours from shift start")
    handles = [Patch(color=c, label=f"sheet laid out at re-plan {r / 60:g} h") for r, c in colors.items()]
    handles += [
        Patch(facecolor=SURFACE, edgecolor=NEUTRAL, hatch="////", label="machine idle: material change (20 min changeover, plus any wait)"),
        Patch(facecolor=SURFACE, edgecolor=NEUTRAL, hatch="....", label="machine idle: waiting for the next re-plan"),
        Line2D([], [], color=GRID, linewidth=1.5, label="hourly re-plan (+ orders arriving)"),
        Line2D([], [], color=NEUTRAL, linewidth=1.2, label="order waiting: arrival → due time"),
        Line2D([], [], color=INK_2, marker="|", linestyle="none", markersize=8, label="due time"),
        Line2D([], [], color=INK, marker="o", linestyle="none", markersize=5, label="finished on time"),
        Line2D([], [], color=LATE, linewidth=4, label="late: due time → finish"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    fig.tight_layout()
    return _save(fig, path)


def plot_day_sheets(record, ncols=8, path=None):
    """Every sheet cut during the shift, in cutting order."""
    apply_style()
    sheets = record["sheets"]
    colors = _replan_colors(record)
    nrows = int(np.ceil(len(sheets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.0 * ncols, 1.55 * nrows + 0.9), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, s in zip(axes.flat, sheets):
        _draw_sheet(ax, s, colors[s["replan_min"]])
        st = s["stock"]
        ax.set_title(f"#{s['sequence']} · {s['start_min'] / 60:.1f}–{s['end_min'] / 60:.1f} h · "
                     f"plan {s['replan_min'] / 60:g} h\n"
                     f"{st['grade']} {st['thickness']:g}mm · waste {s['waste_pct']:.0f}% · "
                     f"{s['late_parts']}/{len(s['parts'])} late",
                     fontsize=6.5, color=INK_2, pad=2)
    extra = [Patch(color=c, label=f"band: laid out at re-plan {r / 60:g} h") for r, c in colors.items()]
    _sheet_legend(fig, y=-0.04, extra=extra[:1] + extra[-1:])
    fig.suptitle("Every sheet cut during the shift, in cutting order", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    return _save(fig, path)
