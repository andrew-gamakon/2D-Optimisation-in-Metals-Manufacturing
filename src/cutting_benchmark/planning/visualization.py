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


def plot_layouts(problem, plans, max_sheets=6, first_sheet=0, path=None):
    """Sheet layouts, one row per method.

    Parts: green = on time, red = late (labelled in the legend);
    hatched = certified order. Dashed stock outline = inventory offcut.
    Striped grey = reusable remnant kept for stock.
    """
    apply_style()
    stock = problem.stock
    names = list(plans)
    ncols = max_sheets
    fig, axes = plt.subplots(len(names), ncols, figsize=(2.3 * ncols, 1.75 * len(names) + 0.8),
                             squeeze=False)
    for row, name in zip(axes, names):
        plan = plans[name]
        sheets = plan["sheets"][first_sheet:first_sheet + max_sheets]
        for ax in row:
            ax.set_axis_off()
        row[0].text(-0.08, 0.5, name, transform=row[0].transAxes, rotation=90, ha="right",
                    va="center", fontsize=9, fontweight="bold", color=METHOD_COLORS.get(name, INK))
        for ax, sheet in zip(row, sheets):
            s = stock[sheet["stock"]]
            ax.set_axis_on()
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.add_patch(Rectangle((0, 0), s.width, s.height, facecolor="#f5f5f5", edgecolor=INK_2,
                                   linewidth=1.2, linestyle="--" if s.is_offcut else "-"))
            if sheet["remnant"]:
                rw, rh = sheet["remnant"]
                ax.add_patch(Rectangle((s.width - rw, s.height - rh), rw, rh, facecolor="none",
                                       edgecolor=NEUTRAL, hatch="....", linewidth=0))
            area = 0
            for x, y, w, h, i in sheet["placements"]:
                part = problem.parts[i]
                late = plan["completion"].get(i, 0) > part.due_min
                ax.add_patch(Rectangle((x, y), w, h, facecolor=CRITICAL if late else GOOD,
                                       alpha=0.75, edgecolor=SURFACE, linewidth=0.8,
                                       hatch="///" if part.requires_cert else None))
                area += w * h
            ax.set_xlim(-20, s.width + 20)
            ax.set_ylim(-20, s.height + 20)
            ax.set_aspect("equal")
            ax.set_title(f"{s.stock_id} · {s.grade} {s.thickness:g}mm · {s.heat_id.split('-')[-1]}\n"
                         f"{'offcut · ' if s.is_offcut else ''}{area / (s.width * s.height):.0%} used",
                         fontsize=7, fontweight="normal", color=INK_2)
        more = len(plan["sheets"]) - first_sheet - len(sheets)
        if more > 0:
            row[-1].text(1.02, 0.5, f"+{more}\nmore", fontsize=8,
                         color=INK_2, transform=row[-1].transAxes, va="center")
    handles = [
        Patch(facecolor=GOOD, alpha=0.75, label="part on time"),
        Patch(facecolor=CRITICAL, alpha=0.75, label="part late"),
        Patch(facecolor="white", edgecolor=INK_2, hatch="///", label="certified order"),
        Patch(facecolor="white", edgecolor=INK_2, linestyle="--", label="inventory offcut stock"),
        Patch(facecolor="white", edgecolor=NEUTRAL, hatch="....", label="reusable remnant"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Cutting layouts (sheets {first_sheet + 1}–{first_sheet + max_sheets} in cutting order)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0.02, 0.05, 0.97, 0.97))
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
                    edgecolor=CRITICAL if late else SURFACE, linewidth=1.6 if late else 1)
    dues = sorted({p.due_min / 60 for p in problem.parts})
    ax.scatter(dues, [-0.75] * len(dues), marker="|", s=80, color=INK_2)
    ax.text(0, -0.75, "order due times ", ha="right", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.4, -1.2)
    ax.set_xlabel("hours from shift start")
    ax.grid(axis="y", visible=False)
    handles = [Patch(color=MATERIAL_COLORS[i % 3], label=f"{g} {t:g}mm") for i, (g, t) in enumerate(materials)]
    handles.append(Patch(facecolor="white", edgecolor=CRITICAL, linewidth=1.6, label="sheet has a late part"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Cutting-machine schedule (gaps = material changeovers)", loc="left")
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- a day with changing orders

POLICY_COLORS = {
    "full budget": "#257de0",            # blue
    "target: raw angle": "#f47230",      # orange
    "target: Beta-CDF p": "#00b894",     # aqua
    "target: TrueNorth p": "#f2a600",    # yellow
    "target: reference z": "#6a4ce2",    # violet
    "greedy re-plan": NEUTRAL,
}
SCORE_LABELS = {
    "angle": "raw HFF angle θ (rad)",
    "uniform_sphere": "ln p, Beta-CDF null",
    "truenorth": "ln p, TrueNorth null",
    "reference_z": "reference z (empirical null)",
}
# What a calibrated score reads for random plans: median, and best of 40.
IDEAL = {
    "uniform_sphere": (np.log(0.5), np.log(1 / 41)),
    "truenorth": (np.log(0.5), np.log(1 / 41)),
    "reference_z": (0.0, -2.25),  # E[min of 40 standard normals]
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


def plot_null_calibration(calibration_df, path=None):
    """Random plans scored at every re-plan: a calibrated score stays flat."""
    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    t = calibration_df.time_min / 60
    for ax, score in zip(axes, SCORES_ORDER):
        for stat, color, label in [("median", "#257de0", "median random plan"),
                                   ("best", "#f47230", "best of 40 random plans")]:
            col = f"{score}_{stat}"
            ax.scatter(t, calibration_df[col], s=14, color=color, alpha=0.35, edgecolor="none")
            mean = calibration_df.assign(h=(t * 2).round() / 2).groupby("h")[col].median()
            ax.plot(mean.index, mean.values, color=color, label=label)
        if score in IDEAL:
            for v in IDEAL[score]:
                ax.axhline(v, color=INK_2, linestyle="--", linewidth=1)
            ax.text(0.99, 0.02, "dashed = ideal", transform=ax.transAxes, ha="right",
                    fontsize=7, color=INK_2)
        ax.set_title(SCORE_LABELS[score], loc="left", fontsize=10)
        ax.set_xlabel("hours into the shift")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("Random plans at every re-plan — a score that means the same at every m stays flat",
                 x=0.01, ha="left", fontsize=10, color=INK_2)
    fig.tight_layout()
    return _save(fig, path)


SCORES_ORDER = ("angle", "uniform_sphere", "truenorth", "reference_z")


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
