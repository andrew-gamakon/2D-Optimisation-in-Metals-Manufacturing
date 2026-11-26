"""Draw the 'day with changing orders' figures from saved results.

Run scripts/run_shift_experiment.py first.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd  # noqa: E402

from cutting_benchmark.planning import visualization as viz  # noqa: E402

RESULTS = Path("results/planning")
FIGURES = Path("docs/figures/planning")

checkpoints = pd.read_csv(RESULTS / "shift_checkpoints.csv")
outcomes = pd.read_csv(RESULTS / "shift_outcomes.csv")
calibration = pd.read_csv(RESULTS / "shift_calibration.csv")

viz.plot_shift_dimensions(checkpoints, FIGURES / "09_shift_dimensions.png")
viz.plot_null_calibration(calibration, FIGURES / "10_null_calibration.png")
viz.plot_policy_generations(checkpoints, FIGURES / "11_policy_generations.png")
viz.plot_policy_outcomes(outcomes, FIGURES / "12_policy_outcomes.png")
print(f"figures written to {FIGURES}")
