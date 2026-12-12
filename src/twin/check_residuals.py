"""Check that twin residuals separate faults/attacks from normal data.

For the 'test' dataset, compute mean absolute residual per class and channel,
then express each value as a ratio to the normal row. A ratio well above 1
means the twin struggles on that class, i.e. the anomaly is visible.

Run from the repo root:
    python -m src.twin.check_residuals
"""
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")           # draw without opening a window
import matplotlib.pyplot as plt  # noqa: E402

from config import CLASSES, FIG_DIR, PROC_DIR, SYNTH_DIR

CHANNELS = ["r1", "r2", "r3", "r4"]
THRESHOLD = 2.0                 # ratio that counts as clearly abnormal


def load_test_tables():
    """Load test telemetry (for labels) and its residuals."""
    telemetry = pd.read_csv(os.path.join(SYNTH_DIR, "test", "telemetry.csv"))
    residuals = pd.read_csv(os.path.join(PROC_DIR, "test", "residuals.csv"))
    return telemetry[["label"]], residuals[CHANNELS]


def ratio_table():
    """Mean absolute residual per class/channel, divided by the normal row."""
    labels, residuals = load_test_tables()

    # Mean absolute residual for every class and channel.
    mean_abs = residuals.abs().groupby(labels["label"]).mean()
    mean_abs = mean_abs.reindex(CLASSES)

    # Divide each row by the normal row so normal becomes 1.0.
    return mean_abs.div(mean_abs.loc["normal"])


def plot_table(ratio):
    """Grouped bar chart of residual ratios, one group per class."""
    classes = [c for c in CLASSES if c != "normal"]
    x = range(len(classes))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, channel in enumerate(CHANNELS):
        values = [ratio.loc[c, channel] for c in classes]
        ax.bar([v + i * width for v in x], values, width, label=channel)

    ax.axhline(THRESHOLD, color="k", linestyle="--", linewidth=0.8)
    ax.set_xticks([v + 1.5 * width for v in x])
    ax.set_xticklabels(classes, rotation=25, ha="right")
    ax.set_ylabel("mean |residual| relative to normal")
    ax.set_title("Twin residual ratio by class (dashed line = 2x normal)")
    ax.legend()
    fig.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "twin_residuals.png"), dpi=130)
    plt.close(fig)


def main():
    """Print the ratio table, save the chart and check the key classes."""
    ratio = ratio_table()
    print(ratio.round(2).to_string())

    plot_table(ratio)

    # Each fault/attack class we expect to detect must react somewhere.
    for cls in ["fault_freeze_offset", "fault_battery_thermal", "attack_fdi"]:
        best = ratio.loc[cls].max()
        assert best > THRESHOLD, f"{cls}: best ratio {best:.2f} is not above {THRESHOLD}"

    print("CHECKS PASSED")


if __name__ == "__main__":
    main()
