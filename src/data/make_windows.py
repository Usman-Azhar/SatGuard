"""Cut a telemetry stream into fixed windows and give each a label.

A window is WINDOW_STEPS rows (30 * 10 s = 5 minutes). Window w covers
times from w*WINDOW_STEPS*DT (inclusive) to (w+1)*WINDOW_STEPS*DT (exclusive).
An incomplete final window is dropped.

Rule 1: a window takes the class of the event that overlaps it by at least
10 steps; the biggest overlap wins (first event breaks ties).
Rule 2: a still-normal window takes the most frequent non-normal command
label among the commands sent inside it.

Run from the repo root:
    python -m src.data.make_windows --dataset train_all
    python -m src.data.make_windows --all
"""
import argparse
import os

import pandas as pd

from config import DATASETS, DT, PROC_DIR, SYNTH_DIR, WINDOW_STEPS


def cut_windows(telemetry):
    """Return one row per full window with its id and start/end times."""
    step = WINDOW_STEPS * DT             # seconds covered by one window
    n_windows = len(telemetry) // WINDOW_STEPS

    rows = []
    for w in range(n_windows):
        start = w * step
        rows.append({
            "window_id": w,
            "start_time": start,
            "end_time": start + step,    # exclusive end of this window
        })

    columns = ["window_id", "start_time", "end_time"]
    return pd.DataFrame(rows, columns=columns)


def label_windows(windows, events):
    """Rule 1: label each window by the event it overlaps most (>= 10 steps)."""
    labels = []
    for _, window in windows.iterrows():
        best_label = "normal"
        best_overlap = 0.0

        for _, event in events.iterrows():
            # Real overlap between the two time ranges (in seconds).
            overlap_sec = min(window["end_time"], event["end_time"]) - max(
                window["start_time"], event["start_time"]
            )
            overlap_steps = max(0.0, overlap_sec) / DT

            # Need at least 10 steps, and a bigger overlap replaces the old pick.
            if overlap_steps >= 10 and overlap_steps > best_overlap:
                best_label = event["class"]
                best_overlap = overlap_steps

        labels.append(best_label)

    labelled = windows.copy()
    labelled["label"] = labels
    labelled["is_event"] = (labelled["label"] != "normal").astype(int)
    return labelled


def label_from_commands(windows, commands):
    """Rule 2: fill still-normal windows from non-normal commands inside them."""
    labelled = windows.copy()
    for idx, window in labelled.iterrows():
        if window["label"] != "normal":
            continue                          # already labelled by an event

        inside = commands[
            (commands["time"] >= window["start_time"])
            & (commands["time"] < window["end_time"])
        ]
        bad = inside[inside["label"] != "normal"]
        if len(bad) > 0:
            labelled.at[idx, "label"] = bad["label"].value_counts().idxmax()

    # Keep is_event in step with the final labels.
    labelled["is_event"] = (labelled["label"] != "normal").astype(int)
    return labelled


def build_windows(name):
    """Read one dataset, cut and label its windows, and save windows.csv."""
    folder = os.path.join(SYNTH_DIR, name)
    telemetry = pd.read_csv(os.path.join(folder, "telemetry.csv"))
    commands = pd.read_csv(os.path.join(folder, "commands.csv"))
    events = pd.read_csv(os.path.join(folder, "events.csv"))

    windows = cut_windows(telemetry)
    windows = label_windows(windows, events)
    windows = label_from_commands(windows, commands)

    out_dir = os.path.join(PROC_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    windows.to_csv(os.path.join(out_dir, "windows.csv"), index=False)
    return windows


def main():
    """Build windows for one dataset or all of them, printing label counts."""
    parser = argparse.ArgumentParser(description="Cut telemetry into windows.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--dataset", help="dataset name under data/synth/")
    choice.add_argument("--all", action="store_true", help="process every dataset")
    args = parser.parse_args()

    names = list(DATASETS) if args.all else [args.dataset]
    for name in names:
        windows = build_windows(name)
        print(f"{name}: windows={len(windows)}")
        print(windows["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
