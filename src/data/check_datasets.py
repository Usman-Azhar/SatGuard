"""Sanity-check every synthetic dataset before modeling.

Loads the CSVs under data/synth/<name>/ and asserts the project rules:
file presence, event coverage, the replay hold-out setup, and that the
noise variants of the test set share events but differ in telemetry.

Run from the repo root:
    python -m src.data.check_datasets
"""
import os

import numpy as np
import pandas as pd

from config import CLASSES, DATASETS, SYNTH_DIR
from src.data import simulator


def dataset_dir(name):
    """Folder holding one dataset's CSV files."""
    return os.path.join(SYNTH_DIR, name)


def load(name, filename):
    """Read one CSV from a dataset folder."""
    return pd.read_csv(os.path.join(dataset_dir(name), filename))


def check_files_exist(name):
    """Rule 1: telemetry, commands and events CSVs all exist."""
    for filename in ["telemetry.csv", "commands.csv", "events.csv"]:
        path = os.path.join(dataset_dir(name), filename)
        assert os.path.isfile(path), f"{name}: missing file {path}"


def check_twin_clean_empty():
    """Rule 2: the clean digital twin has no injected events."""
    events = load("twin_clean", "events.csv")
    assert len(events) == 0, f"twin_clean: expected 0 events, found {len(events)}"


def check_all_kinds_present(name):
    """Rule 3: every event kind appears at least once."""
    kinds = set(load(name, "events.csv")["kind"])
    missing = set(simulator.EVENTS) - kinds
    assert not missing, f"{name}: missing event kinds {sorted(missing)}"


def check_no_replay(name):
    """Rule 4: nothing labelled replay, in events or in commands."""
    event_kinds = set(load(name, "events.csv")["kind"])
    assert "replay" not in event_kinds, f"{name}: found replay in events.csv"

    command_labels = set(load(name, "commands.csv")["label"])
    assert "attack_replay" not in command_labels, f"{name}: found attack_replay commands"


def check_replay_only():
    """Rule 5: the replay-only test set has replay events and nothing else."""
    kinds = set(load("test_replay", "events.csv")["kind"])
    assert kinds == {"replay"}, f"test_replay: expected only replay, found {sorted(kinds)}"


def check_noise_variants():
    """Rule 6: test/test_noise2/test_noise3 share events but differ in v1."""
    base = load("test", "events.csv")
    for other in ["test_noise2", "test_noise3"]:
        events = load(other, "events.csv")
        assert base.equals(events), f"test and {other}: events.csv differ"

    v1 = load("test", "telemetry.csv")["v1"].to_numpy()
    for other in ["test_noise2", "test_noise3"]:
        other_v1 = load(other, "telemetry.csv")["v1"].to_numpy()
        assert len(v1) == len(other_v1), f"test and {other}: telemetry lengths differ"
        assert not np.array_equal(v1, other_v1), f"test and {other}: v1 values look identical"


def label_counts(name):
    """Count telemetry rows per class label, in the official class order."""
    counts = load(name, "telemetry.csv")["label"].value_counts()
    return counts.reindex(CLASSES, fill_value=0)


def print_label_table(counts_by_name):
    """Print a simple aligned table of label counts for every dataset."""
    name_width = max(len(name) for name in counts_by_name) + 2
    col_width = max(len(label) for label in CLASSES) + 2
    header = "dataset".ljust(name_width) + "".join(c.rjust(col_width) for c in CLASSES)
    print(header)
    for name, counts in counts_by_name.items():
        row = name.ljust(name_width) + "".join(str(counts[c]).rjust(col_width) for c in CLASSES)
        print(row)


def main():
    """Run every check, then print label counts and a success line."""
    # Rule 1 applies to every dataset.
    for name in DATASETS:
        check_files_exist(name)

    check_twin_clean_empty()
    for name in ["train_all", "val", "test"]:
        check_all_kinds_present(name)
    for name in ["train_noreplay", "val_noreplay"]:
        check_no_replay(name)
    check_replay_only()
    check_noise_variants()

    # Summary table of how many telemetry rows each class has.
    counts_by_name = {name: label_counts(name) for name in DATASETS}
    print_label_table(counts_by_name)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
