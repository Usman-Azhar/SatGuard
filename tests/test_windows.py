"""Check the window-cutting and labelling logic on the train_all dataset."""
import os
import sys

import pandas as pd

# Make the repo root importable no matter where pytest is started from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import DT, SYNTH_DIR, WINDOW_STEPS
from src.data.make_windows import build_windows

FOLDER = os.path.join(SYNTH_DIR, "train_all")
TELEMETRY = pd.read_csv(os.path.join(FOLDER, "telemetry.csv"))
EVENTS = pd.read_csv(os.path.join(FOLDER, "events.csv"))
WINDOWS = build_windows("train_all")


def test_window_count():
    """(a) There is one window per full group of WINDOW_STEPS telemetry rows."""
    assert len(WINDOWS) == len(TELEMETRY) // WINDOW_STEPS


def test_every_event_has_a_matching_window():
    """(b) Each event has a same-class window touching its padded time range."""
    pad = WINDOW_STEPS * DT
    for _, event in EVENTS.iterrows():
        start = event["start_time"] - pad
        end = event["end_time"]
        same_class = WINDOWS["label"] == event["class"]
        touching = same_class & (WINDOWS["start_time"] < end) & (WINDOWS["end_time"] > start)
        assert touching.any(), (
            f"event {event['kind']} [{start}, {end}) has no {event['class']} window"
        )


def test_is_event_matches_label():
    """(c) is_event is 1 exactly when the label is not normal."""
    expected = (WINDOWS["label"] != "normal").astype(int)
    assert WINDOWS["is_event"].equals(expected)
