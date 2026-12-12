"""Check the evaluation metrics on a small toy case with known answers."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

# Make the repo root importable no matter where pytest is started from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.evaluation.metrics import (
    binary_metrics,
    confusion,
    delay_summary,
    detection_delays,
    false_alarm_rate,
    per_class_metrics,
)

CLASSES = ["normal", "A", "B"]
Y_TRUE = ["normal", "normal", "normal", "normal", "A", "A", "B", "B"]
Y_PRED = ["normal", "normal", "A", "normal", "A", "normal", "B", "B"]


def test_confusion_counts():
    """Each row counts the predictions for one true class."""
    table = confusion(Y_TRUE, Y_PRED, CLASSES)
    assert table.loc["normal"].tolist() == [3, 1, 0]
    assert table.loc["A"].tolist() == [1, 1, 0]
    assert table.loc["B"].tolist() == [0, 0, 2]


def test_per_class_metrics():
    """Precision, recall and F1 match the hand-worked values."""
    result = per_class_metrics(Y_TRUE, Y_PRED, CLASSES)

    for name, expected in [("normal", 0.75), ("A", 0.5), ("B", 1.0)]:
        row = result[result["class"] == name].iloc[0]
        assert row["precision"] == pytest.approx(expected)
        assert row["recall"] == pytest.approx(expected)
        assert row["f1"] == pytest.approx(expected)


def test_macro_f1():
    """Macro F1 is the plain mean over the three classes."""
    result = per_class_metrics(Y_TRUE, Y_PRED, CLASSES)
    macro = result[result["class"] == "macro"].iloc[0]
    assert macro["f1"] == pytest.approx(0.75)


def test_false_alarm_rate():
    """One of the four normal windows is flagged, so 0.25."""
    assert false_alarm_rate(Y_TRUE, Y_PRED) == pytest.approx(0.25)


def test_binary_metrics():
    """Event-versus-normal precision, recall and F1 are all 0.75."""
    scores = binary_metrics(Y_TRUE, Y_PRED)
    assert scores["precision"] == pytest.approx(0.75)
    assert scores["recall"] == pytest.approx(0.75)
    assert scores["f1"] == pytest.approx(0.75)
    assert scores["false_alarm_rate"] == pytest.approx(0.25)


def toy_windows():
    """Eight 300-second windows starting at 0, 300, 600, ... 2100."""
    starts = [300 * i for i in range(8)]
    return pd.DataFrame({
        "window_id": list(range(8)),
        "start_time": starts,
        "end_time": [start + 300 for start in starts],
    })


def toy_events():
    """A flood from 600 to 1200 and a freeze from 1500 to 1800."""
    return pd.DataFrame({
        "kind": ["flood", "freeze"],
        "class": ["attack_flood", "fault_freeze_offset"],
        "start_time": [600, 1500],
        "end_time": [1200, 1800],
    })


# Alerts only on windows 0 (false alarm), 3 (inside the flood) and 6 (outside).
TOY_ALERT = np.array([True, False, False, True, False, False, True, False])


def test_detection_delays():
    """The flood is caught 300 s late and the freeze is missed."""
    delays = detection_delays(toy_windows(), toy_events(), TOY_ALERT)
    assert list(delays.columns) == ["kind", "class", "detected", "delay_seconds"]
    assert len(delays) == 2

    flood = delays.iloc[0]
    assert flood["kind"] == "flood"
    assert flood["class"] == "attack_flood"
    assert bool(flood["detected"]) is True
    assert flood["delay_seconds"] == pytest.approx(300)

    freeze = delays.iloc[1]
    assert freeze["kind"] == "freeze"
    assert freeze["class"] == "fault_freeze_offset"
    assert bool(freeze["detected"]) is False
    assert pd.isna(freeze["delay_seconds"])


def test_delay_summary():
    """One of the two events was missed, so the miss rate is 0.5."""
    summary = delay_summary(detection_delays(toy_windows(), toy_events(), TOY_ALERT))
    assert summary["mean_delay"] == pytest.approx(300)
    assert summary["median_delay"] == pytest.approx(300)
    assert summary["miss_rate"] == pytest.approx(0.5)
    assert summary["n_events"] == 2
