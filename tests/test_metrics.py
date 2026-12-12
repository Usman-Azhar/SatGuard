"""Check the evaluation metrics on a small toy case with known answers."""
import os
import sys

import pytest

# Make the repo root importable no matter where pytest is started from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.evaluation.metrics import (
    binary_metrics,
    confusion,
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
