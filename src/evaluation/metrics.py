"""Evaluation metrics for SAT-Guard, written with plain numpy and pandas.

Every number here is counted by hand (a confusion table) so each metric can be
explained line by line. No scikit-learn helpers are used on purpose.

Run from the repo root:
    python -m src.evaluation.metrics
"""
import numpy as np
import pandas as pd


def confusion(y_true, y_pred, classes):
    """Count how often each true class was predicted as each class.

    Rows are the true classes and columns are the predicted classes, both in
    the order given by `classes`.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Map every class name to its row/column number.
    position = {name: i for i, name in enumerate(classes)}

    counts = np.zeros((len(classes), len(classes)), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        counts[position[true_label], position[pred_label]] += 1

    table = pd.DataFrame(counts, index=list(classes), columns=list(classes))
    table.index.name = "true"
    table.columns.name = "pred"
    return table


def per_class_metrics(y_true, y_pred, classes):
    """Precision, recall, F1 and support for each class, plus a macro row.

    Support is the number of windows whose true class is that class. A class
    with no predictions or no support gets 0.0 instead of a division error.
    The final 'macro' row holds the plain mean of precision, recall and F1.
    """
    table = confusion(y_true, y_pred, classes)

    rows = []
    for name in classes:
        tp = float(table.loc[name, name])          # correctly predicted windows
        pred_count = float(table[name].sum())      # windows predicted as this class
        support = float(table.loc[name].sum())     # windows truly of this class

        precision = tp / pred_count if pred_count > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        denominator = precision + recall
        f1 = 2 * precision * recall / denominator if denominator > 0 else 0.0

        rows.append({
            "class": name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support),
        })

    result = pd.DataFrame(rows, columns=["class", "precision", "recall", "f1", "support"])

    # Average the three scores over all classes; support adds up to the total.
    macro = {
        "class": "macro",
        "precision": result["precision"].mean(),
        "recall": result["recall"].mean(),
        "f1": result["f1"].mean(),
        "support": int(result["support"].sum()),
    }
    result = pd.concat([result, pd.DataFrame([macro])], ignore_index=True)
    return result


def false_alarm_rate(y_true, y_pred, normal="normal"):
    """Share of normal windows that the model wrongly flagged as an event."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    is_normal = y_true == normal
    normal_total = is_normal.sum()
    if normal_total == 0:
        return 0.0

    # Normal windows where the prediction is something other than normal.
    false_alarms = (is_normal & (y_pred != normal)).sum()
    return float(false_alarms) / float(normal_total)


def binary_metrics(y_true, y_pred, normal="normal"):
    """Score the coarse 'event versus normal' decision as a dict.

    Any class except `normal` counts as an event (positive class). Returns
    precision, recall, F1 for events plus the false alarm rate on normal
    windows.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # 1 means event, 0 means normal.
    true_event = (y_true != normal).astype(int)
    pred_event = (y_pred != normal).astype(int)

    tp = float(((true_event == 1) & (pred_event == 1)).sum())
    fp = float(((true_event == 0) & (pred_event == 1)).sum())
    fn = float(((true_event == 1) & (pred_event == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    denominator = precision + recall
    f1 = 2 * precision * recall / denominator if denominator > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarm_rate": false_alarm_rate(y_true, y_pred, normal=normal),
    }


def detection_delays(windows, events, alert):
    """Time from each event's start to the first alert on an overlapping window.

    A window overlaps an event when the window starts before the event ends and
    ends after the event starts. An event is missed when none of its
    overlapping windows has alert True; its delay is then NaN. Alerts on
    windows that do not overlap the event are ignored, so false alarms outside
    events never count.

    Returns a DataFrame with columns kind, class, detected, delay_seconds.
    """
    windows = windows.reset_index(drop=True)
    alert = np.asarray(alert, dtype=bool)

    rows = []
    for _, event in events.iterrows():
        # Boolean mask of the windows that overlap this event's time range.
        overlaps = (
            (windows["start_time"] < event["end_time"])
            & (windows["end_time"] > event["start_time"])
        )

        # Keep only the overlapping windows that raised an alert.
        alerted = windows[overlaps & alert]

        if len(alerted) == 0:
            # No alert inside the event: the event was missed.
            delay = np.nan
        else:
            # The earliest alerting window is the detection point.
            first_start = alerted["start_time"].min()
            delay = max(0.0, float(first_start) - float(event["start_time"]))

        rows.append({
            "kind": event["kind"],
            "class": event["class"],
            "detected": bool(len(alerted) > 0),
            "delay_seconds": delay,
        })

    return pd.DataFrame(
        rows, columns=["kind", "class", "detected", "delay_seconds"]
    )


def delay_summary(df):
    """Summarise a detection_delays table as a dictionary.

    mean_delay and median_delay use detected events only (NaN when none were
    detected). miss_rate is the share of events that were missed and n_events
    is the total number of events.
    """
    n_events = len(df)
    detected = df["detected"].to_numpy(dtype=bool)

    # Delays of the detected events; missed events are NaN and left out.
    delays = df.loc[detected, "delay_seconds"].to_numpy(dtype=float)

    # An empty set of delays would warn, so average only when we have some.
    mean_delay = float(delays.mean()) if len(delays) > 0 else np.nan
    median_delay = float(np.median(delays)) if len(delays) > 0 else np.nan

    # Miss rate is missed events divided by all events.
    miss_rate = float((~detected).sum()) / float(n_events) if n_events > 0 else 0.0

    return {
        "mean_delay": mean_delay,
        "median_delay": median_delay,
        "miss_rate": miss_rate,
        "n_events": n_events,
    }


def main():
    """Show the metrics on a tiny hand-checkable example."""
    classes = ["normal", "A", "B"]
    y_true = ["normal", "normal", "normal", "normal", "A", "A", "B", "B"]
    y_pred = ["normal", "normal", "A", "normal", "A", "normal", "B", "B"]

    print(confusion(y_true, y_pred, classes))
    print(per_class_metrics(y_true, y_pred, classes).to_string(index=False))
    print(binary_metrics(y_true, y_pred, normal="normal"))

    # Two events over eight 300-second windows; only windows 0, 3 and 6 alert.
    windows = pd.DataFrame({
        "window_id": range(8),
        "start_time": [300 * i for i in range(8)],
        "end_time": [300 * (i + 1) for i in range(8)],
    })
    events = pd.DataFrame({
        "kind": ["flood", "freeze"],
        "class": ["attack_flood", "fault_freeze_offset"],
        "start_time": [600, 1500],
        "end_time": [1200, 1800],
    })
    alert = np.array([True, False, False, True, False, False, True, False])

    delays = detection_delays(windows, events, alert)
    print(delays.to_string(index=False))
    print(delay_summary(delays))


if __name__ == "__main__":
    main()
