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


def main():
    """Show the metrics on a tiny hand-checkable example."""
    classes = ["normal", "A", "B"]
    y_true = ["normal", "normal", "normal", "normal", "A", "A", "B", "B"]
    y_pred = ["normal", "normal", "A", "normal", "A", "normal", "B", "B"]

    print(confusion(y_true, y_pred, classes))
    print(per_class_metrics(y_true, y_pred, classes).to_string(index=False))
    print(binary_metrics(y_true, y_pred, normal="normal"))


if __name__ == "__main__":
    main()
