"""Compare original and noise-augmented fusion on the unseen test sets.

Run from the repo root after both fusion pipelines have written predictions:
    python src/evaluation/compare_fusion.py
"""

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


DATASETS = ["test_replay", "test"]


def print_metrics(name, y_true, predictions):
    """Print macro F1, event P/R/F1, false-alarm rate and replay P/R/F1."""
    event_true = y_true != "normal"
    event_pred = predictions != "normal"
    replay_true = y_true == "attack_replay"
    replay_pred = predictions == "attack_replay"

    print(f"\n{name}")
    print("Macro F1:", round(f1_score(y_true, predictions, average="macro", zero_division=0), 4))
    print("Event P/R/F1:",
          round(precision_score(event_true, event_pred, zero_division=0), 4),
          round(recall_score(event_true, event_pred, zero_division=0), 4),
          round(f1_score(event_true, event_pred, zero_division=0), 4))
    print("False Alarm:", round(((~event_true) & event_pred).sum() / (~event_true).sum(), 4))
    print("Replay P/R/F1:",
          round(precision_score(replay_true, replay_pred, zero_division=0), 4),
          round(recall_score(replay_true, replay_pred, zero_division=0), 4),
          round(f1_score(replay_true, replay_pred, zero_division=0), 4))


def main():
    for ds in DATASETS:
        original = pd.read_csv(f"results/preds/unseen/{ds}_final.csv")
        augmented = pd.read_csv(f"results/preds_aug_fusion/unseen/{ds}_final_aug.csv")
        print(f"\n{'=' * 55}\nUNSEEN DATASET: {ds}\n{'=' * 55}")
        print_metrics("Original H4", original["true_label"], original["pred_label"])
        print_metrics("Augmented H4", original["true_label"], augmented["pred_label"])


if __name__ == "__main__":
    main()
