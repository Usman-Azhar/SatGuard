
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)

DATASETS = ["test_replay", "test"]

for ds in DATASETS:
    original = pd.read_csv(
        f"results/preds/unseen/{ds}_final.csv"
    )
    augmented = pd.read_csv(
        f"results/preds_aug_fusion/unseen/{ds}_final_aug.csv"
    )

    y = original["true_label"]
    event_true = y != "normal"

    print(f"\n{'=' * 55}")
    print(f"UNSEEN DATASET: {ds}")
    print(f"{'=' * 55}")

    for name, predictions in [
        ("Original H4", original["pred_label"]),
        ("Augmented H4", augmented["pred_label"]),
    ]:
        event_pred = predictions != "normal"
        replay_true = y == "attack_replay"
        replay_pred = predictions == "attack_replay"

        print(f"\n{name}")
        print(
            "Macro F1:",
            round(f1_score(y, predictions, average="macro",
                           zero_division=0), 4)
        )
        print(
            "Event P/R/F1:",
            round(precision_score(event_true, event_pred,
                                  zero_division=0), 4),
            round(recall_score(event_true, event_pred,
                               zero_division=0), 4),
            round(f1_score(event_true, event_pred,
                           zero_division=0), 4),
        )
        print(
            "False Alarm:",
            round(((~event_true) & event_pred).sum()
                  / (~event_true).sum(), 4)
        )
        print(
            "Replay P/R/F1:",
            round(precision_score(replay_true, replay_pred,
                                  zero_division=0), 4),
            round(recall_score(replay_true, replay_pred,
                               zero_division=0), 4),
            round(f1_score(replay_true, replay_pred,
                           zero_division=0), 4),
        )
