
"""H7: Failure-case analysis for original and augmented SAT-Guard fusion."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import config

from src.evaluation.metrics import confusion, per_class_metrics


TRACKS = {
    "main": ["test", "test_noise2", "test_noise3"],
    "unseen": ["test_replay", "test"],
}

TABLE_DIR = "results/tables/failure_analysis"
FIGURE_DIR = "results/figures/failure_analysis"


def analyze_dataset(tag, ds, augmented=False):
    """Analyze prediction errors for one dataset and fusion version."""

    suffix = "_aug" if augmented else ""

    if augmented:
        pred_path = (
            f"results/preds_aug_fusion/{tag}/{ds}_final_aug.csv"
        )
    else:
        pred_path = f"results/preds/{tag}/{ds}_final.csv"

    true_path = f"data/processed/{ds}/windows.csv"

    true_df = pd.read_csv(true_path)
    pred_df = pd.read_csv(pred_path)

    # Match actual and predicted labels using window IDs.
    data = true_df[["window_id", "label"]].merge(
        pred_df[["window_id", "pred_label"]],
        on="window_id",
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(true_df) or len(data) != len(pred_df):
        raise ValueError(f"Window mismatch: {tag}/{ds}{suffix}")

    y_true = data["label"]
    y_pred = data["pred_label"]

    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    # 1. Confusion matrix.
    matrix = confusion(y_true, y_pred, config.CLASSES)

    matrix.to_csv(
        f"{TABLE_DIR}/{tag}_{ds}{suffix}_confusion.csv"
    )

    # 2. Per-class metrics.
    metrics = per_class_metrics(
        y_true, y_pred, config.CLASSES
    )

    metrics.to_csv(
        f"{TABLE_DIR}/{tag}_{ds}{suffix}_class_metrics.csv",
        index=False,
    )

    # 3. Individual misclassified windows.
    failures = data[
        data["label"] != data["pred_label"]
    ].copy()

    failures["failure_type"] = (
        failures["label"] + " -> " + failures["pred_label"]
    )

    failures.to_csv(
        f"{TABLE_DIR}/{tag}_{ds}{suffix}_failures.csv",
        index=False,
    )

    # 4. Most frequent confusion pairs.
    top_confusions = (
        failures.groupby(["label", "pred_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    top_confusions.to_csv(
        f"{TABLE_DIR}/{tag}_{ds}{suffix}_top_confusions.csv",
        index=False,
    )

    # 5. Confusion matrix visualization.
    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(
        matrix.values,
        interpolation="nearest",
    )

    fig.colorbar(image, ax=ax, label="Windows")

    ax.set(
        xticks=range(len(config.CLASSES)),
        yticks=range(len(config.CLASSES)),
        xticklabels=config.CLASSES,
        yticklabels=config.CLASSES,
        xlabel="Predicted class",
        ylabel="True class",
        title=f"{tag.upper()} - {ds}{suffix} Confusion Matrix",
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
    )

    for i in range(len(config.CLASSES)):
        for j in range(len(config.CLASSES)):
            ax.text(
                j,
                i,
                str(matrix.iloc[i, j]),
                ha="center",
                va="center",
            )

    fig.tight_layout()

    fig.savefig(
        f"{FIGURE_DIR}/{tag}_{ds}{suffix}_confusion.png",
        dpi=200,
    )

    plt.close(fig)

    # 6. Console summary.
    version = "AUGMENTED" if augmented else "ORIGINAL"

    print(f"\n===== {version} / {tag.upper()} / {ds} =====")
    print(f"Total windows: {len(data)}")
    print(f"Misclassified windows: {len(failures)}")
    print(f"Accuracy: {(y_true == y_pred).mean():.4f}")

    print("\nTop confusion pairs:")

    if top_confusions.empty:
        print("No misclassifications.")
    else:
        print(
            top_confusions.head(5).to_string(index=False)
        )


def main():
    for augmented in [False, True]:

        version = "AUGMENTED FUSION" if augmented else "ORIGINAL FUSION"

        print("\n" + "=" * 55)
        print(version)
        print("=" * 55)

        for tag, datasets in TRACKS.items():
            for ds in datasets:
                analyze_dataset(tag, ds, augmented)

    print("\nH7 failure analysis completed.")
    print(f"Tables: {TABLE_DIR}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
