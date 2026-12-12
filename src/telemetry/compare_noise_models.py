
"""Compare clean, filtered, and noise-augmented H2/H3 models.

This is an isolated experiment:
- Does not overwrite existing models or predictions.
- Uses training data for fitting.
- Uses validation data for model comparison.
- Evaluates binary anomaly detection: normal vs non-normal.
"""

import os

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import MODELS_DIR, SEED, SYNTH_DIR
from src.telemetry.train_iforest import (
    TAGS,
    load_features,
    get_feature_columns,
)


NOISE_LEVELS = [2, 3]
STRATEGIES = ["clean", "filtered", "augmented"]


def get_event_overlap_ids(dataset, windows):
    """Find windows overlapping any injected event."""

    events_path = os.path.join(SYNTH_DIR, dataset, "events.csv")

    if not os.path.exists(events_path):
        raise FileNotFoundError(events_path)

    events = pd.read_csv(events_path)
    overlapping_ids = set()

    for event in events.itertuples(index=False):
        mask = (
            (windows["start_time"] < event.end_time)
            & (windows["end_time"] > event.start_time)
        )

        overlapping_ids.update(
            windows.loc[mask, "window_id"].tolist()
        )

    return overlapping_ids


def normal_feature_rows(features, windows, excluded_ids=None):
    """Select normal windows, optionally excluding event overlaps."""

    excluded_ids = excluded_ids or set()

    labels = windows[["window_id", "label"]]

    data = features.merge(
        labels,
        on="window_id",
        validate="one_to_one",
    )

    normal = data[data["label"] == "normal"]

    if excluded_ids:
        normal = normal[
            ~normal["window_id"].isin(excluded_ids)
        ]

    return normal.drop(columns=["label"])


def load_training_sets(dataset, columns):
    """Build the three controlled training strategies."""

    features, windows = load_features(dataset)

    excluded_ids = get_event_overlap_ids(dataset, windows)

    clean_all = normal_feature_rows(features, windows)
    clean_filtered = normal_feature_rows(
        features, windows, excluded_ids
    )

    augmented_parts = [clean_filtered]

    for level in NOISE_LEVELS:
        path = os.path.join(
            "data",
            "augmented",
            f"{dataset}_noise{level}",
            "tel_features.csv",
        )

        augmented_features = pd.read_csv(path)

        augmented_normal = normal_feature_rows(
            augmented_features,
            windows,
            excluded_ids,
        )

        augmented_parts.append(augmented_normal)

    augmented = pd.concat(
        augmented_parts,
        ignore_index=True,
    )

    return {
        "clean": clean_all[columns].to_numpy(dtype=float),
        "filtered": clean_filtered[columns].to_numpy(dtype=float),
        "augmented": augmented[columns].to_numpy(dtype=float),
    }, {
        "normal_original": len(clean_all),
        "normal_filtered": len(clean_filtered),
        "excluded_overlap": len(excluded_ids.intersection(
            set(windows.loc[
                windows["label"] == "normal", "window_id"
            ])
        )),
        "normal_augmented_total": len(augmented),
    }


def load_validation_sets(dataset, columns):
    """Load clean and augmented validation features with labels."""

    _, windows = load_features(dataset)

    labels = windows[["window_id", "label"]].copy()
    y = (labels["label"] != "normal").astype(int).to_numpy()

    datasets = {}

    original_features, _ = load_features(dataset)
    datasets["clean"] = original_features[columns].to_numpy(
        dtype=float
    )

    for level in NOISE_LEVELS:
        path = os.path.join(
            "data",
            "augmented",
            f"{dataset}_noise{level}",
            "tel_features.csv",
        )

        features = pd.read_csv(path)

        if not features["window_id"].equals(labels["window_id"]):
            raise ValueError(
                f"{dataset}/noise{level}: window IDs are misaligned"
            )

        datasets[f"noise{level}"] = features[columns].to_numpy(
            dtype=float
        )

    return datasets, y


def build_iforest():
    return IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=SEED,
        n_jobs=-1,
    )


def build_autoencoder():
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(16, 4, 16),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=SEED,
        ),
    )


def anomaly_metrics(y_true, scores):
    """Calculate binary anomaly detection metrics."""

    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "average_precision": average_precision_score(
            y_true, scores
        ),
    }


def main():
    results = []

    twin = joblib.load(
        os.path.join(MODELS_DIR, "twin.joblib")
    )
    del twin  # The augmented features have already been generated.

    for tag, settings in TAGS.items():
        train_dataset = settings["train"]
        val_dataset = settings["val"]

        print(f"\n{'=' * 60}")
        print(f"TRACK: {tag}")
        print(f"Training: {train_dataset}")
        print(f"Validation: {val_dataset}")
        print(f"{'=' * 60}")

        train_features, _ = load_features(train_dataset)
        columns = get_feature_columns(train_features)

        training_sets, counts = load_training_sets(
            train_dataset, columns
        )

        print("\nTraining window counts:")
        for name, count in counts.items():
            print(f"  {name}: {count}")

        validation_sets, y_val = load_validation_sets(
            val_dataset, columns
        )

        for model_name in ["iforest", "autoencoder"]:
            for strategy in STRATEGIES:
                X_train = training_sets[strategy]

                if model_name == "iforest":
                    model = build_iforest()
                    model.fit(X_train)
                else:
                    model = build_autoencoder()
                    model.fit(X_train, X_train)

                print(
                    f"\n{model_name} | {strategy} "
                    f"| training rows={len(X_train)}"
                )

                for validation_name, X_val in validation_sets.items():
                    if model_name == "iforest":
                        scores = -model.decision_function(X_val)
                    else:
                        reconstructed = model.predict(X_val)
                        scores = np.mean(
                            (X_val - reconstructed) ** 2,
                            axis=1,
                        )

                    metrics = anomaly_metrics(y_val, scores)

                    row = {
                        "tag": tag,
                        "model": model_name,
                        "strategy": strategy,
                        "validation": validation_name,
                        "training_rows": len(X_train),
                        **metrics,
                    }

                    results.append(row)

                    print(
                        f"  {validation_name}: "
                        f"ROC-AUC={metrics['roc_auc']:.4f}, "
                        f"AP={metrics['average_precision']:.4f}"
                    )

    output = pd.DataFrame(results)

    output_dir = os.path.join("data", "augmented")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
        output_dir, "noise_model_comparison.csv"
    )

    output.to_csv(output_path, index=False)

    print(f"\nComparison saved: {output_path}")
    print("\nFull comparison:")
    print(
        output.sort_values(
            ["tag", "model", "validation", "roc_auc"],
            ascending=[True, True, True, False],
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
