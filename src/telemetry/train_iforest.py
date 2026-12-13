
"""Train telemetry Isolation Forest models and generate anomaly scores."""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import DATASETS, MODELS_DIR, PROC_DIR, SEED


TAGS = {
    "main": {
        "train": "train_all",
        "val": "val",
        "tests": ["test", "test_noise2", "test_noise3"],
    },
    "unseen": {
        "train": "train_noreplay",
        "val": "val_noreplay",
        "tests": ["test_replay", "test"],
    },
}


def load_features(dataset):
    """Load telemetry features and corresponding window labels."""

    folder = os.path.join(PROC_DIR, dataset)

    features = pd.read_csv(os.path.join(folder, "tel_features.csv"))
    windows = pd.read_csv(os.path.join(folder, "windows.csv"))

    if not features["window_id"].equals(windows["window_id"]):
        raise ValueError(f"{dataset}: window IDs are not aligned")

    return features, windows


def get_feature_columns(features):
    """Use standardized features and the flagged-channel count."""

    columns = [
        col for col in features.columns
        if col.endswith("_z")
    ]

    columns.append("n_channels_flagged")

    return columns


def train_tag(tag, settings):
    """Train on normal training windows and score validation/test sets."""

    train_features, train_windows = load_features(settings["train"])

    columns = get_feature_columns(train_features)

    normal_mask = train_windows["label"] == "normal"
    X_train = train_features.loc[normal_mask, columns]

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=SEED,
        n_jobs=-1,
    )

    model.fit(X_train)

    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, f"iforest_tel_{tag}.joblib")
    joblib.dump({"model": model, "columns": columns}, model_path)

    print(
        f"{tag}: trained on {len(X_train)} normal windows; "
        f"saved={model_path}"
    )

    output_datasets = [settings["val"]] + settings["tests"]

    for dataset in output_datasets:
        features, _ = load_features(dataset)

        X = features[columns]

        # Higher scores must indicate more anomalous behaviour.
        scores = -model.decision_function(X)

        predictions = pd.DataFrame({
            "window_id": features["window_id"],
            "if_score_tel": scores,
            "n_channels_flagged": features["n_channels_flagged"],
        })

        output_dir = os.path.join("results", "preds", tag)
        os.makedirs(output_dir, exist_ok=True)

        output_path = os.path.join(output_dir, f"{dataset}_tel.csv")
        predictions.to_csv(output_path, index=False)

        print(f"{tag}/{dataset}: scored={len(predictions)}")


def main():
    for tag, settings in TAGS.items():
        train_tag(tag, settings)


if __name__ == "__main__":
    main()
