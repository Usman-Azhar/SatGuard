
"""Train experimental noise-augmented telemetry models."""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import MODELS_DIR, SEED
from src.telemetry.train_iforest import (
    TAGS,
    load_features,
    get_feature_columns,
)

AUG_DIR = os.path.join("data", "augmented")
MODEL_DIR = os.path.join(MODELS_DIR, "augmented")
PRED_DIR = os.path.join("results", "preds_aug")
NOISE_LEVELS = [2, 3]


def load_augmented_features(dataset, level):
    path = os.path.join(
        AUG_DIR, f"{dataset}_noise{level}", "tel_features.csv"
    )
    features = pd.read_csv(path)

    _, windows = load_features(dataset)

    if not features["window_id"].equals(windows["window_id"]):
        raise ValueError(f"{dataset}/noise{level}: ID mismatch")

    return features, windows


def build_training_data(dataset, columns):
    clean_features, windows = load_features(dataset)

    normal_ids = windows.loc[
        windows["label"] == "normal", "window_id"
    ]

    parts = [
        clean_features.loc[
            clean_features["window_id"].isin(normal_ids), columns
        ]
    ]

    for level in NOISE_LEVELS:
        features, _ = load_augmented_features(dataset, level)

        parts.append(
            features.loc[
                features["window_id"].isin(normal_ids), columns
            ]
        )

    X = pd.concat(parts, ignore_index=True).to_numpy(dtype=float)

    return X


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


def get_evaluation_sets(dataset, columns):
    features, _ = load_features(dataset)
    sets = {"clean": features}

    # Augmented validation data is used only for evaluation.
    for level in NOISE_LEVELS:
        augmented, _ = load_augmented_features(dataset, level)
        sets[f"noise{level}"] = augmented

    return {
        name: frame[columns].to_numpy(dtype=float)
        for name, frame in sets.items()
    }, {
        name: frame["window_id"].to_numpy()
        for name, frame in sets.items()
    }


def get_test_sets(dataset, columns):
    features, _ = load_features(dataset)

    return (
        features[columns].to_numpy(dtype=float),
        features["window_id"].to_numpy(),
    )


def train_tag(tag, settings):
    train_dataset = settings["train"]

    train_features, _ = load_features(train_dataset)
    columns = get_feature_columns(train_features)

    X_train = build_training_data(train_dataset, columns)

    print(f"\n[{tag}] Training windows: {len(X_train)}")

    iforest = build_iforest()
    iforest.fit(X_train)

    autoencoder = build_autoencoder()
    autoencoder.fit(X_train, X_train)

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(
        {"model": iforest, "columns": columns},
        os.path.join(MODEL_DIR, f"iforest_tel_{tag}_aug.joblib"),
    )

    joblib.dump(
        {"model": autoencoder, "columns": columns},
        os.path.join(MODEL_DIR, f"autoencoder_tel_{tag}_aug.joblib"),
    )

    print(f"[{tag}] Experimental models saved.")

    output_dir = os.path.join(PRED_DIR, tag)
    os.makedirs(output_dir, exist_ok=True)

    # Score clean and augmented validation data.
    val_dataset = settings["val"]
    val_sets, val_ids = get_evaluation_sets(val_dataset, columns)

    for name, X in val_sets.items():
        if_scores = -iforest.decision_function(X)
        reconstructed = autoencoder.predict(X)
        ae_scores = np.mean((X - reconstructed) ** 2, axis=1)

        output = pd.DataFrame({
            "window_id": val_ids[name],
            "if_score_tel": if_scores,
            "ae_score_tel": ae_scores,
        })

        output.to_csv(
            os.path.join(output_dir, f"{val_dataset}_{name}_tel.csv"),
            index=False,
        )

    # Score configured test datasets without training on them.
    for dataset in settings["tests"]:
        X, ids = get_test_sets(dataset, columns)

        if_scores = -iforest.decision_function(X)
        reconstructed = autoencoder.predict(X)
        ae_scores = np.mean((X - reconstructed) ** 2, axis=1)

        output = pd.DataFrame({
            "window_id": ids,
            "if_score_tel": if_scores,
            "ae_score_tel": ae_scores,
        })

        output.to_csv(
            os.path.join(output_dir, f"{dataset}_tel.csv"),
            index=False,
        )

        print(f"[{tag}] Scored {dataset}: {len(output)} windows")


def main():
    for tag, settings in TAGS.items():
        train_tag(tag, settings)

    print("\nAugmented telemetry experiment complete.")


if __name__ == "__main__":
    main()
