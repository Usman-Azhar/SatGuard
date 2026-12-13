
"""Train a telemetry autoencoder on normal windows and generate anomaly scores."""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import MODELS_DIR, PROC_DIR, SEED
from src.telemetry.train_iforest import TAGS, load_features, get_feature_columns


def train_tag(tag, settings):
    """Train an autoencoder using only normal training windows."""

    train_features, train_windows = load_features(settings["train"])
    columns = get_feature_columns(train_features)

    normal_mask = train_windows["label"] == "normal"
    X_train = train_features.loc[normal_mask, columns].to_numpy(dtype=float)

    model = make_pipeline(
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

    print(f"{tag}: training on {len(X_train)} normal windows...")
    model.fit(X_train, X_train)

    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(
        MODELS_DIR, f"autoencoder_tel_{tag}.joblib"
    )
    joblib.dump({"model": model, "columns": columns}, model_path)

    print(
        f"{tag}: training complete; "
        f"iterations={model[-1].n_iter_}; saved={model_path}"
    )

    output_datasets = [settings["val"]] + settings["tests"]

    for dataset in output_datasets:
        features, _ = load_features(dataset)
        X = features[columns].to_numpy(dtype=float)

        reconstructed = model.predict(X)

        # Mean squared reconstruction error; higher means more anomalous.
        scores = np.mean((X - reconstructed) ** 2, axis=1)

        output_dir = os.path.join("results", "preds", tag)
        os.makedirs(output_dir, exist_ok=True)

        output_path = os.path.join(output_dir, f"{dataset}_tel.csv")

        # Preserve the Isolation Forest scores and add the AE scores.
        predictions = pd.read_csv(output_path)

        if not predictions["window_id"].equals(features["window_id"]):
            raise ValueError(
                f"{tag}/{dataset}: prediction window IDs are not aligned"
            )

        predictions["ae_score_tel"] = scores
        predictions.to_csv(output_path, index=False)

        print(f"{tag}/{dataset}: AE scored={len(scores)}")


def main():
    for tag, settings in TAGS.items():
        train_tag(tag, settings)


if __name__ == "__main__":
    main()
