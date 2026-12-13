
"""SAT-Guard H4: validation-trained command/telemetry fusion."""

import argparse
import os
import shap
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import config


ATTACK_CLASSES = {
    "attack_flood",
    "attack_replay",
    "attack_fdi",
}


def read_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")

    df = pd.read_csv(path)

    if "window_id" not in df.columns:
        raise ValueError(f"Missing window_id in {path}")

    if df["window_id"].duplicated().any():
        raise ValueError(f"Duplicate window_id in {path}")

    return df


def load_fusion_data(tag, ds):
    """Join all component outputs using window_id, with strict checks."""

    base = os.path.join(config.PROC_DIR, ds)
    pred = os.path.join(config.PRED_DIR, tag)

    windows = read_csv(os.path.join(base, "windows.csv"))
    commands = read_csv(os.path.join(base, "cmd_features.csv"))
    telemetry = read_csv(os.path.join(base, "tel_features.csv"))

    cmd_pred = read_csv(os.path.join(pred, f"{ds}_cmd.csv"))
    tel_pred = read_csv(os.path.join(pred, f"{ds}_tel.csv"))

    # n_channels_flagged already exists in tel_features.csv.
    tel_pred = tel_pred.drop(
        columns=["n_channels_flagged"], errors="ignore"
    )

    tables = [commands, telemetry, cmd_pred, tel_pred]

    expected_ids = set(windows["window_id"])

    for table in tables:
        if set(table["window_id"]) != expected_ids:
            raise ValueError(
                f"Window ID mismatch while loading {ds}"
            )

    data = windows.copy()

    for table in tables:
        data = data.merge(
            table,
            on="window_id",
            how="inner",
            validate="one_to_one",
        )

    if len(data) != len(windows):
        raise ValueError(f"Rows lost during fusion join: {ds}")

    if data.isna().any().any():
        missing = data.columns[data.isna().any()].tolist()
        raise ValueError(f"Missing values in {ds}: {missing}")

    return data.sort_values("window_id").reset_index(drop=True)


def get_feature_columns(data):
    """Use numeric model outputs and component features, never labels or IDs."""

    excluded = {
        "window_id",
        "start_time",
        "end_time",
        "label",
        "is_event",
    }

    columns = [
        c for c in data.columns
        if c not in excluded
        and pd.api.types.is_numeric_dtype(data[c])
    ]

    if not columns:
        raise ValueError("No numeric fusion features found")

    return columns


def train_fusion_model(data, features):
    model = RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=config.SEED,
        n_jobs=-1,
        min_samples_leaf=2,
    )

    model.fit(data[features], data["label"])

    return model


def get_class_probabilities(model, X):
    """Return probabilities in the fixed project class order."""

    raw = model.predict_proba(X)
    result = np.zeros((len(X), len(config.CLASSES)))

    for i, cls in enumerate(model.classes_):
        if cls in config.CLASSES:
            result[:, config.CLASSES.index(cls)] = raw[:, i]

    return result



def calculate_outputs(model, data, features, replay_threshold=None):
    X = data[features]
    probabilities = get_class_probabilities(model, X)

    predicted = model.classes_[
        model.predict_proba(X).argmax(axis=1)
    ].astype(object)

    # Unseen experiment: detect replay using the calibrated threshold.
    replay_override = np.zeros(len(data), dtype=bool)

    if replay_threshold is not None:
        replay_override = (
            data["if_score_cmd"].to_numpy() > replay_threshold
        )
        predicted[replay_override] = "attack_replay"

    # H5 risk calculation (unchanged).
    normal_index = config.CLASSES.index("normal")
    risk = 100.0 * (1.0 - probabilities[:, normal_index])
    risk[replay_override] = 100.0

    for i, cls in enumerate(predicted):
        if cls in ATTACK_CLASSES:
            if replay_override[i]:
                risk[i] = 100.0
            elif cls in model.classes_:
                class_index = config.CLASSES.index(cls)
                if probabilities[i, class_index] > 0.70:
                    risk[i] = max(risk[i], 71.0)

    risk = np.clip(risk, 0, 100)

    levels = np.where(
        risk < 30,
        "Low",
        np.where(risk <= 70, "Medium", "High"),
    )

    # H6: explain each prediction using class-specific SHAP values.
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X).values

    class_indices = {
        cls: i for i, cls in enumerate(model.classes_)
    }

    reasons = []
    explanation_rows = []

    for i, cls in enumerate(predicted):
        if replay_override[i]:
            reasons.append("Replay anomaly threshold exceeded")
            explanation_rows.append({
                "window_id": data.iloc[i]["window_id"],
                "pred_label": cls,
                "top_features": "if_score_cmd",
                "shap_values": "Replay threshold override",
            })
            continue

        class_index = class_indices[cls]
        contributions = shap_values[i, :, class_index]

        # Select the three strongest positive contributors.
        top_indices = np.argsort(contributions)[::-1][:3]
        positive_indices = [
            j for j in top_indices if contributions[j] > 0
        ]

        if not positive_indices:
            positive_indices = np.argsort(
                np.abs(contributions)
            )[::-1][:3]

        top_features = [
            features[j] for j in positive_indices
        ]

        top_values = [
            float(contributions[j]) for j in positive_indices
        ]

        reason = (
            f"Prediction {cls}; influential features: "
            + ", ".join(top_features)
        )
        reasons.append(reason)

        explanation_rows.append({
            "window_id": data.iloc[i]["window_id"],
            "pred_label": cls,
            "top_features": ", ".join(top_features),
            "shap_values": ", ".join(
                f"{v:.4f}" for v in top_values
            ),
        })

    output = pd.DataFrame({
        "window_id": data["window_id"],
        "start_time": data["start_time"],
        "true_label": data["label"],
        "pred_label": predicted,
        "risk_score": np.round(risk, 2),
        "risk_level": levels,
        "reason": reasons,
    })

    output.attrs["explanations"] = pd.DataFrame(explanation_rows)

    return output


def run(tag):
    settings = config.TAGS[tag]

    model_dir = os.path.join(config.MODELS_DIR, tag)
    pred_dir = os.path.join(config.PRED_DIR, tag)

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)

    # Fusion training uses validation predictions only.
    val_ds = settings["val"]
    train_data = load_fusion_data(tag, val_ds)

    features = get_feature_columns(train_data)

    print(f"[{tag}] Fusion training dataset: {val_ds}")
    print(f"[{tag}] Training windows: {len(train_data)}")
    print(f"[{tag}] Features: {len(features)}")
    print("\nTraining labels:")
    print(train_data["label"].value_counts().to_string())

    # The unseen validation dataset contains no replay examples.
    replay_threshold = None

    if tag == "unseen":
        normal_scores = train_data.loc[
            train_data["label"] == "normal",
            "if_score_cmd",
        ]

        if normal_scores.empty:
            raise ValueError("No normal windows for replay calibration")

        replay_threshold = float(normal_scores.quantile(0.99))

        print(
            "[unseen] Replay threshold (99th percentile of "
            f"normal validation scores): {replay_threshold:.6f}"
        )

    model = train_fusion_model(train_data, features)

    model_path = os.path.join(model_dir, "fusion_rf.joblib")
    meta_path = os.path.join(model_dir, "fusion_meta.joblib")

    joblib.dump(model, model_path)

    joblib.dump({
        "features": features,
        "classes": list(model.classes_),
        "replay_threshold": replay_threshold,
        "training_dataset": val_ds,
    }, meta_path)

    # Save feature importances for H6 explanations.
    importance = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        os.path.join(model_dir, "fusion_feature_importance.csv"),
        index=False,
    )

    print(f"\n[ok] Saved model: {model_path}")
    print(f"[ok] Saved metadata: {meta_path}")

    # Generate predictions for configured test datasets only.
    for ds in settings["tests"]:
        test_data = load_fusion_data(tag, ds)

        output = calculate_outputs(
            model,
            test_data,
            features,
            replay_threshold,
        )

        output_path = os.path.join(
            pred_dir,
            f"{ds}_final.csv",
        )

        output.to_csv(output_path, index=False)

        print(f"\n[ok] {output_path} ({len(output)} rows)")
        print("Predicted labels:")
        print(output["pred_label"].value_counts().to_string())
        print("\nRisk levels:")
        print(output["risk_level"].value_counts().to_string())

                # H6: Save per-window SHAP explanations.
        explanation_path = os.path.join(
            pred_dir,
            f"{ds}_explanations.csv",
        )

        output.attrs["explanations"].to_csv(
            explanation_path,
            index=False,
        )

        print(f"[H6] Explanations saved: {explanation_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Train SAT-Guard fusion model"
    )

    parser.add_argument(
        "--tag",
        choices=list(config.TAGS),
        required=True,
    )

    args = parser.parse_args()
    run(args.tag)


if __name__ == "__main__":
    main()
