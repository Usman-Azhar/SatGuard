
"""Experimental H4: fusion using noise-augmented telemetry models."""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import config
from src.fusion.train_fusion import (
    ATTACK_CLASSES,
    read_csv,
    get_feature_columns,
    train_fusion_model,
    calculate_outputs,
)

AUG_PRED_DIR = os.path.join("results", "preds_aug")
EXP_MODEL_DIR = os.path.join(config.MODELS_DIR, "augmented_fusion")
EXP_PRED_DIR = os.path.join("results", "preds_aug_fusion")


def load_fusion_data(tag, ds, validation=False):
    base = os.path.join(config.PROC_DIR, ds)
    cmd_dir = os.path.join(config.PRED_DIR, tag)

    windows = read_csv(os.path.join(base, "windows.csv"))
    commands = read_csv(os.path.join(base, "cmd_features.csv"))
    telemetry = read_csv(os.path.join(base, "tel_features.csv"))
    cmd_pred = read_csv(os.path.join(cmd_dir, f"{ds}_cmd.csv"))

    if validation:
        tel_name = f"{ds}_clean_tel.csv"
    else:
        tel_name = f"{ds}_tel.csv"

    tel_pred = read_csv(
        os.path.join(AUG_PRED_DIR, tag, tel_name)
    )

    tables = [commands, telemetry, cmd_pred, tel_pred]
    expected_ids = set(windows["window_id"])

    for table in tables:
        if set(table["window_id"]) != expected_ids:
            raise ValueError(f"Window ID mismatch in {ds}")

    data = windows.copy()

    for table in tables:
        data = data.merge(
            table.drop(
                columns=["n_channels_flagged"],
                errors="ignore",
            ),
            on="window_id",
            how="inner",
            validate="one_to_one",
        )

    if len(data) != len(windows):
        raise ValueError(f"Rows lost during fusion join: {ds}")

    if data.isna().any().any():
        raise ValueError(f"Missing values in {ds}")

    return data.sort_values("window_id").reset_index(drop=True)


def run(tag):
    settings = config.TAGS[tag]

    model_dir = os.path.join(EXP_MODEL_DIR, tag)
    pred_dir = os.path.join(EXP_PRED_DIR, tag)

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)

    val_ds = settings["val"]
    train_data = load_fusion_data(tag, val_ds, validation=True)

    features = get_feature_columns(train_data)

    print(f"\n[{tag}] Augmented fusion training: {val_ds}")
    print(f"[{tag}] Windows: {len(train_data)}")
    print(f"[{tag}] Features: {len(features)}")
    print("\nTraining labels:")
    print(train_data["label"].value_counts().to_string())

    replay_threshold = None

    if tag == "unseen":
        normal_scores = train_data.loc[
            train_data["label"] == "normal",
            "if_score_cmd",
        ]

        if normal_scores.empty:
            raise ValueError("No normal windows for replay calibration")

        replay_threshold = float(normal_scores.quantile(0.99))
        print(f"[unseen] Replay threshold: {replay_threshold:.6f}")

    model = train_fusion_model(train_data, features)

    joblib.dump(
        model,
        os.path.join(model_dir, "fusion_rf_aug.joblib"),
    )

    joblib.dump(
        {
            "features": features,
            "classes": list(model.classes_),
            "replay_threshold": replay_threshold,
            "training_dataset": val_ds,
            "telemetry_model": "noise_augmented",
        },
        os.path.join(model_dir, "fusion_meta_aug.joblib"),
    )

    importance = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        os.path.join(model_dir, "fusion_feature_importance_aug.csv"),
        index=False,
    )

    print(f"\n[{tag}] Experimental fusion model saved.")

    for ds in settings["tests"]:
        test_data = load_fusion_data(tag, ds)

        output = calculate_outputs(
            model,
            test_data,
            features,
            replay_threshold,
        )

        path = os.path.join(pred_dir, f"{ds}_final_aug.csv")
        output.to_csv(path, index=False)

        print(f"\n[{tag}] Scored {ds}: {len(output)} windows")
        print(output["pred_label"].value_counts().to_string())

        explanation_path = os.path.join(
            pred_dir,
            f"{ds}_explanations_aug.csv",
        )

        output.attrs["explanations"].to_csv(
            explanation_path,
            index=False,
        )

        print(f"[H6] Explanations saved: {explanation_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", choices=list(config.TAGS), required=True)
    args = parser.parse_args()
    run(args.tag)


if __name__ == "__main__":
    main()
