"""Extract window-level telemetry features from digital-twin residuals."""

import argparse
import os

import numpy as np
import pandas as pd

from config import DATASETS, PROC_DIR, SYNTH_DIR, WINDOW_STEPS


CHANNELS = ["v1", "v2", "v3", "v4"]
RESIDUALS = ["r1", "r2", "r3", "r4"]
FLAG_THRESHOLD = 3.0


def extract_raw_features(dataset):
    """Extract telemetry and residual features for every window."""

    proc_dir = os.path.join(PROC_DIR, dataset)
    synth_dir = os.path.join(SYNTH_DIR, dataset)

    telemetry = pd.read_csv(os.path.join(synth_dir, "telemetry.csv"))
    residuals = pd.read_csv(os.path.join(proc_dir, "residuals.csv"))
    windows = pd.read_csv(os.path.join(proc_dir, "windows.csv"))

    if not np.array_equal(telemetry["time"], residuals["time"]):
        raise ValueError(f"{dataset}: telemetry and residual timestamps differ")

    if len(telemetry) != len(residuals):
        raise ValueError(f"{dataset}: telemetry and residual row counts differ")

    rows = []

    for window in windows.itertuples(index=False):
        mask = (
            (telemetry["time"] >= window.start_time)
            & (telemetry["time"] < window.end_time)
        )

        raw = telemetry.loc[mask]
        residual = residuals.loc[mask]

        if len(raw) != WINDOW_STEPS:
            raise ValueError(
                f"{dataset}: window {window.window_id} "
                f"has {len(raw)} samples instead of {WINDOW_STEPS}"
            )

        features = {"window_id": window.window_id}

        for i, channel in enumerate(CHANNELS, start=1):
            r = residual[f"r{i}"].to_numpy(dtype=float)
            v = raw[channel].to_numpy(dtype=float)

            features[f"r{i}_mean_abs"] = np.mean(np.abs(r))
            features[f"r{i}_max_abs"] = np.max(np.abs(r))
            features[f"r{i}_slope"] = np.polyfit(
                np.arange(len(r)), r, 1
            )[0]
            features[f"{channel}_std"] = np.std(v)

        rows.append(features)

    return pd.DataFrame(rows)


def standardize_features(features, baseline):
    """Standardize features using clean twin window statistics."""

    result = features.copy()

    feature_columns = [
        col for col in features.columns if col != "window_id"
    ]

    for column in feature_columns:
        mean = baseline[column].mean()
        std = baseline[column].std()

        if std == 0 or not np.isfinite(std):
            std = 1.0

        result[f"{column}_z"] = (features[column] - mean) / std

    flagged = []

    for i in range(1, 5):
        flagged.append(result[f"r{i}_mean_abs_z"] > FLAG_THRESHOLD)

    result["n_channels_flagged"] = np.column_stack(flagged).sum(axis=1)

    return result


def build_all():
    """Build telemetry features for every configured dataset."""

    print("Calculating clean twin baseline...")
    baseline = extract_raw_features("twin_clean")

    for dataset in DATASETS:
        print(f"Processing {dataset}...")

        features = extract_raw_features(dataset)
        features = standardize_features(features, baseline)

        output = os.path.join(PROC_DIR, dataset, "tel_features.csv")
        features.to_csv(output, index=False)

        print(f"{dataset}: windows={len(features)} saved={output}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract window-level telemetry features."
    )

    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--dataset", help="Dataset name")
    choice.add_argument("--all", action="store_true")

    args = parser.parse_args()

    if args.all:
        build_all()
    else:
        raise NotImplementedError(
            "Use --all so every dataset uses the same clean twin baseline."
        )


if __name__ == "__main__":
    main()