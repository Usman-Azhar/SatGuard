
"""Generate noise-augmented telemetry features using the frozen digital twin."""

import os

import joblib
import numpy as np
import pandas as pd

from config import (
    DATASETS,
    MODELS_DIR,
    PROC_DIR,
    SEED,
    SYNTH_DIR,
    WINDOW_STEPS,
)
from src.telemetry.tel_features import (
    CHANNELS,
    FLAG_THRESHOLD,
    extract_raw_features,
    standardize_features,
)
from src.twin.make_residuals import residuals_for


# Additional datasets are generated from existing noise-level-1 data.
SOURCE_DATASETS = [
    "train_all",
    "val",
    "train_noreplay",
    "val_noreplay",
]

NOISE_LEVELS = [2, 3]

# Original measurement-noise standard deviations at level 1.
BASE_NOISE = {
    "v1": 0.05,
    "v2": 0.20,
    "v3": 1.50,
    "v4": 0.01,
}


def extract_augmented_features(telemetry, residuals, windows):
    """Extract the same raw window features as the original H1 pipeline."""

    if not np.array_equal(telemetry["time"], residuals["time"]):
        raise ValueError("Telemetry and residual timestamps do not match.")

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
                f"Window {window.window_id}: "
                f"expected {WINDOW_STEPS} samples, got {len(raw)}."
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


def augment_telemetry(telemetry, level, rng):
    """Increase measurement noise from level 1 to the requested level."""

    augmented = telemetry.copy()

    for channel, base_std in BASE_NOISE.items():
        additional_std = base_std * np.sqrt(level**2 - 1)

        noise = rng.normal(
            loc=0.0,
            scale=additional_std,
            size=len(augmented),
        )

        augmented[channel] = (
            augmented[channel].to_numpy(dtype=float) + noise
        )

    return augmented


def generate_one(dataset, level, models, baseline):
    """Generate one augmented dataset and save its features."""

    source_dir = os.path.join(SYNTH_DIR, dataset)
    proc_dir = os.path.join(PROC_DIR, dataset)

    telemetry = pd.read_csv(
        os.path.join(source_dir, "telemetry.csv")
    )
    windows = pd.read_csv(
        os.path.join(proc_dir, "windows.csv")
    )

    # Stable, reproducible seed for each dataset and noise level.
    dataset_index = SOURCE_DATASETS.index(dataset)
    rng = np.random.default_rng(
        SEED + dataset_index * 100 + level
    )

    augmented = augment_telemetry(telemetry, level, rng)

    # Recalculate residuals using the existing frozen digital twin.
    residuals = residuals_for(augmented, models)

    # Reuse the original H1 feature calculations and clean baseline.
    raw_features = extract_augmented_features(
        augmented, residuals, windows
    )
    features = standardize_features(raw_features, baseline)

    output_dir = os.path.join(
        "data", "augmented", f"{dataset}_noise{level}"
    )
    os.makedirs(output_dir, exist_ok=True)

    augmented.to_csv(
        os.path.join(output_dir, "telemetry.csv"), index=False
    )
    residuals.to_csv(
        os.path.join(output_dir, "residuals.csv"), index=False
    )
    features.to_csv(
        os.path.join(output_dir, "tel_features.csv"), index=False
    )

    print(
        f"{dataset}/noise{level}: "
        f"windows={len(features)}, "
        f"saved={output_dir}"
    )


def main():
    """Generate all configured training and validation augmentations."""

    print("Loading frozen digital twin...")
    models = joblib.load(
        os.path.join(MODELS_DIR, "twin.joblib")
    )

    print("Calculating clean twin baseline...")
    baseline = extract_raw_features("twin_clean")

    for dataset in SOURCE_DATASETS:
        if dataset not in DATASETS:
            raise ValueError(
                f"{dataset} is not configured in config.py"
            )

        for level in NOISE_LEVELS:
            print(f"\nGenerating {dataset}, noise level {level}...")
            generate_one(dataset, level, models, baseline)

    print("\nNoise augmentation generation complete.")


if __name__ == "__main__":
    main()
