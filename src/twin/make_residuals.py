"""Turn the trained twin into per-sample residuals for every dataset.

Residual r_i = observed v_i - twin prediction. Large residuals mean the
telemetry left normal behaviour. Models are reused, never retrained here.

Run from the repo root:
    python -m src.twin.make_residuals --dataset test
    python -m src.twin.make_residuals --all
"""
import argparse
import os

import joblib
import pandas as pd

from config import DATASETS, MODELS_DIR, PROC_DIR, SYNTH_DIR
from src.twin.features import CHANNELS, twin_features


def residuals_for(df, models):
    """Return time plus one residual column per channel."""
    out = pd.DataFrame({"time": df["time"]})
    for i, channel in enumerate(CHANNELS, start=1):
        X = twin_features(df, channel)
        pred = models[channel].predict(X)
        out[f"r{i}"] = df[channel].to_numpy() - pred
    return out


def build(name, models):
    """Compute residuals for one dataset and save them to processed/."""
    path = os.path.join(SYNTH_DIR, name, "telemetry.csv")
    df = pd.read_csv(path)

    residuals = residuals_for(df, models)

    out_dir = os.path.join(PROC_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    residuals.to_csv(os.path.join(out_dir, "residuals.csv"), index=False)
    return residuals


def main():
    """Load the twin once, then process one dataset or all of them."""
    parser = argparse.ArgumentParser(description="Compute twin residuals.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--dataset", help="dataset name under data/synth/")
    choice.add_argument("--all", action="store_true", help="process every dataset")
    args = parser.parse_args()

    models = joblib.load(os.path.join(MODELS_DIR, "twin.joblib"))

    names = list(DATASETS) if args.all else [args.dataset]
    for name in names:
        residuals = build(name, models)
        print(f"{name}: residuals={len(residuals)}")


if __name__ == "__main__":
    main()
