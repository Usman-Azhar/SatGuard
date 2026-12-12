"""Train one digital-twin regressor per telemetry channel.

The twin learns only normal behaviour from twin_clean (zero injected events),
so later prediction errors flag unusual data. First a quick holdout score is
printed; then each model is refit on all rows and saved to models/twin.joblib.

Run from the repo root:
    python -m src.twin.train_twin
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

from config import MODELS_DIR, SEED, SYNTH_DIR
from src.twin.features import CHANNELS, twin_features

SPLIT_FRAC = 0.8   # first 80% of time trains, last 20% is the holdout


def evaluate(df, split):
    """Fit each channel on the early rows and score it on the holdout rows."""
    train, holdout = df.iloc[:split], df.iloc[split:]

    for channel in CHANNELS:
        X_train = twin_features(train, channel)
        X_hold = twin_features(holdout, channel)

        model = HistGradientBoostingRegressor(max_iter=200, random_state=SEED)
        model.fit(X_train, train[channel])

        pred = model.predict(X_hold)
        rmse = np.sqrt(mean_squared_error(holdout[channel], pred))
        print(
            f"{channel}: R2={r2_score(holdout[channel], pred):.4f} "
            f"RMSE={rmse:.4f} std={holdout[channel].std():.4f}"
        )


def fit_all(df):
    """Fit one fresh model per channel on every row and return the dict."""
    models = {}
    for channel in CHANNELS:
        X = twin_features(df, channel)
        model = HistGradientBoostingRegressor(max_iter=200, random_state=SEED)
        model.fit(X, df[channel])
        models[channel] = model
    return models


def main():
    """Score the twin on a holdout, refit on all clean data and save it."""
    path = os.path.join(SYNTH_DIR, "twin_clean", "telemetry.csv")
    df = pd.read_csv(path)

    split = int(len(df) * SPLIT_FRAC)
    evaluate(df, split)

    models = fit_all(df)
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(models, os.path.join(MODELS_DIR, "twin.joblib"))
    print(f"saved {len(models)} models to {MODELS_DIR}/twin.joblib")


if __name__ == "__main__":
    main()
