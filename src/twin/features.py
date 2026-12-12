"""Input features for the digital twin: orbital context plus the other channels.

Each channel is predicted from the satellite's position in its orbit and from
the remaining channels. The target channel is left out of its own inputs so
the twin cannot simply copy the answer, and its prediction error (residual)
becomes the anomaly signal.

Run from the repo root:
    python -m src.twin.features
"""
import os

import numpy as np
import pandas as pd

from config import DT, ORBIT_STEPS, PASS_LEN, PASS_START, SYNTH_DIR

CHANNELS = ["v1", "v2", "v3", "v4"]


def twin_features(df, target):
    """Build the twin's input table for one target channel."""
    # Position inside the current orbit, as a number of steps.
    phase = (df["time"] / DT) % ORBIT_STEPS

    # Smooth encoding of the orbit position: a point on the unit circle.
    angle = 2 * np.pi * phase / ORBIT_STEPS

    # Other channels serve as inputs (everything except the target).
    others = [c for c in CHANNELS if c != target]

    X = pd.DataFrame({
        "sin_phase": np.sin(angle),
        "cos_phase": np.cos(angle),
        "in_pass": ((phase >= PASS_START) & (phase < PASS_START + PASS_LEN)).astype(int),
    })
    for c in others:
        X[c] = df[c].to_numpy()

    return X


def main():
    """Show the feature table for the clean twin with target v1."""
    path = os.path.join(SYNTH_DIR, "twin_clean", "telemetry.csv")
    telemetry = pd.read_csv(path)

    X = twin_features(telemetry, "v1")
    print(f"shape: {X.shape}")
    print("columns:", list(X.columns))
    print(f"mean in_pass: {X['in_pass'].mean():.3f}")


if __name__ == "__main__":
    main()
