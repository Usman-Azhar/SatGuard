"""Generate every synthetic dataset listed in config.DATASETS.

Each dataset is written to data/synth/<name>/ as telemetry.csv, commands.csv
and events.csv. Already-generated datasets are skipped unless --force is given.

Run from the repo root:
    python -m src.data.generate_datasets
    python -m src.data.generate_datasets --only twin_clean
    python -m src.data.generate_datasets --force
"""
import argparse
import os

from config import DATASETS, SYNTH_DIR
from src.data.simulator import generate


def dataset_path(name):
    """Return the folder where one dataset's CSV files live."""
    return os.path.join(SYNTH_DIR, name)


def already_done(path):
    """True when all three output files exist in the folder."""
    names = ["telemetry.csv", "commands.csv", "events.csv"]
    return all(os.path.isfile(os.path.join(path, n)) for n in names)


def build_one(name, force=False):
    """Generate one dataset and save it, unless it exists and force is off."""
    path = dataset_path(name)

    # Skip finished datasets so re-runs stay fast.
    if not force and already_done(path):
        print(f"{name}: skipped (files already exist)")
        return

    settings = DATASETS[name]

    # Simulate telemetry, commands and ground-truth events.
    telemetry, commands, events = generate(
        n_orbits=settings["orbits"],
        seed=settings["seed"],
        noise=settings["noise"],
        event_types=settings["events"],
        mean_gap_orbits=settings["gap"],
    )

    # Create the output folder and write the three tables.
    os.makedirs(path, exist_ok=True)
    telemetry.to_csv(os.path.join(path, "telemetry.csv"), index=False)
    commands.to_csv(os.path.join(path, "commands.csv"), index=False)
    events.to_csv(os.path.join(path, "events.csv"), index=False)

    print(f"{name}: telemetry={len(telemetry)} commands={len(commands)} events={len(events)}")


def main():
    """Parse command-line options and generate the requested datasets."""
    parser = argparse.ArgumentParser(description="Generate SAT-Guard synthetic datasets.")
    parser.add_argument("--only", choices=list(DATASETS), help="generate just this dataset")
    parser.add_argument("--force", action="store_true", help="regenerate even if files exist")
    args = parser.parse_args()

    # Either one chosen dataset or all of them, in config order.
    names = [args.only] if args.only else list(DATASETS)
    for name in names:
        build_one(name, force=args.force)


if __name__ == "__main__":
    main()
