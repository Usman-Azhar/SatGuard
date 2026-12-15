"""Run the whole SAT-Guard pipeline in order (python -m calls, one per stage).

Usage (from the repo root):
    python run_all.py                       run every stage
    python run_all.py --until make_residuals  stop after that stage
    python run_all.py --list                just print the stage names

Stops at the first failing stage. A stage whose module file does not exist is
printed as SKIPPED. Stage names are the short names shown by --list.
"""
import argparse
import os
import subprocess
import sys
import time

# (stage name, module, extra arguments). Order matters: each stage needs the
# files written by the stages above it.
STAGES = [
    ("generate_datasets", "src.data.generate_datasets", []),
    ("check_datasets", "src.data.check_datasets", []),
    ("make_windows", "src.data.make_windows", ["--all"]),
    ("train_twin", "src.twin.train_twin", []),
    ("make_residuals", "src.twin.make_residuals", ["--all"]),
    ("tel_features", "src.telemetry.tel_features", ["--all"]),
    ("cmd_features", "src.command.cmd_features", ["--all"]),
    ("train_cmd_main", "src.command.train_cmd_models", ["--tag", "main"]),
    ("train_cmd_unseen", "src.command.train_cmd_models", ["--tag", "unseen"]),
    ("baseline_main", "src.command.baseline", ["--tag", "main"]),
    ("baseline_unseen", "src.command.baseline", ["--tag", "unseen"]),
    # These two handle both tags themselves; the autoencoder must come second
    # because it adds a column to the file the Isolation Forest writes.
    ("train_iforest", "src.telemetry.train_iforest", []),
    ("train_autoencoder", "src.telemetry.train_autoencoder", []),
    ("train_fusion_main", "src.fusion.train_fusion", ["--tag", "main"]),
    ("train_fusion_unseen", "src.fusion.train_fusion", ["--tag", "unseen"]),
    ("experiments_main", "src.evaluation.run_experiments", ["--tag", "main"]),
    ("experiments_unseen", "src.evaluation.run_experiments", ["--tag", "unseen"]),
]


def module_exists(module):
    """True if the .py file of a module like src.data.x is in the repo."""
    return os.path.isfile(module.replace(".", os.sep) + ".py")


def main():
    parser = argparse.ArgumentParser(description="Run the SAT-Guard pipeline.")
    parser.add_argument("--until", help="stop after this stage name")
    parser.add_argument("--list", action="store_true", help="print stage names")
    args = parser.parse_args()

    names = [s[0] for s in STAGES]
    if args.list:
        print("\n".join(names))
        return
    if args.until and args.until not in names:
        sys.exit(f"Unknown stage '{args.until}'. Choose from: {', '.join(names)}")

    start_all = time.time()
    for name, module, extra in STAGES:
        if not module_exists(module):
            print(f"[{name}] SKIPPED (not written yet)")
        else:
            print(f"\n=== [{name}] python -m {module} {' '.join(extra)}")
            start = time.time()
            result = subprocess.run([sys.executable, "-m", module] + extra)
            print(f"[{name}] took {time.time() - start:.1f} s")
            if result.returncode != 0:
                sys.exit(f"Stage '{name}' failed (exit code {result.returncode}). Stopping.")
        if name == args.until:
            break
    print(f"\nDone in {time.time() - start_all:.1f} s")


if __name__ == "__main__":
    main()