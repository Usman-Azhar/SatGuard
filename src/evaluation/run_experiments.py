"""Build the result tables and confusion heatmaps from the prediction files.

Run from the repo root:
    python -m src.evaluation.run_experiments --tag main
    python -m src.evaluation.run_experiments --tag unseen
    python -m src.evaluation.run_experiments --tag main --mock   (fake data test)

Rules (leakage): thresholds come from the VAL dataset only (99th percentile of
the score on val windows whose true label is normal). Test data is never used
to choose a threshold. Every number is computed, nothing is typed by hand.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.evaluation.metrics import (
    binary_metrics, confusion, delay_summary, detection_delays,
    per_class_metrics,
)

NORMAL = "normal"


class Paths:
    """Where input and output files live (real repo or a mock sandbox)."""

    def __init__(self, root=".", out_root="results"):
        self.synth = os.path.join(root, config.SYNTH_DIR)
        self.proc = os.path.join(root, config.PROC_DIR)
        self.pred = os.path.join(root, config.PRED_DIR)
        self.tables = os.path.join(out_root, "tables")
        self.figs = os.path.join(out_root, "figures")


# ------------------------------------------------------------------ loading
def load_scores(paths, tag, ds):
    """Join windows with cmd, tel and baseline predictions on window_id."""
    windows = pd.read_csv(os.path.join(paths.proc, ds, "windows.csv"))
    pred_dir = os.path.join(paths.pred, tag)
    for kind in ("cmd", "tel", "baseline"):
        part = pd.read_csv(os.path.join(pred_dir, f"{ds}_{kind}.csv"))
        windows = windows.merge(part, on="window_id", how="left")
    return windows


def load_events(paths, ds):
    """Read the true event list of a dataset."""
    return pd.read_csv(os.path.join(paths.synth, ds, "events.csv"))


def load_final(paths, tag, ds, windows):
    """Read the fusion output and check it matches the windows file."""
    final = pd.read_csv(os.path.join(paths.pred, tag, f"{ds}_final.csv"))
    final = final.set_index("window_id").loc[windows["window_id"]].reset_index()
    same = (final["true_label"].to_numpy() == windows["label"].to_numpy()).all()
    if not same:
        raise ValueError(f"{ds}: true_label in final.csv differs from windows.csv")
    return final


# --------------------------------------------------------------- thresholds
def pick_thresholds(val):
    """99th percentile of each score on the NORMAL windows of val."""
    normal = val[val["label"] == NORMAL]
    if len(normal) == 0:
        raise ValueError("val has no normal windows")
    return {
        "if_score_cmd": float(normal["if_score_cmd"].quantile(0.99)),
        "if_score_tel": float(normal["if_score_tel"].quantile(0.99)),
    }


# ------------------------------------------------------------------- alarms
def command_alarm(df, thr):
    """Command-only alarm: flood/replay probability or odd command score."""
    return ((df["p_flood"] > 0.5) | (df["p_replay"] > 0.5)
            | (df["if_score_cmd"] > thr["if_score_cmd"])).to_numpy()


def telemetry_alarm(df, thr):
    """Telemetry-only alarm: telemetry Isolation Forest score above threshold."""
    return (df["if_score_tel"] > thr["if_score_tel"]).to_numpy()


# ------------------------------------------------------------------ scoring
def score_setup(name, windows, events, alarm):
    """One row of table 1 for one alarm vector."""
    y_pred = np.where(alarm, "event", NORMAL)
    row = {"setup": name}
    row.update(binary_metrics(windows["label"], y_pred, normal=NORMAL))
    summary = delay_summary(detection_delays(windows, events, alarm))
    row["mean_delay_s"] = summary["mean_delay"]
    row["miss_rate"] = summary["miss_rate"]
    return row


def save_heatmap(cm, ds, tag, paths):
    """Save a confusion matrix picture (colour = share of the true row)."""
    values = cm.to_numpy().astype(float)
    sums = values.sum(axis=1, keepdims=True)
    share = np.divide(values, sums, out=np.zeros_like(values), where=sums > 0)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    n = len(cm)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(cm.columns, rotation=40, ha="right")
    ax.set_yticklabels(cm.index)
    for i in range(n):
        for j in range(n):
            color = "white" if share[i, j] > 0.5 else "black"
            ax.text(j, i, int(values[i, j]), ha="center", va="center", color=color)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix: {ds} ({tag})")
    fig.tight_layout()
    os.makedirs(paths.figs, exist_ok=True)
    fig.savefig(os.path.join(paths.figs, f"confusion_{ds}.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- main
def run(tag, paths):
    """Create all tables for one tag."""
    settings = config.TAGS[tag]
    out = os.path.join(paths.tables, tag)
    os.makedirs(out, exist_ok=True)

    # 1) thresholds from VAL only
    val = load_scores(paths, tag, settings["val"])
    thr = pick_thresholds(val)
    print(f"[{tag}] thresholds from {settings['val']} (normal windows, p99): {thr}")

    table1, table2, table4, table5 = [], [], [], []
    for ds in settings["tests"]:
        windows = load_scores(paths, tag, ds)
        events = load_events(paths, ds)
        final = load_final(paths, tag, ds, windows)

        alarms = {
            "fixed thresholds": windows["alarm"].to_numpy() == 1,
            "command only": command_alarm(windows, thr),
            "telemetry only": telemetry_alarm(windows, thr),
            "full system": (final["pred_label"] != NORMAL).to_numpy(),
        }
        for name, alarm in alarms.items():
            row = score_setup(name, windows, events, alarm)
            row["dataset"] = ds
            table1.append(row)

        # six-class results of the full system
        y_true, y_pred = windows["label"], final["pred_label"]
        pc = per_class_metrics(y_true, y_pred, config.CLASSES)
        pc.insert(0, "dataset", ds)
        table2.append(pc)
        cm = confusion(y_true, y_pred, config.CLASSES)
        cm.to_csv(os.path.join(out, f"confusion_{ds}.csv"))
        save_heatmap(cm, ds, tag, paths)

        macro_f1 = float(pc.loc[pc["class"] == "macro", "f1"].iloc[0])
        far = binary_metrics(y_true, y_pred)["false_alarm_rate"]
        table4.append({"dataset": ds, "macro_f1": macro_f1, "false_alarm_rate": far})

        # replay recall (only meaningful when the dataset has replay windows)
        if ds == "test_replay":
            is_replay = (windows["label"] == "attack_replay").to_numpy()
            if is_replay.sum() > 0:
                detectors = {
                    "full system": alarms["full system"],
                    "command Random Forest alone (p_replay>0.5)":
                        (windows["p_replay"] > 0.5).to_numpy(),
                    "command Isolation Forest alone (val threshold)":
                        (windows["if_score_cmd"] > thr["if_score_cmd"]).to_numpy(),
                }
                for name, alarm in detectors.items():
                    table5.append({
                        "detector": name,
                        "replay_windows": int(is_replay.sum()),
                        "replay_recall": float(alarm[is_replay].mean()),
                    })
        print(f"[{tag}] {ds}: macro F1 {macro_f1:.3f}, false alarm rate {far:.4f}")

    pd.DataFrame(table1)[["dataset", "setup", "precision", "recall", "f1",
                          "false_alarm_rate", "mean_delay_s", "miss_rate"]
                         ].to_csv(os.path.join(out, "table1_setups.csv"), index=False)
    pd.concat(table2).to_csv(os.path.join(out, "table2_classes.csv"), index=False)
    if tag == "main":
        pd.DataFrame(table4).to_csv(os.path.join(out, "table4_robustness.csv"), index=False)
    if tag == "unseen":
        pd.DataFrame(table5).to_csv(os.path.join(out, "table5_unseen.csv"), index=False)
    print(f"[{tag}] tables written to {out}")


# --------------------------------------------------------------------- mock
def make_mock(tag, root):
    """Write fake but valid windows, events and predictions into `root`."""
    rng = np.random.default_rng(config.SEED)
    s = config.TAGS[tag]
    step = config.WINDOW_STEPS * config.DT
    for ds in [s["val"]] + list(s["tests"]):
        n = 600
        label = np.full(n, NORMAL, dtype=object)
        starts = rng.choice(np.arange(5, n - 5, 12), size=40, replace=False)
        events = []
        for st in starts:
            cls = config.CLASSES[rng.integers(1, len(config.CLASSES))]
            label[st:st + 2] = cls
            events.append({"kind": cls.split("_")[-1], "class": cls,
                           "start_time": st * step, "end_time": (st + 2) * step})
        win = pd.DataFrame({"window_id": np.arange(n),
                            "start_time": np.arange(n) * step,
                            "end_time": (np.arange(n) + 1) * step,
                            "label": label, "is_event": (label != NORMAL).astype(int)})
        ev = (label != NORMAL)
        os.makedirs(os.path.join(root, config.PROC_DIR, ds), exist_ok=True)
        win.to_csv(os.path.join(root, config.PROC_DIR, ds, "windows.csv"), index=False)
        os.makedirs(os.path.join(root, config.SYNTH_DIR, ds), exist_ok=True)
        pd.DataFrame(events).to_csv(os.path.join(root, config.SYNTH_DIR, ds, "events.csv"), index=False)

        pdir = os.path.join(root, config.PRED_DIR, tag)
        os.makedirs(pdir, exist_ok=True)
        bump = ev * 0.5
        pd.DataFrame({"window_id": win["window_id"],
                      "p_flood": rng.random(n) * 0.4, "p_replay": rng.random(n) * 0.4,
                      "if_score_cmd": rng.random(n) + bump}).to_csv(
            os.path.join(pdir, f"{ds}_cmd.csv"), index=False)
        pd.DataFrame({"window_id": win["window_id"],
                      "if_score_tel": rng.random(n) + bump,
                      "ae_score_tel": rng.random(n), "n_channels_flagged": 0}).to_csv(
            os.path.join(pdir, f"{ds}_tel.csv"), index=False)
        pd.DataFrame({"window_id": win["window_id"],
                      "alarm": (rng.random(n) < 0.1 + 0.4 * ev).astype(int)}).to_csv(
            os.path.join(pdir, f"{ds}_baseline.csv"), index=False)
        pred = np.where(rng.random(n) < 0.8, label, NORMAL)
        pd.DataFrame({"window_id": win["window_id"], "start_time": win["start_time"],
                      "true_label": label, "pred_label": pred,
                      "risk_score": 50.0, "risk_level": "Medium", "reason": "mock"}).to_csv(
            os.path.join(pdir, f"{ds}_final.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description="Make result tables and heatmaps.")
    parser.add_argument("--tag", choices=list(config.TAGS), required=True)
    parser.add_argument("--mock", action="store_true",
                        help="use fake prediction files; outputs go to results/_mock")
    args = parser.parse_args()
    if args.mock:
        root = os.path.join("results", "_mock", "inputs")
        make_mock(args.tag, root)
        run(args.tag, Paths(root=root, out_root=os.path.join("results", "_mock")))
    else:
        run(args.tag, Paths())


if __name__ == "__main__":
    main()