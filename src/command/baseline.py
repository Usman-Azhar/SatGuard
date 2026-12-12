"""Fixed-threshold baseline for SAT-Guard (task I3, Ibrahim).

A simple non-AI rule the full system is compared against.
A window raises an alarm if EITHER:
    (a) any raw telemetry channel (v1..v4) at any time step in the window is
        more than 3 standard deviations from its normal training mean, OR
    (b) the number of commands in the window is above the 99th percentile of
        command counts in normal training windows.

All numbers (means, standard deviations, the command limit) come from the
TRAIN dataset only (guide rule 5.5). They are saved so the report can quote them.

Inputs:
    data/synth/<ds>/telemetry.csv     time, v1, v2, v3, v4, label
    data/synth/<ds>/commands.csv      time, ...
    data/processed/<ds>/windows.csv   window_id, start_time, end_time, label, is_event
Outputs:
    models/<tag>/baseline.json                 the thresholds
    results/preds/<tag>/<ds>_baseline.csv      window_id, alarm (0 or 1)

Run from the repo root:
    python -m src.command.baseline --tag main
    python -m src.command.baseline --tag unseen
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import config
from src.command.cmd_features import assign_windows

CHANNELS = ['v1', 'v2', 'v3', 'v4']
N_STD = 3.0          # telemetry rule: more than 3 standard deviations away
CMD_PERCENTILE = 99  # command rule: above the 99th percentile of normal windows


# ---------------------------------------------------------------- loading
def read_csv(ds, kind):
    folder = config.PROC_DIR if kind == 'windows' else config.SYNTH_DIR
    path = os.path.join(folder, ds, f'{kind}.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found.')
    return pd.read_csv(path)


def commands_per_window(ds, windows):
    """Number of commands in each window (0 for windows with none)."""
    cmds = assign_windows(read_csv(ds, 'commands'), windows)
    counts = cmds.groupby('window_id').size()
    return windows['window_id'].map(counts).fillna(0).astype(int).to_numpy()


# ---------------------------------------------------------------- fit on train
def fit(train_ds):
    """Learn means, standard deviations and the command limit from TRAIN."""
    tel = read_csv(train_ds, 'telemetry')
    windows = read_csv(train_ds, 'windows')

    # Telemetry: use only time steps labelled normal (if the column exists).
    normal_tel = tel[tel['label'] == 'normal'] if 'label' in tel else tel
    means = normal_tel[CHANNELS].mean()
    stds = normal_tel[CHANNELS].std()

    # Commands: 99th percentile of counts in windows labelled normal.
    counts = commands_per_window(train_ds, windows)
    normal_counts = counts[windows['label'].to_numpy() == 'normal']
    cmd_limit = float(np.percentile(normal_counts, CMD_PERCENTILE))

    return dict(
        train_dataset=train_ds,
        n_std=N_STD,
        means=means.round(6).to_dict(),
        stds=stds.round(6).to_dict(),
        cmd_percentile=CMD_PERCENTILE,
        cmd_limit=cmd_limit,
    )


# ---------------------------------------------------------------- apply
def predict(ds, params):
    """Return a table with window_id and alarm (0 or 1) for one dataset."""
    tel = read_csv(ds, 'telemetry')
    windows = read_csv(ds, 'windows')

    # (a) telemetry rule, checked per time step, then per window.
    means = pd.Series(params['means'])
    stds = pd.Series(params['stds'])
    z = (tel[CHANNELS] - means[CHANNELS]).abs() / stds[CHANNELS]
    tel = tel.assign(out_of_range=(z > params['n_std']).any(axis=1))
    tel = assign_windows(tel, windows)
    tel_alarm = tel.groupby('window_id')['out_of_range'].any()
    tel_alarm = windows['window_id'].map(tel_alarm).fillna(False).astype(bool)

    # (b) command count rule.
    cmd_alarm = commands_per_window(ds, windows) > params['cmd_limit']

    alarm = (tel_alarm.to_numpy() | cmd_alarm).astype(int)
    return pd.DataFrame({'window_id': windows['window_id'], 'alarm': alarm}), windows


def quick_report(name, preds, windows):
    """Print detection rate and false-alarm rate (just to sanity-check)."""
    is_event = windows['label'].to_numpy() != 'normal'
    alarm = preds['alarm'].to_numpy() == 1
    det = alarm[is_event].mean() if is_event.any() else float('nan')
    fa = alarm[~is_event].mean() if (~is_event).any() else float('nan')
    print(f'    {name}: alarms on {det:.1%} of event windows, '
          f'false alarms on {fa:.1%} of normal windows')


# ---------------------------------------------------------------- main flow
def run(tag):
    t = config.TAGS[tag]
    model_dir = os.path.join(config.MODELS_DIR, tag)
    pred_dir = os.path.join(config.PRED_DIR, tag)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)

    params = fit(t['train'])
    with open(os.path.join(model_dir, 'baseline.json'), 'w') as f:
        json.dump(params, f, indent=2)
    print(f'[{tag}] thresholds from {t["train"]}: '
          f'cmd_limit={params["cmd_limit"]:.1f} commands per window')

    for ds in [t['val']] + list(t['tests']):
        try:
            preds, windows = predict(ds, params)
        except FileNotFoundError as e:
            print(f'[skip] {ds}: {e}')
            continue
        path = os.path.join(pred_dir, f'{ds}_baseline.csv')
        preds.to_csv(path, index=False)
        print(f'[ok] {path} ({len(preds)} rows)')
        quick_report(ds, preds, windows)


def main():
    parser = argparse.ArgumentParser(description='Fixed-threshold baseline.')
    parser.add_argument('--tag', choices=list(config.TAGS), required=True)
    run(parser.parse_args().tag)


if __name__ == '__main__':
    main()
