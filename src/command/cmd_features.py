"""Command features for SAT-Guard (task I1, Ibrahim).

For every 5-minute window, this script looks at the commands sent in that
window and turns them into numbers a model can learn from.

Input  (per dataset):
    data/synth/<ds>/commands.csv      time, cmd_type, seq_no, source, in_pass, label
    data/processed/<ds>/windows.csv   window_id, start_time, end_time, label, is_event
Output (per dataset):
    data/processed/<ds>/cmd_features.csv   window_id + the features below

Features (one row per window):
    cmd_count         number of commands in the window             -> flood
    gap_mean          average seconds between commands             -> flood (small)
    gap_min           shortest seconds between two commands        -> flood (small)
    dup_seq_count     commands whose seq_no was already used EARLIER -> replay
    seq_jump_mean     average |seq_no - previous seq_no| (normal ~1) -> replay / forged
    off_pass_frac     fraction of commands sent outside a ground pass -> attack
    unknown_src_count commands from an unknown source               -> attack
    type_entropy      how mixed the command types are (Shannon, bits)

Leakage rule: every feature uses only the current window or the PAST
(earlier commands). Nothing looks at future commands. Labels are never read.

Run from the repo root:
    python -m src.command.cmd_features --tag main
    python -m src.command.cmd_features --tag unseen
    python -m src.command.cmd_features --dataset test     (one dataset)
    python -m src.command.cmd_features --all              (every dataset in both tags)
"""

import argparse
import os

import numpy as np
import pandas as pd

import config

FEATURE_COLS = [
    'cmd_count', 'gap_mean', 'gap_min', 'dup_seq_count', 'seq_jump_mean',
    'off_pass_frac', 'unknown_src_count', 'type_entropy',
]

# Length of one window in seconds (30 steps x 10 s = 300 s).
WINDOW_SECONDS = config.WINDOW_STEPS * config.DT

# Source names treated as "unknown". Lower-case. Adjust once we see simulator.py.
UNKNOWN_SOURCES = {'unknown', 'unk', 'spoofed', 'unauthorized'}


def to_bool(series):
    """Turn in_pass values like 1/0, True/False, 'True'/'False' into True/False."""
    if series.dtype == bool:
        return series
    s = series.astype(str).str.strip().str.lower()
    return s.isin(['1', '1.0', 'true', 'yes', 'y'])


def entropy(values):
    """Shannon entropy in bits of a list of labels (0 if empty or one type)."""
    if len(values) == 0:
        return 0.0
    p = pd.Series(values).value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum()) + 0.0   # + 0.0 turns -0.0 into 0.0


def add_history_columns(cmds):
    """Add per-command columns that need the whole log in time order.

    Both columns only look backwards in time, so there is no future leakage.
    """
    cmds = cmds.sort_values('time', kind='stable').reset_index(drop=True)

    # True if this seq_no was already used by an EARLIER command (replay hint).
    # duplicated(keep='first') marks every repeat after the first one.
    cmds['is_dup_seq'] = cmds['seq_no'].duplicated(keep='first')

    # Jump from the previous command's seq_no. Normal traffic counts up by 1.
    cmds['seq_jump'] = cmds['seq_no'].diff().abs()   # first command -> NaN

    cmds['is_off_pass'] = ~to_bool(cmds['in_pass'])
    cmds['is_unknown_src'] = (
        cmds['source'].astype(str).str.strip().str.lower().isin(UNKNOWN_SOURCES)
    )
    return cmds


def assign_windows(cmds, windows):
    """Give each command the window_id of the window it falls in.

    A command belongs to the last window whose start_time <= command time.
    Commands after the last window's end are dropped.
    """
    windows = windows.sort_values('start_time').reset_index(drop=True)
    starts = windows['start_time'].to_numpy()
    idx = np.searchsorted(starts, cmds['time'].to_numpy(), side='right') - 1

    last_end = windows['start_time'].iloc[-1] + WINDOW_SECONDS
    keep = (idx >= 0) & (cmds['time'].to_numpy() < last_end)

    cmds = cmds.loc[keep].copy()
    cmds['window_id'] = windows['window_id'].to_numpy()[idx[keep]]
    return cmds


def window_features(group):
    """Compute the features for the commands inside one window."""
    times = group['time'].to_numpy()
    gaps = np.diff(times)
    jumps = group['seq_jump'].dropna()
    return pd.Series({
        'cmd_count': len(group),
        # Fewer than 2 commands -> no gap exists. We use the full window length
        # (300 s) rather than 0, because a gap of 0 would look like a flood.
        'gap_mean': gaps.mean() if len(gaps) else WINDOW_SECONDS,
        'gap_min': gaps.min() if len(gaps) else WINDOW_SECONDS,
        'dup_seq_count': int(group['is_dup_seq'].sum()),
        'seq_jump_mean': jumps.mean() if len(jumps) else 0.0,
        'off_pass_frac': group['is_off_pass'].mean(),
        'unknown_src_count': int(group['is_unknown_src'].sum()),
        'type_entropy': entropy(group['cmd_type']),
    })


def build_features(cmds, windows):
    """Return one row of command features per window (all windows kept)."""
    cmds = add_history_columns(cmds)
    cmds = assign_windows(cmds, windows)

    if len(cmds):
        feats = cmds.groupby('window_id').apply(window_features, include_groups=False)
    else:
        feats = pd.DataFrame(columns=FEATURE_COLS)

    # Windows with no commands: zeros, except gaps which get the full window length.
    out = windows[['window_id']].merge(feats, left_on='window_id',
                                       right_index=True, how='left')
    out[['gap_mean', 'gap_min']] = out[['gap_mean', 'gap_min']].fillna(WINDOW_SECONDS)
    out[FEATURE_COLS] = out[FEATURE_COLS].fillna(0.0)

    for col in ['cmd_count', 'dup_seq_count', 'unknown_src_count']:
        out[col] = out[col].astype(int)
    return out.sort_values('window_id').reset_index(drop=True)


def process_dataset(ds):
    cmd_path = os.path.join(config.SYNTH_DIR, ds, 'commands.csv')
    win_path = os.path.join(config.PROC_DIR, ds, 'windows.csv')
    out_path = os.path.join(config.PROC_DIR, ds, 'cmd_features.csv')

    for path in (cmd_path, win_path):
        if not os.path.exists(path):
            print(f'[skip] {ds}: missing {path}')
            return

    cmds = pd.read_csv(cmd_path)
    windows = pd.read_csv(win_path)
    feats = build_features(cmds, windows)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    feats.to_csv(out_path, index=False)
    print(f'[ok] {ds}: {len(cmds)} commands -> {len(feats)} windows -> {out_path}')


def datasets_for_tag(tag):
    t = config.TAGS[tag]
    return [t['train'], t['val']] + list(t['tests'])


def main():
    parser = argparse.ArgumentParser(description='Build per-window command features.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--tag', choices=list(config.TAGS))
    group.add_argument('--dataset')
    group.add_argument('--all', action='store_true')
    args = parser.parse_args()

    if args.dataset:
        names = [args.dataset]
    elif args.tag:
        names = datasets_for_tag(args.tag)
    else:
        names = []
        for tag in config.TAGS:
            names += [d for d in datasets_for_tag(tag) if d not in names]

    for ds in names:
        process_dataset(ds)


if __name__ == '__main__':
    main()
