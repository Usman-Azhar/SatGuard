"""Command models for SAT-Guard (task I2, Ibrahim).

Trains three models on the per-window command features:
    1. Random Forest   (supervised)  -> p_flood, p_replay       MUST
    2. XGBoost         (supervised)  -> compared with RF on val  SHOULD
    3. Isolation Forest (unsupervised) -> if_score_cmd           MUST

Supervised target per window:
    attack_flood, attack_replay, or other (normal, faults and fdi all = other)

The Isolation Forest only sees windows labelled normal or fault, so anything
that looks unusual on the command link (for example a replay it never saw)
gets a high score. Higher if_score_cmd = more anomalous.

Leakage rule (guide 5.5): models learn from the TRAIN dataset only. Val is
used to compare RF vs XGBoost. Prediction files are written for val and the
test sets, never for train.

Inputs:
    data/processed/<ds>/cmd_features.csv   (from cmd_features.py)
    data/processed/<ds>/windows.csv        (label column, from Usman)
Outputs:
    models/<tag>/cmd_rf.joblib, cmd_xgb.joblib, cmd_iforest.joblib, cmd_meta.joblib
    results/preds/<tag>/<ds>_cmd.csv       window_id, p_flood, p_replay, if_score_cmd
    results/tables/cmd_rf_vs_xgb_<tag>.csv (val scores, for report Table 3)

Run from the repo root:
    python -m src.command.train_cmd_models --tag main
    python -m src.command.train_cmd_models --tag unseen
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

import config
from src.command.cmd_features import FEATURE_COLS

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except ImportError:          # XGBoost is SHOULD, not MUST: carry on without it.
    HAVE_XGB = False

ATTACK_CLASSES = ['attack_flood', 'attack_replay']


# ---------------------------------------------------------------- loading
def load_dataset(ds):
    """Return a table with window_id, the features and the true label."""
    feat_path = os.path.join(config.PROC_DIR, ds, 'cmd_features.csv')
    win_path = os.path.join(config.PROC_DIR, ds, 'windows.csv')
    for path in (feat_path, win_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f'{path} not found. Run make_windows.py and cmd_features.py first.')
    feats = pd.read_csv(feat_path)
    wins = pd.read_csv(win_path)[['window_id', 'label']]
    return feats.merge(wins, on='window_id', how='inner')


def cmd_target(labels):
    """Map the six classes to attack_flood / attack_replay / other."""
    return labels.where(labels.isin(ATTACK_CLASSES), 'other')


# ---------------------------------------------------------------- models
def train_rf(X, y):
    rf = RandomForestClassifier(
        n_estimators=300, class_weight='balanced',
        random_state=config.SEED, n_jobs=-1)
    rf.fit(X, y)
    return rf


class XGBWrapper:
    """Small wrapper so XGBoost takes and returns text labels like the RF."""

    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.1,
            random_state=config.SEED, n_jobs=-1, eval_metric='mlogloss')

    def fit(self, X, y):
        self.classes_ = np.array(sorted(y.unique()))
        y_num = pd.Series(y).map({c: i for i, c in enumerate(self.classes_)})
        # Balanced sample weights = the XGBoost version of class_weight='balanced'.
        self.model.fit(X, y_num, sample_weight=compute_sample_weight('balanced', y))
        return self

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        if proba.ndim == 1:                      # only one class seen
            proba = proba.reshape(-1, 1)
        return proba

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def train_iforest(X):
    iso = IsolationForest(n_estimators=300, contamination='auto',
                          random_state=config.SEED, n_jobs=-1)
    iso.fit(X)
    return iso


def class_prob(model, X, cls):
    """Probability of class `cls`, or 0 if the model never saw that class."""
    classes = list(model.classes_)
    if cls not in classes:
        return np.zeros(len(X))
    return model.predict_proba(X)[:, classes.index(cls)]


def iforest_score(iso, X):
    # score_samples: higher = more normal. Flip the sign so higher = more anomalous.
    return -iso.score_samples(X)


# ---------------------------------------------------------------- evaluation
def compare_on_val(models, X_val, y_val):
    """Precision / recall / F1 per attack class and macro-F1 over attack classes."""
    rows = []
    for name, model in models.items():
        pred = model.predict(X_val)
        attack_labels = [c for c in ATTACK_CLASSES if c in set(y_val) | set(pred)]
        p, r, f, s = precision_recall_fscore_support(
            y_val, pred, labels=attack_labels, average=None, zero_division=0)
        for cls, pi, ri, fi, si in zip(attack_labels, p, r, f, s):
            rows.append(dict(model=name, cls=cls, precision=pi, recall=ri,
                             f1=fi, support=int(si)))
        macro = f1_score(y_val, pred, labels=attack_labels, average='macro',
                         zero_division=0) if attack_labels else 0.0
        rows.append(dict(model=name, cls='macro_attack', precision=np.nan,
                         recall=np.nan, f1=macro, support=int(len(y_val))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main flow
def run(tag):
    t = config.TAGS[tag]
    model_dir = os.path.join(config.MODELS_DIR, tag)
    pred_dir = os.path.join(config.PRED_DIR, tag)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(config.TABLE_DIR, exist_ok=True)

    # 1. Train set only.
    train = load_dataset(t['train'])
    X_tr, y_tr = train[FEATURE_COLS], cmd_target(train['label'])
    print(f'[{tag}] train={t["train"]}: {len(train)} windows')
    print(y_tr.value_counts().to_string())
    if 'attack_replay' not in set(y_tr):
        print(f'[{tag}] no replay in training data -> p_replay will be 0; '
              'the Isolation Forest score has to catch replay.')

    models = {'random_forest': train_rf(X_tr, y_tr)}
    if HAVE_XGB:
        models['xgboost'] = XGBWrapper().fit(X_tr, y_tr)
    else:
        print('[warn] xgboost not installed, using Random Forest only.')

    normal_or_fault = train['label'].eq('normal') | train['label'].str.startswith('fault')
    iso = train_iforest(X_tr[normal_or_fault])

    # 2. Compare RF vs XGBoost on val and keep the better one.
    val = load_dataset(t['val'])
    table = compare_on_val(models, val[FEATURE_COLS], cmd_target(val['label']))
    table_path = os.path.join(config.TABLE_DIR, f'cmd_rf_vs_xgb_{tag}.csv')
    table.to_csv(table_path, index=False)
    print(f'\n[{tag}] val comparison ({t["val"]}):')
    print(table.round(3).to_string(index=False))

    macro = table[table['cls'] == 'macro_attack'].set_index('model')['f1']
    best = macro.idxmax()   # ties go to random_forest (listed first)
    print(f'[{tag}] chosen model: {best}  (macro attack F1 on val = {macro[best]:.3f})')

    # 3. Save models.
    joblib.dump(models['random_forest'], os.path.join(model_dir, 'cmd_rf.joblib'))
    if 'xgboost' in models:
        joblib.dump(models['xgboost'], os.path.join(model_dir, 'cmd_xgb.joblib'))
    joblib.dump(iso, os.path.join(model_dir, 'cmd_iforest.joblib'))
    joblib.dump(dict(best=best, features=FEATURE_COLS),
                os.path.join(model_dir, 'cmd_meta.joblib'))

    # 4. Prediction files for val and every test set (contract 5.4).
    chosen = models[best]
    for ds in [t['val']] + list(t['tests']):
        try:
            data = val if ds == t['val'] else load_dataset(ds)
        except FileNotFoundError as e:
            print(f'[skip] {ds}: {e}')
            continue
        X = data[FEATURE_COLS]
        out = pd.DataFrame({
            'window_id': data['window_id'],
            'p_flood': class_prob(chosen, X, 'attack_flood'),
            'p_replay': class_prob(chosen, X, 'attack_replay'),
            'if_score_cmd': iforest_score(iso, X),
        })
        path = os.path.join(pred_dir, f'{ds}_cmd.csv')
        out.to_csv(path, index=False)
        print(f'[ok] {path} ({len(out)} rows)')

        # Quick check for the report: does the Isolation Forest score replay
        # windows higher than normal ones? (Most useful in the unseen tag.)
        is_replay = data['label'].eq('attack_replay').to_numpy()
        is_normal = data['label'].eq('normal').to_numpy()
        if is_replay.any() and is_normal.any():
            score = out['if_score_cmd'].to_numpy()
            keep = is_replay | is_normal
            auc = roc_auc_score(is_replay[keep], score[keep])
            print(f'     if_score_cmd: replay mean {score[is_replay].mean():.3f}, '
                  f'normal mean {score[is_normal].mean():.3f}, '
                  f'AUC replay vs normal {auc:.3f}')


def main():
    parser = argparse.ArgumentParser(description='Train command-side models.')
    parser.add_argument('--tag', choices=list(config.TAGS), required=True)
    run(parser.parse_args().tag)


if __name__ == '__main__':
    main()
