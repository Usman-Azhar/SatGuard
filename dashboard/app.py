"""SAT-Guard dashboard (task I4, Ibrahim).

Shows, for one dataset:
    - the latest risk level as a big number
    - the telemetry timeline (v1..v4) with alert windows shaded by risk level
    - the risk score over time
    - a table of alerts: time, predicted class, risk level, reason

Data it reads (file contracts, guide 5.4):
    results/preds/<tag>/<ds>_final.csv   window_id, start_time, true_label,
                                         pred_label, risk_score, risk_level, reason
    data/synth/<ds>/telemetry.csv        time, v1, v2, v3, v4, label

If no final.csv files exist yet, it runs on built-in DEMO data so the layout
can be built and shown before the real pipeline is finished.

Run from the repo root:
    streamlit run dashboard/app.py
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


# ---------------------------------------------------------------- find repo root
def find_root():
    """Walk up from this file until we find config.py (the repo root)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        if os.path.exists(os.path.join(here, 'config.py')):
            return here
        here = os.path.dirname(here)
    return os.getcwd()


ROOT = find_root()
sys.path.insert(0, ROOT)
import config  # noqa: E402

CHANNELS = ['v1', 'v2', 'v3', 'v4']
LEVEL_ORDER = ['Low', 'Medium', 'High']
LEVEL_COLOUR = {'Low': '#2e7d32', 'Medium': '#f9a825', 'High': '#c62828'}
CLASS_NAME = {
    'normal': 'Normal',
    'fault_freeze_offset': 'Fault: sensor freeze / offset',
    'fault_battery_thermal': 'Fault: battery thermal',
    'attack_flood': 'Attack: command flooding',
    'attack_replay': 'Attack: command replay',
    'attack_fdi': 'Attack: false-data injection',
}
WINDOW_SECONDS = config.WINDOW_STEPS * config.DT


# ---------------------------------------------------------------- data loading
def available_runs():
    """Return {tag: [dataset, ...]} for every *_final.csv that exists."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(ROOT, config.PRED_DIR, '*', '*_final.csv'))):
        tag = os.path.basename(os.path.dirname(path))
        ds = os.path.basename(path)[:-len('_final.csv')]
        runs.setdefault(tag, []).append(ds)
    return runs


@st.cache_data
def load_final(tag, ds):
    df = pd.read_csv(os.path.join(ROOT, config.PRED_DIR, tag, f'{ds}_final.csv'))
    return df.sort_values('start_time').reset_index(drop=True)


@st.cache_data
def load_telemetry(ds):
    path = os.path.join(ROOT, config.SYNTH_DIR, ds, 'telemetry.csv')
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data
def demo_data(n_windows=300, seed=config.SEED):
    """Fake final.csv + telemetry in the agreed format, for building the UI."""
    rng = np.random.default_rng(seed)
    labels = np.array(['normal'] * n_windows, dtype=object)
    events = ['attack_flood', 'attack_replay', 'attack_fdi',
              'fault_freeze_offset', 'fault_battery_thermal']
    for i, start in enumerate(range(20, n_windows - 10, 25)):
        labels[start:start + rng.integers(2, 5)] = events[i % len(events)]

    reasons = {
        'attack_flood': 'Attack (flooding): {n} commands in 5 minutes from unknown source (normal is about 3).',
        'attack_replay': 'Attack (replay): {n} reused sequence numbers seen in this window.',
        'attack_fdi': 'Attack (false-data injection): 2 channels off the twin at the same time.',
        'fault_freeze_offset': 'Fault (freeze/offset): v2 barely changing, commands normal.',
        'fault_battery_thermal': 'Fault (battery thermal): v1 drifting away from the twin, commands normal.',
    }
    pred = labels.copy()
    flip = rng.random(n_windows) < 0.03          # a few mistakes, like a real model
    pred[flip] = rng.choice(events + ['normal'], flip.sum())

    risk = np.where(pred == 'normal', rng.uniform(2, 25, n_windows),
                    rng.uniform(55, 98, n_windows)).round(1)
    level = np.select([risk > 70, risk >= 30], ['High', 'Medium'], 'Low')
    reason = [reasons.get(p, '').format(n=rng.integers(3, 30)) for p in pred]

    final = pd.DataFrame({
        'window_id': np.arange(n_windows),
        'start_time': np.arange(n_windows) * WINDOW_SECONDS,
        'true_label': labels, 'pred_label': pred,
        'risk_score': risk, 'risk_level': level, 'reason': reason,
    })

    t = np.arange(n_windows * config.WINDOW_STEPS) * config.DT
    ph = 2 * np.pi * (t / config.DT % config.ORBIT_STEPS) / config.ORBIT_STEPS
    tel = pd.DataFrame({'time': t,
                        'v1': 28 + 2 * np.sin(ph), 'v2': 20 + 5 * np.cos(ph),
                        'v3': 1.5 * np.sin(ph), 'v4': 10 + np.sin(2 * ph)})
    tel[CHANNELS] += rng.normal(0, 0.3, (len(t), 4))
    win_label = labels[t // WINDOW_SECONDS]
    tel.loc[win_label == 'fault_freeze_offset', 'v2'] += 4
    tel.loc[win_label == 'fault_battery_thermal', 'v1'] += 3
    tel.loc[win_label == 'attack_fdi', ['v3', 'v4']] += 3
    return final, tel


# ---------------------------------------------------------------- helpers
def fmt_time(seconds):
    """Seconds -> 'h:mm' since the start of the dataset."""
    seconds = int(seconds)
    return f'{seconds // 3600}:{(seconds % 3600) // 60:02d}'


def alert_spans(alerts):
    """Merge back-to-back alert windows with the same risk level into one span."""
    spans = []
    for _, r in alerts.iterrows():
        start, end = r['start_time'], r['start_time'] + WINDOW_SECONDS
        if spans and spans[-1]['level'] == r['risk_level'] and spans[-1]['end'] == start:
            spans[-1]['end'] = end
        else:
            spans.append(dict(start=start, end=end, level=r['risk_level']))
    return spans


def timeline_figure(tel, final, alerts):
    rows = len(CHANNELS) + 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        subplot_titles=CHANNELS + ['risk score'])
    if tel is not None:
        for i, ch in enumerate(CHANNELS, start=1):
            fig.add_trace(go.Scattergl(x=tel['time'] / 3600, y=tel[ch], mode='lines',
                                       line=dict(width=1), name=ch), row=i, col=1)
    fig.add_trace(go.Scatter(x=(final['start_time'] + WINDOW_SECONDS / 2) / 3600,
                             y=final['risk_score'], mode='lines', line=dict(width=1.5,
                             color='#444'), name='risk'), row=rows, col=1)
    for y, colour in [(30, LEVEL_COLOUR['Medium']), (70, LEVEL_COLOUR['High'])]:
        fig.add_hline(y=y, line=dict(dash='dot', color=colour, width=1), row=rows, col=1)

    # One shaded rectangle per alert span, covering all subplots (yref='paper').
    # Built as a list and set once: adding them one by one is very slow.
    shapes = [dict(type='rect', xref='x', yref='paper',
                   x0=s['start'] / 3600, x1=s['end'] / 3600, y0=0, y1=1,
                   fillcolor=LEVEL_COLOUR.get(s['level'], '#888'), opacity=0.25,
                   line_width=0, layer='below')
              for s in alert_spans(alerts)]

    fig.update_layout(shapes=list(fig.layout.shapes) + shapes,
                      height=170 * rows, showlegend=False,
                      margin=dict(l=10, r=10, t=30, b=10))
    fig.update_xaxes(title_text='hours since start', row=rows, col=1)
    fig.update_yaxes(range=[0, 100], row=rows, col=1)
    return fig


# ---------------------------------------------------------------- page
st.set_page_config(page_title='SAT-Guard', layout='wide')
st.title('SAT-Guard: satellite fault and cyberattack monitor')

runs = available_runs()
with st.sidebar:
    st.header('Data')
    if runs:
        tag = st.selectbox('Experiment', list(runs), index=list(runs).index('main') if 'main' in runs else 0)
        default_ds = runs[tag].index('test') if 'test' in runs[tag] else 0
        ds = st.selectbox('Dataset', runs[tag], index=default_ds)
        final, tel = load_final(tag, ds), load_telemetry(ds)
        source = f'{tag} / {ds}'
    else:
        st.warning('No final prediction files found yet. Showing DEMO data.')
        final, tel = demo_data()
        source = 'DEMO data'

    st.header('Replay')
    max_w = int(final['window_id'].max())
    upto = st.slider('Show up to window', 0, max_w, max_w,
                     help='Move this to replay the dataset as if it were live (useful in the demo).')
    levels = st.multiselect('Risk levels in table', LEVEL_ORDER, default=['Medium', 'High'])

if source == 'DEMO data':
    st.info('These are fake numbers in the agreed final.csv format, only for building the dashboard.')

final = final[final['window_id'] <= upto]
if tel is not None:
    tel = tel[tel['time'] < final['start_time'].max() + WINDOW_SECONDS]
alerts = final[final['pred_label'] != 'normal']

# --- top row: latest risk level + counts
latest = final.iloc[-1]
c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
with c1:
    colour = LEVEL_COLOUR.get(latest['risk_level'], '#444')
    st.markdown(
        f"<div style='padding:12px 18px;border-radius:10px;background:{colour};color:white'>"
        f"<div style='font-size:14px'>Latest risk level (window {int(latest['window_id'])}, "
        f"t = {fmt_time(latest['start_time'])})</div>"
        f"<div style='font-size:46px;font-weight:700;line-height:1.1'>{latest['risk_level']} "
        f"<span style='font-size:26px'>{latest['risk_score']:.0f}/100</span></div>"
        f"<div style='font-size:15px'>{CLASS_NAME.get(latest['pred_label'], latest['pred_label'])}</div>"
        f"</div>", unsafe_allow_html=True)
c2.metric('Windows shown', len(final))
c3.metric('Alert windows', len(alerts))
c4.metric('High-risk windows', int((final['risk_level'] == 'High').sum()))

# --- timeline
st.subheader('Telemetry timeline (shaded = alert windows)')
if tel is None:
    st.caption(f'telemetry.csv not found for {source}; showing the risk score only.')
st.plotly_chart(timeline_figure(tel, final, alerts), width='stretch')

# --- alerts table
st.subheader('Alerts')
table = alerts[alerts['risk_level'].isin(levels)].copy()
table = table.sort_values('start_time', ascending=False)
table['time'] = table['start_time'].map(fmt_time)
table['predicted class'] = table['pred_label'].map(lambda c: CLASS_NAME.get(c, c))
cols = ['time', 'window_id', 'predicted class', 'risk_level', 'risk_score', 'reason']
if 'true_label' in table:
    table['true class'] = table['true_label'].map(lambda c: CLASS_NAME.get(c, c))
    cols.insert(3, 'true class')
st.dataframe(table[cols], width='stretch', hide_index=True)
st.caption(f'Source: {source}. Time is hours:minutes since the start of the dataset.')
