"""Central settings for SAT-Guard.

Every constant and dataset setting lives here so the rest of the code never
repeats them. Import from this module instead of writing literal values.
"""

# --- Time and window settings -------------------------------------------------
DT = 10              # Seconds between two telemetry samples.
ORBIT_STEPS = 540    # Samples in one orbit (540 * 10 s = 90 minutes).
ECLIPSE_FRAC = 0.35  # Fraction of each orbit spent in Earth's shadow.
PASS_START = 200     # Step where a ground-station pass begins.
PASS_LEN = 60        # Number of steps in a ground-station pass.
WINDOW_STEPS = 30    # Samples per model window (30 * 10 s = 5 minutes).
SEED = 42            # Random seed used everywhere for reproducibility.

# --- Class labels -------------------------------------------------------------
CLASSES = [
    'normal',
    'fault_freeze_offset',
    'fault_battery_thermal',
    'attack_flood',
    'attack_replay',
    'attack_fdi',
]

# --- Output folders (created in code with os.makedirs) ------------------------
SYNTH_DIR = 'data/synth'
PROC_DIR = 'data/processed'
MODELS_DIR = 'models'
PRED_DIR = 'results/preds'
FIG_DIR = 'results/figures'
TABLE_DIR = 'results/tables'

# --- Dataset settings ---------------------------------------------------------
# Each dataset is described by: seed, orbits, noise level, event types and gap.
# events=None means all six event kinds are injected.
# gap=2.5 is the default spacing (in steps) between injected events.
DATASETS = {
    'twin_clean': dict(seed=5, orbits=100, noise=1.0, events=None, gap=100000),
    'train_all': dict(seed=0, orbits=300, noise=1.0, events=None, gap=2.5),
    'val': dict(seed=10, orbits=150, noise=1.0, events=None, gap=2.5),
    'test': dict(seed=1, orbits=300, noise=1.0, events=None, gap=2.5),
    'test_noise2': dict(seed=1, orbits=300, noise=2.0, events=None, gap=2.5),
    'test_noise3': dict(seed=1, orbits=300, noise=3.0, events=None, gap=2.5),
    'train_noreplay': dict(
        seed=2, orbits=300, noise=1.0,
        events=['freeze', 'offset', 'drift', 'flood', 'fdi'], gap=2.5,
    ),
    'val_noreplay': dict(
        seed=11, orbits=100, noise=1.0,
        events=['freeze', 'offset', 'drift', 'flood', 'fdi'], gap=2.5,
    ),
    'test_replay': dict(seed=3, orbits=100, noise=1.0, events=['replay'], gap=2.5),
}

# --- Experiment tags ----------------------------------------------------------
# 'main'     trains on all events and tests on the same kinds with more noise.
# 'unseen'   trains without replay, then tests on a replay-only dataset.
TAGS = {
    'main': {
        'train': 'train_all',
        'val': 'val',
        'tests': ['test', 'test_noise2', 'test_noise3'],
    },
    'unseen': {
        'train': 'train_noreplay',
        'val': 'val_noreplay',
        'tests': ['test_replay', 'test'],
    },
}
