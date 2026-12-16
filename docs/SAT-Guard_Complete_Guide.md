# SAT-Guard — Complete Simple Guide

**CS351 Artificial Intelligence — Semester Project**
Team: Usman Azhar (2024653), Ibrahim Gulzar (2024409), Haris Zafar (2024396)

> **How to use this guide:** Read Section 1 to get the big picture. Then read Sections 2–8 in order; each section builds on the one before it. Section 9 lists the exact numbers we report. Section 10 explains the two dashboards, Section 11 is the demo script, Section 13 is viva questions, and Section 16 tells each team member exactly what they must understand 100%.

---

## 1. The whole project in one page

**What is SAT-Guard?**
A defensive AI system that watches two things coming from a satellite:

1. **Telemetry** — sensor readings the satellite sends down to Earth.
2. **Command link** — instructions the ground station sends up to the satellite.

It decides, for every 5-minute block of time (a **window**), which of **six classes** the satellite is in:

| Class | Simple meaning |
|---|---|
| `normal` | Everything is healthy. |
| `fault_freeze_offset` | A natural sensor fault: one sensor is stuck or shifted. |
| `fault_battery_thermal` | A natural fault: battery voltage is slowly dropping or temperature is slowly rising. |
| `attack_flood` | Cyberattack: the attacker sends too many commands. |
| `attack_replay` | Cyberattack: the attacker re-sends old recorded commands. |
| `attack_fdi` | Cyberattack: false-data injection — the attacker fakes sensor values on two channels. |

**Why does it matter?**
Real satellites have been hacked before (for example the Viasat KA-SAT attack in 2022 affected thousands of modems). Simple fixed limits ("alarm if a value is too high") miss small faults, ignore the command link, and cannot tell a natural fault from an attack.

**How does our system work?**
Two branches, then fusion:

- **Telemetry branch:** a **digital twin** predicts what healthy sensor values should be. The gap between actual and predicted values (**residual**) is sent to an Isolation Forest and an autoencoder, which produce anomaly scores.
- **Command branch:** 8 command features go to Random Forest / XGBoost (for flood and replay) and an Isolation Forest (for unusual command traffic, including unseen replay).
- **Fusion:** a final Random Forest combines all features and scores into one of the six classes, a risk score, a risk level and a short reason (SHAP).
- **Baseline:** a simple non-AI rule (3-sigma telemetry limit + command count limit) that we compare against to prove AI helps.

**All data is synthetic**, made by our own simulator with fixed random seeds. **No real satellite was touched.**

**Headline results (fresh, from our current code):**
- main test: full system event **F1 = 0.923** vs baseline **0.309**.
- false alarms **0.3%** vs **7.5%**; mean alarm delay **69 s** vs **421 s**.
- 6-class accuracy **97.6%** (128 of 5,400 windows wrong); macro F1 **0.778**.
- unseen replay: **94.3%** caught even though replay was never in training; command RF alone caught **0%**.
- with 3× sensor noise, original false alarms **62.8%**; noise-augmented telemetry models cut this to **8.4%** (still a limitation).

---

## 2. Every technical word in simple English

| Word | Easy meaning |
|---|---|
| **Satellite** | The spacecraft in orbit. |
| **Telemetry** | Sensor readings sent **down** from the satellite. Our 4 channels are `v1, v2, v3, v4`. |
| **Command link** | Instructions sent **up** to the satellite (e.g. "take a photo", "send data"). |
| **Ground station** | The Earth station that talks to the satellite (in our simulator: `gs_main`). |
| **Ground pass** | The short time each orbit when the satellite is above the ground station and can communicate. |
| **Fault** | A natural/physical problem, not an attacker. |
| **Cyberattack** | A malicious action by an attacker. |
| **Orbit** | One full trip around Earth. In our simulator: 90 minutes. |
| **Step** | One simulated time slot = 10 seconds = one row of telemetry data. |
| **Window** | A block of 30 steps = 5 minutes. Our models classify one window at a time. |
| **Class / label** | The correct answer for a window (one of the six names). |
| **Feature** | A number we calculate from raw data to help a model (e.g. "how many commands in this window?"). |
| **Model** | A program that learns patterns from examples and then predicts. |
| **Training set** | Data used to teach a model. |
| **Validation set** | Separate data used to compare models, choose thresholds and train fusion. |
| **Test set** | Never-seen data used only for final honest evaluation. |
| **Leakage** | Accidentally letting test information into training/tuning, which makes results look falsely good. We avoid this carefully. |
| **Random seed** | A starting number for randomness, so runs repeat exactly. |
| **Residual** | Observed value minus digital-twin predicted value. Big residual = unusual. |
| **Digital twin** | A model of the healthy satellite that predicts what each sensor should read. |
| **Isolation Forest (IF)** | An anomaly detector that randomly splits data; unusual points get isolated quickly and receive a high anomaly score. |
| **Autoencoder (AE)** | A small neural network that learns to copy normal data; it copies unusual data badly, so reconstruction error is high. |
| **Random Forest (RF)** | Many decision trees, each trained on a random part of the data; they vote on the answer. |
| **XGBoost** | Trees built one after another, where each new tree fixes earlier mistakes; usually strong on table-style data. |
| **SHAP** | A method that measures how much each feature pushed a model's prediction; we show the top 3 features as a plain reason. |
| **Precision** | Of all alarms we raised, the share that were real events. |
| **Recall (detection rate)** | Of all real event windows, the share we raised an alarm on. |
| **F1** | One score balancing precision and recall (harmonic mean). Higher is better. |
| **Macro F1** | The plain average of the 6 per-class F1 scores. Rare classes count equally with normal. |
| **Accuracy** | Share of all windows classified correctly. Normal windows dominate, so accuracy alone can hide weak attack detection. |
| **False alarm rate (FA)** | Share of normal windows wrongly flagged as an event. |
| **Miss rate** | Share of injected events that never got any alarm on any overlapping window. |
| **Mean delay** | Average seconds from an event's start to the first alert window overlapping it (detected events only). |
| **Confusion matrix** | A table showing true class (rows) vs predicted class (columns). Diagonal = correct. |
| **AUC** | Chance that a random positive window gets a higher score than a random negative one. 1.0 = perfect separation, 0.5 = random. |
| **Class weights** | Giving rare classes more importance during training so the model does not ignore them. |
| **Standardisation / z-score** | Turning a value into "how many standard deviations away from normal". `(value - mean) / std`. |
| **Threshold** | A cut-off value; e.g. score above it means "alarm". |
| **Streamlit** | Python library that turns a script into an interactive web dashboard. |
| **Plotly** | Library for interactive graphs (used by the dashboard). |
| **Raspberry Pi** | A small low-cost single-board computer used as the demo ground station. |

---

## 3. Team ownership — who did what

| Member | Owns (code) | Owns (report / analysis) |
|---|---|---|
| **Usman Azhar (2024653)** | Repository setup, `config.py`, simulator and datasets, window labelling, digital twin and residuals, metrics, experiment tables, `run_all.py`, README, Raspberry Pi ground-station replay monitor | Data and twin method, result tables, report assembly |
| **Ibrahim Gulzar (2024409)** | Command features, Random Forest, XGBoost and Isolation Forest command models, fixed-threshold baseline, Streamlit dashboard with demo fallback, demo flow | Problem statement, related work, command models and baseline |
| **Haris Zafar (2024396)** | Telemetry features, telemetry Isolation Forest and autoencoder, noise augmentation, fusion model, risk score, SHAP explanations, failure-case analysis | Abstract, telemetry and fusion method, failure cases, limitations |

**Rule for the team:** everyone must understand **all shared basics (100%)** plus **their own part deeply (100%)**. For a teammate's part, you must at least be able to explain what it does, why it exists and how it connects to your part. Section 16 gives exact checklists.

---

## 4. Why do we generate synthetic data instead of using real data?

We use our own simulator (`src/data/simulator.py`) for six reasons:

1. **Real telemetry datasets rarely include command logs.** Public datasets such as ESA-ADB and OPS-SAT have telemetry only. Our main idea is combining telemetry **and** commands, so we need both links together.
2. **Real data has almost no labelled cyberattacks.** We need to know the exact true class and exact start/end time of every fault and attack, so we can train supervised models and measure detection delay. Real operators do not label attacks like that.
3. **We need to separate faults from attacks.** Real benchmarks usually label only "anomaly / normal", not which fault or which attack type.
4. **We need controlled experiments.** We want to test 2× and 3× sensor noise (`test_noise2`, `test_noise3`) and test an attack that was never in training (`unseen` experiment with replay removed). You cannot cleanly do that with real data.
5. **We have no access to a real satellite**, and sending fake commands to a real satellite is not allowed. This is a defensive, purely synthetic project.
6. **Reproducibility.** Fixed random seeds mean anyone can regenerate the exact same data and results.

**Honest answer in viva:** "Our results are on simulated data, so scores are higher than real life would give. Real public data was considered (ESA dataset) but not used because it has no command traffic and no fault/attack labels."

---

## 5. How the simulator generates data, step by step

**File:** `src/data/simulator.py`. All settings live in `config.py`.

### 5.1 Orbit timing — the "540 steps" idea

A satellite in low Earth orbit takes about **90 minutes** to go around Earth once.

The simulator measures time in **steps**:
- One step = **10 seconds** of simulated time (`DT = 10`).
- Each step produces **one row** in `telemetry.csv`.
- One orbit = `90 minutes × 60 seconds = 5,400 seconds`.
- Number of steps per orbit = `5,400 ÷ 10 = 540` (`ORBIT_STEPS = 540`).

```
1 orbit = 90 minutes = 5,400 seconds = 540 steps (10 seconds each)
```

To know where the satellite is inside the current orbit, the code uses:
```python
phase = step % 540
```
`%` is remainder. `phase` goes 0, 1, 2, ..., 539, then back to 0 for the next orbit (like a clock).

### 5.2 Normal satellite behaviour

During one orbit (540 steps):

| Phase (steps) | What happens |
|---|---|
| 0–350 (351 steps, 58.5 min) | Sunlight: solar panels charge the battery and temperature rises. |
| 351–539 (189 steps, 31.5 min) | Earth's shadow (eclipse): 35% of orbit, no charging, battery drains, temperature falls. |
| 90–150 (± small random jitter per orbit) | Imaging mode: load 70 W. |
| 200–259 (60 steps = 10 min) | Ground pass: satellite is above `gs_main`, can send telemetry and receive commands; load 55 W during downlink. |
| Other times | Idle mode: load 40 W. |

**Four telemetry channels (`v1..v4`):**
- `v1` = battery voltage (roughly a sawtooth over each orbit: charges in sun, drains in eclipse)
- `v2` = temperature in °C (rises in sunlight/with load, cools in eclipse)
- `v3` = power use in watts (40 W idle, 70 W imaging, 55 W downlink)
- `v4` = pointing error in degrees (small random walk)

Small random sensor noise is added to each channel. `noise=1.0` is normal; `noise=2.0` doubles the standard deviation, `noise=3.0` triples it.

**Normal commands (`commands.csv`):**
- Sent **only during the ground pass** (`in_pass = 1`).
- Each pass step has a 20% chance of a command → about 12 commands per orbit.
- 5 command types: `PING`, `GET_TLM`, `SET_MODE`, `SLEW`, `UPLOAD_TABLE` (with fixed probabilities).
- `seq_no` counts up 0, 1, 2, ... (wraps at 65,536).
- `source = gs_main`; `label = normal`.
- `time` is in seconds (`step × 10`).

### 5.3 Injecting faults and attacks

After creating normal behaviour, the simulator places non-overlapping events at random times with random gaps. Each event has a duration range and changes the data:

| Event kind | Class | Duration (steps) | What it does |
|---|---|---|---|
| `freeze` | `fault_freeze_offset` | 30–120 | One random telemetry channel freezes (stays at its current value). |
| `offset` | `fault_freeze_offset` | 60–200 | One random telemetry channel is shifted by ±1.5–3 standard deviations. |
| `drift` | `fault_battery_thermal` | 150–400 | `v1` slowly drops or `v2` slowly rises by 2–4 standard deviations over the event. |
| `flood` | `attack_flood` | 15–50 | Each step gets extra commands (Poisson average 4) from `source=unknown`, random `seq_no`. |
| `replay` | `attack_replay` | 30–90 | 8–19 old commands from at least one orbit earlier are re-sent with their old `seq_no`, spoofed `source=gs_main`. |
| `fdi` | `attack_fdi` | 60–200 | Two random telemetry channels are changed together (plausible ramp, ±1–2 std), plus 3–8 off-schedule probe commands from `unknown` just before the event. |

**Important design rule in our simulator:**
- **Faults** change **one** telemetry channel and commands stay normal.
- **Attacks** either change the command traffic (`flood`, `replay`) or change **two** telemetry channels together plus suspicious commands (`fdi`).

This rule is an assumption. In viva say: "Real attackers might not follow this rule, so it is a limitation."

### 5.4 Datasets we generate

All dataset settings are in `config.py` (`DATASETS`). Each dataset has its own fixed seed, number of orbits, noise level and event types. (`SEED = 42` is used for model randomness and the dashboard demo; datasets use their own documented seeds for reproducibility.)

| Dataset | Orbits | Noise | Windows | Events injected | Why |
|---|---|---|---|---|---|
| `twin_clean` | 100 | 1× | 1,800 | none (gap is so huge no event fits) | Train digital twin on healthy data only |
| `train_all` | 300 | 1× | 5,400 | all six kinds | Train base models for `main` |
| `val` | 150 | 1× | 2,700 | all six kinds | Compare models, pick thresholds, train fusion for `main` |
| `test` | 300 | 1× | 5,400 | all six kinds | Main final test set |
| `test_noise2` | 300 | 2× | 5,400 | all six kinds (same seed as `test`) | Robustness: 2× sensor noise |
| `test_noise3` | 300 | 3× | 5,400 | all six kinds (same seed as `test`) | Robustness: 3× sensor noise |
| `train_noreplay` | 300 | 1× | 5,400 | all except replay | Train base models for `unseen` |
| `val_noreplay` | 100 | 1× | 1,800 | all except replay | Validation for `unseen` |
| `test_replay` | 100 | 1× | 1,800 | only replay | Test whether we catch replay never seen in training |

Check the window count: `orbits × 540 steps ÷ 30 steps per window`.
Example `test`: `300 × 540 = 162,000 steps`; `162,000 ÷ 30 = 5,400 windows`.
`test` simulated time: `162,000 × 10 s = 1,620,000 s = 18.75 days`.

`test_noise2` and `test_noise3` use the **same seed** as `test`, so same orbits, same events, same commands — only sensor noise is stronger. This isolates the effect of noise.

### 5.5 Three files saved per dataset (`data/synth/<dataset>/`)

Exact columns:

- `telemetry.csv`: `time,v1,v2,v3,v4,label`
- `commands.csv`: `time,cmd_type,seq_no,source,in_pass,label`
- `events.csv`: `kind,class,start_time,end_time`

`events.csv` is the ground-truth event list (what happened and when). The `label` column in telemetry is mostly `normal` with event timestamps labelled by the true class; window labels are built separately in the next step.

---

## 6. Turning raw data into 5-minute windows

**File:** `src/data/make_windows.py`

- Telemetry is cut into consecutive blocks of **30 steps** = 5 minutes (`WINDOW_STEPS = 30`).
- Incomplete final window is dropped.
- Each window gets: `window_id, start_time, end_time, label, is_event`.
- `data/processed/<dataset>/windows.csv` has exact columns: `window_id,start_time,end_time,label,is_event`.
- `is_event = 1` when `label != normal`, else `0`.

**Labelling rules:**
1. **Rule 1:** If an injected event overlaps the window for **at least 10 of 30 steps**, the window gets that event's class. If multiple events qualify, the biggest overlap wins (first event breaks ties).
2. **Rule 2:** If a window is still `normal`, look at commands sent inside it. If any command has a non-normal label, the window gets the most common non-normal command label.
3. Otherwise the window stays `normal`.

**Why 5-minute windows?** One reading is noisy; 5 minutes gives enough samples to measure patterns, slopes and noise. It is also a practical operator decision interval. Example distribution in `test` (5,400 windows): normal 4,979; freeze/offset 73; battery thermal 203; flood 45; replay 49; FDI 51 (total 421 event windows). The data is very **imbalanced**, which is why we use class weights and macro F1.

---

## 7. Pipeline overview and file flow

**One command runs the main pipeline:** `python run_all.py` (17 stages, about 12 minutes on a normal laptop). Each stage runs as `python -m <module>` from the repo root; stages stop at the first failure.

```
Simulator
   │  data/synth/<ds>/ telemetry.csv, commands.csv, events.csv
   ▼
make_windows
   │  data/processed/<ds>/ windows.csv
   ├───────────────────────────────┐
   ▼                               ▼
Digital twin (train_twin)      Command features (cmd_features)
   │ models/twin.joblib            │ data/processed/<ds>/cmd_features.csv
   ▼                               ▼
Residuals (make_residuals)     Command models (train_cmd_models)
   │ data/processed/<ds>/residuals.csv    RF / XGBoost / IF
   ▼                               │ results/preds/<tag>/<ds>_cmd.csv
Telemetry features (tel_features)
   │ data/processed/<ds>/tel_features.csv
   ▼
Telemetry models (train_iforest + train_autoencoder)
   │ results/preds/<tag>/<ds>_tel.csv
   ▼
Baseline (src/command/baseline.py)
   │ results/preds/<tag>/<ds>_baseline.csv
   ▼
Fusion (train_fusion)  <── joins windows + cmd features + tel features + cmd/tel/baseline outputs
   │ results/preds/<tag>/<ds>_final.csv (+ <ds>_explanations.csv)
   ├───────────────────────────────────────────────┐
   ▼                                               ▼
run_experiments → results/tables/, figures/   Streamlit dashboard & Pi ground station
```

**17 stages in `run_all.py`, in order:**

1. `generate_datasets`
2. `check_datasets` (prints table and `ALL CHECKS PASSED`)
3. `make_windows --all`
4. `train_twin`
5. `make_residuals --all`
6. `tel_features --all`
7. `cmd_features --all`
8. `train_cmd_main`
9. `train_cmd_unseen`
10. `baseline_main`
11. `baseline_unseen`
12. `train_iforest` (both tags)
13. `train_autoencoder` (both tags; must run after IF because it adds a column)
14. `train_fusion_main`
15. `train_fusion_unseen`
16. `experiments_main`
17. `experiments_unseen`

**Two experiment tags:**
- **`main`**: train on `train_all` (all attacks), validate/fusion on `val`, test on `test`, `test_noise2`, `test_noise3`.
- **`unseen`**: train on `train_noreplay` (no replay attacks at all), validate/fusion on `val_noreplay`, test on `test_replay` and `test`.

**Leakage rules (memorise for viva):**
- Twin trained only on `twin_clean` (healthy).
- Telemetry standardisation stats come from `twin_clean` only.
- Baseline means/stds/command limit come from the **train** dataset only.
- Command models and telemetry models train on the **train** dataset only.
- Thresholds for command-only/telemetry-only alarms come from **normal windows of the validation set only** (99th percentile).
- Fusion trains on **validation** predictions only, never on training predictions or test data.
- Test sets are never used for training or tuning.
- Command features use only the current window or past commands (no future peeking).

---

## 8. Each pipeline stage explained simply

### 8.1 `config.py`
All constants live here: `DT=10`, `ORBIT_STEPS=540`, `ECLIPSE_FRAC=0.35`, `PASS_START=200`, `PASS_LEN=60`, `WINDOW_STEPS=30`, `SEED=42`, classes, dataset settings and tags, folder paths. Code imports from `config` instead of repeating numbers.

### 8.2 `generate_datasets` and `check_datasets`
`generate_datasets` creates the 9 datasets unless their files already exist (`--force` regenerates). `check_datasets` verifies all files exist, columns are exactly right, counts are sensible and events are valid. On our data it prints a table and `ALL CHECKS PASSED`.

### 8.3 Digital twin (`src/twin/train_twin.py`)
**Purpose:** learn what healthy satellite readings should look like.

- One `HistGradientBoostingRegressor` per channel (`v1..v4`), trained only on `twin_clean`.
- Inputs for predicting a channel: `sin_phase`, `cos_phase`, `in_pass`, and the **other three channels**.
- The target channel is left out of its own inputs so the model cannot simply copy the answer; it must predict from orbit position and related channels.
- First 80% of `twin_clean` time is train, last 20% is holdout for the printed score; then each model is refit on all clean rows and saved to `models/twin.joblib`.
- Holdout scores: **v1 R²=0.980, v2 R²=0.999, v3 R²=0.976, v4 R²=0.499**.
- R² = 1 means perfect prediction, 0 means only as good as predicting the average. `v4` (pointing error) is low because it is mostly random noise; the other channels are predictable from orbit/load.

### 8.4 Residuals (`src/twin/make_residuals.py`)
- For each step and channel: `r_i = actual v_i − twin predicted v_i`.
- Normally residual is small. A freeze, offset or drift makes observed values differ from expected healthy values → large residual.
- Saved to `data/processed/<ds>/residuals.csv` with exact columns: `time,r1,r2,r3,r4`.

### 8.5 Telemetry features (`src/telemetry/tel_features.py`)
For each window and each channel `i=1..4`, calculate 4 numbers:
- `r{i}_mean_abs`: average absolute residual (size of gap)
- `r{i}_max_abs`: largest absolute residual
- `r{i}_slope`: linear trend of residual inside the window (rising/falling)
- `v{i}_std`: spread (standard deviation) of raw values

That is 16 raw features. Then standardise each using the mean/std of `twin_clean` windows only → 16 `_z` features ("how many standard deviations from healthy"). Also:
- `n_channels_flagged`: count of channels whose `r{i}_mean_abs_z > 3.0`.
- Why count channels? FDI changes two channels together, while a natural fault changes one. So 2+ flagged channels is a hint of FDI.

Output `tel_features.csv`: `window_id` + 16 raw + 16 z + 1 flagged = 33 feature columns. Telemetry anomaly models use the 16 z features plus `n_channels_flagged` = **17 inputs**.

### 8.6 Command features (`src/command/cmd_features.py`)
8 features per window:
1. `cmd_count`: number of commands (flood → very high).
2. `gap_mean`: average seconds between commands (flood → small).
3. `gap_min`: shortest gap (flood → very small).
4. `dup_seq_count`: how many `seq_no` values were already used by an **earlier** command (replay → high).
5. `seq_jump_mean`: average absolute jump between consecutive sequence numbers (normal ≈ 1; replay/forged → large).
6. `off_pass_frac`: fraction of commands sent outside a ground pass (normal = 0).
7. `unknown_src_count`: commands from unknown source.
8. `type_entropy`: Shannon entropy of command types (0 = only one type, higher = more mixed).

Leakage rule: duplicate/jump features only look backwards in time. If a window has fewer than 2 commands, `gap_mean` and `gap_min` are set to 300 s (full window), because 0 would look like flooding. Empty windows get zeros for other features.

### 8.7 Command models (`src/command/train_cmd_models.py`)
Trained on the train dataset (`train_all` for `main`, `train_noreplay` for `unseen`). Supervised target maps the six classes to three: `attack_flood`, `attack_replay`, `other` (normal, faults and FDI are all "other" because FDI is mainly a telemetry attack).

- **Random Forest:** 300 trees, `class_weight='balanced'`, random_state 42.
- **XGBoost:** 300 trees, depth 4, learning rate 0.1, balanced sample weights, random_state 42.
- Both are compared on the validation set using F1 for flood and replay and average F1; the better one is kept (`models/<tag>/cmd_meta.joblib` records `best`).

**Fresh validation comparison:**

| Tag | Model | Flood F1 | Replay F1 | Average F1 | Chosen? |
|---|---|---|---|---|---|
| main | Random Forest | 0.952 | 0.938 | 0.945 | no |
| main | XGBoost | 1.000 | 0.909 | **0.955** | **yes** |
| unseen | Random Forest | 0.897 | (no replay in val) | 0.897 | no |
| unseen | XGBoost | 0.968 | (no replay in val) | **0.968** | **yes** |

So **XGBoost won in both tags** (the old draft report said Random Forest won main — that was wrong and has been fixed).

- **Command Isolation Forest:** 300 trees, trained only on windows labelled normal **or fault** (benign windows), so any unusual command traffic gets a high anomaly score `if_score_cmd` (sign flipped so higher = more unusual). In `unseen`, supervised `p_replay` is 0 because no replay was seen in training; replay must be caught by the IF.
- Output per dataset: `results/preds/<tag>/<ds>_cmd.csv` with columns `window_id,p_flood,p_replay,if_score_cmd`.

### 8.8 Fixed-threshold baseline (`src/command/baseline.py`)
A non-AI rule to compare against. A window alarms if **either**:
1. Any raw telemetry value (`v1..v4`) at any step in the window is more than **3 standard deviations** from its normal training mean; OR
2. The window has more commands than the **99th percentile** of command counts in normal training windows (on our data the saved limit is 8 commands; stored in `models/<tag>/baseline.json`).

All statistics (means, stds, command limit) are learned from the **training dataset only**. Output: `results/preds/<tag>/<ds>_baseline.csv` with `window_id,alarm` (0/1).

Weakness: satellite values naturally vary a lot across an orbit, so limits must be wide → small faults are missed; the rule also ignores relationships between channels and the command link.

### 8.9 Telemetry Isolation Forest and Autoencoder
Both are trained **only on normal training windows** using the 17 telemetry inputs (`16 z features + n_channels_flagged`).

- **Isolation Forest (`train_iforest.py`):** 200 trees. Score `if_score_tel = -decision_function(X)` so higher = more anomalous. Writes `if_score_tel` and `n_channels_flagged` to `results/preds/<tag>/<ds>_tel.csv`.
- **Autoencoder (`train_autoencoder.py`):** `StandardScaler` + `MLPRegressor(hidden_layer_sizes=(16, 4, 16))`, trained to copy its input. Reconstruction error = mean squared difference between input and output → `ae_score_tel`. Adds `ae_score_tel` to the same `<ds>_tel.csv` file (this is why the autoencoder stage must run after Isolation Forest).

### 8.10 Fusion model (`src/fusion/train_fusion.py`)
**Purpose:** final decision combining all clues.

- Trains a Random Forest classifier: 500 trees, `class_weight='balanced'`, `min_samples_leaf=2`, random_state 42.
- Trained on **validation** windows and their out-of-sample predictions (`val` for main, `val_noreplay` for unseen), because base-model predictions on training data are over-confident/memorised. Using validation predictions avoids leakage.
- **46 input features:** 8 command features + 16 raw telemetry features + 16 z-scored telemetry features + 1 `n_channels_flagged` + 5 model scores (`p_flood`, `p_replay`, `if_score_cmd`, `if_score_tel`, `ae_score_tel`).
- Predicts one of the six classes (in `unseen`, replay is not among fusion's training classes, so the override handles it).

**Risk score and levels (in `calculate_outputs`):**
- `risk_score = 100 × (1 − P(normal))`. If the model thinks "normal" has probability 0.1, risk = 90.
- If the predicted class is an attack (`attack_flood`, `attack_replay`, `attack_fdi`) and that attack's probability is > 0.70, risk is raised to at least 71.
- Levels: `Low` if risk < 30; `Medium` if 30 ≤ risk ≤ 70; `High` if risk > 70.
- **Unseen replay override:** for the `unseen` tag only, a threshold is computed from the **99th percentile of `if_score_cmd` on normal validation windows**. Any window whose `if_score_cmd` is above that threshold is labelled `attack_replay` and given risk 100. This is how we detect an attack the fusion model never saw.
- **SHAP reason:** a `shap.TreeExplainer` on the fusion RF. For each predicted class, the three strongest positive contributing features are listed, e.g. `Prediction attack_flood; influential features: gap_mean, p_flood, cmd_count`. For replay override windows the reason is "Replay anomaly threshold exceeded". SHAP explains what drove the model, not proof of the real-world cause.

Output per test dataset: `results/preds/<tag>/<ds>_final.csv` with exact columns:
`window_id,start_time,true_label,pred_label,risk_score,risk_level,reason`
Also `<ds>_explanations.csv` with top features and SHAP values.

### 8.11 Experiments and metrics (`src/evaluation/run_experiments.py`, `src/evaluation/metrics.py`)
Metrics are written with plain numpy/pandas (confusion table counted by hand) so every number is explainable.

**Thresholds:** for each tag, from **normal validation windows only**, take the 99th percentile of `if_score_cmd` and `if_score_tel`.

**Four setups compared (Table 1):**
1. **Fixed thresholds (baseline):** `alarm` from baseline file.
2. **Command only:** alarm if `p_flood > 0.5` OR `p_replay > 0.5` OR `if_score_cmd > val threshold`.
3. **Telemetry only:** alarm if `if_score_tel > val threshold`.
4. **Full system:** alarm if fusion `pred_label != normal`.

**Event vs normal:** any non-normal class = event. Precision/recall/F1 are for the event class; false alarm rate = normal windows flagged / all normal windows. Event-level miss rate and mean delay are computed on `events.csv`: find windows overlapping each event; if none alarm, event is missed; otherwise delay = first alert window's start time minus event start time (never negative).

**Tables saved:**
- `results/tables/<tag>/table1_setups.csv`: one row per dataset × setup with precision, recall, F1, false alarm rate, mean delay, miss rate.
- `table2_classes.csv`: per-class precision/recall/F1/support + macro row for full system.
- `confusion_<ds>.csv` + figure `results/figures/confusion_<ds>.png`.
- `table4_robustness.csv` (main only): macro F1 + false alarm rate on test/noise2/noise3.
- `table5_unseen.csv` (unseen only): replay recall for full system, command RF alone, command IF alone.
- `results/tables/cmd_rf_vs_xgb_<tag>.csv`: RF vs XGBoost on validation.

### 8.12 Extra experiments (not inside `run_all.py`)

**Noise augmentation (built by Haris):**
1. `python -m src.telemetry.noise_augmentation`
   - Creates extra-noisy versions of `train_all`, `val`, `train_noreplay`, `val_noreplay` at levels 2 and 3, saved under `data/augmented/<ds>_noise<level>/`.
   - Takes existing 1× data and adds extra noise with std `base_std × sqrt(level² − 1)`, so total noise becomes level× original (`base_std`: v1 0.05, v2 0.20, v3 1.50, v4 0.01).
   - Reuses the **frozen** digital twin (not retrained) to compute new residuals and reuses the clean `twin_clean` baseline for standardisation.
2. `python -m src.telemetry.train_augmented`
   - Trains new telemetry Isolation Forest and autoencoder (same settings as original) on normal windows from clean + noise2 + noise3 (i.e. 3× the normal windows).
   - Scores validation clean/noise2/noise3 and test datasets; writes `results/preds_aug/<tag>/...` and models `models/augmented/`.
3. `python -m src.fusion.train_fusion_augmented --tag main` and `--tag unseen`
   - Trains a new fusion RF on the validation data using augmented telemetry scores (+ original command features/scores), using the same risk/SHAP/override logic.
   - Writes `results/preds_aug_fusion/<tag>/<ds>_final_aug.csv`.
4. Compare metrics using `python src/evaluation/compare_fusion.py` or read `results/tables/failure_analysis/`.

**Failure analysis (`python -m src.evaluation.failure_analysis`):**
- For original and augmented fusion, on each tag/dataset: builds confusion matrix, per-class metrics, list of individual misclassified windows, top confusion pairs, and confusion figures.
- Outputs in `results/tables/failure_analysis/` and `results/figures/failure_analysis/`.

---

## 9. Our results — what the numbers mean

All numbers below come from running our code on the current repo. No number is typed by hand.

### 9.1 Main test setup comparison (Table 1, `test`, 5,400 windows)

| Setup | Precision | Recall | F1 | False alarms | Miss rate | Mean delay |
|---|---|---|---|---|---|---|
| Fixed thresholds (baseline) | 0.281 | 0.344 | 0.309 | 7.5% | 22.5% | 421 s |
| Command only | 0.495 | 0.257 | 0.338 | 2.2% | 46.1% | 101 s |
| Telemetry only | 0.763 | 0.359 | 0.488 | 0.9% | 53.9% | 632 s |
| **Full system** | **0.957** | **0.891** | **0.923** | **0.3%** | **5.6%** | **69 s** |

**How to say it:** "Each branch alone misses about half of the events because each sees only one kind of problem. Together they miss only 5.6% of events, with 0.3% false alarms vs 7.5% for the baseline, and alarm about six times faster (69 s vs 421 s)."

### 9.2 Per-class results (Table 2, full system, `main/test`)

Accuracy = **97.6%** (128 of 5,400 windows wrong). Macro F1 = **0.778**.

| Class | Precision | Recall | F1 | Windows |
|---|---|---|---|---|
| normal | 0.991 | 0.997 | 0.994 | 4,979 |
| fault_freeze_offset | 0.675 | 0.370 | 0.478 | 73 |
| fault_battery_thermal | 0.826 | 0.842 | 0.834 | 203 |
| attack_flood | 0.955 | 0.933 | 0.944 | 45 |
| attack_replay | 1.000 | 0.939 | 0.968 | 49 |
| attack_fdi | 0.436 | 0.471 | 0.453 | 51 |
| Macro average | 0.814 | 0.759 | 0.778 | 5,400 |

Strong: flood 0.944, replay 0.968, battery thermal 0.834, normal 0.994. Weakest: **freeze/offset 0.478** and **FDI 0.453** — both change telemetry in similar ways (a small offset vs an injected ramp).

### 9.3 Unseen replay experiment (`unseen/test_replay`)

- `test_replay` has **87 replay windows**.
- Replay recall: **full system 94.3%**; **command Random Forest alone 0%** (never saw replay in training); **command Isolation Forest alone 94.3%**.
- Replay vs normal `if_score_cmd` mean: 0.706 vs 0.445; **AUC = 0.973**. AUC plain meaning: pick a random replay window and a random normal window; replay gets the higher anomaly score about 97.3% of the time.
- Full system on `test_replay`: event F1 **0.921**, precision 0.901, recall 0.943, false alarms **0.53%**.
- On unseen `test` (train had no replay, but test contains replay): event F1 **0.819**, false alarms **1.95%**. Lower because the IF also flags some normal command patterns as replay.

### 9.4 Noise robustness (Table 5 in report, main tag)

Original telemetry models vs noise-augmented telemetry models:

| Test set | Original macro F1 | Original false alarms | Augmented macro F1 | Augmented false alarms |
|---|---|---|---|---|
| `test` (1× noise) | 0.778 | 0.3% | 0.803 | 0.3% |
| `test_noise2` (2× noise) | 0.623 | 14.4% | 0.761 | 1.0% |
| `test_noise3` (3× noise) | 0.447 | 62.8% | 0.622 | 8.4% |

**How to say it:** "With more noise, the original system raised many more false alarms, mostly as sensor faults or FDI, because the telemetry models had only seen normal noise levels. Noise augmentation cut false alarms from 14.4% to 1.0% at 2× and from 62.8% to 8.4% at 3×, and improved macro F1. At 3× noise the false-alarm rate is still too high for real use — this is our main limitation."

The command side is not affected by telemetry noise at all: command-only results are identical on all three sets (same 0.338 F1), and at 3× noise flood and replay still keep F1 scores of 0.943 and 0.935.

Augmented fusion barely changes unseen results (test_replay event F1 0.927 vs 0.921; unseen test 0.816 vs 0.819); the big gain is on noisy main sets.

### 9.5 Failure cases (`main/test`, original fusion)

128 of 5,400 windows misclassified. Top confusion pairs:
- **27** freeze/offset → normal: small offsets look like ordinary noise, so the boundary is thin.
- **20** battery thermal → FDI, and **12** FDI → battery thermal: slow drift on one channel vs an injected change on two can look similar, and the other way round.
- **13** normal → battery thermal, **12** battery thermal → normal, **11** FDI → freeze/offset: single-channel noise or change can mimic a fault or a smaller injection.

Also 27+20+13+12+12 = 84 of the 128 errors are in these top 5 pairs; the rest are smaller pairs (e.g. freeze→battery 11, freeze→FDI 8, replay→normal 3).

### 9.6 Digital twin scores
v1 R²=0.980, v2 R²=0.999, v3 R²=0.976, v4 R²=0.499. v4 is low because pointing error is mostly random noise.

---

## 10. The two dashboards — and how they connect

**Neither dashboard is on the satellite. Both are on Earth/ground side.** The satellite side is only simulated data. There is **no live link** between the two dashboards: both read the same saved prediction file (`results/preds/<tag>/<ds>_final.csv`). On the Pi you copy the CSV manually.

### 10.1 Main dashboard — Streamlit (`dashboard/app.py`)
- Runs on the laptop in a browser at `http://localhost:8501`.
- Fetches `results/preds/<tag>/<ds>_final.csv` and `data/synth/<ds>/telemetry.csv`.
- Sidebar:
  - **Experiment:** `main` or `unseen` (which model setup / which predictions folder).
  - **Dataset:** test scenario under that experiment (`main`: `test`, `test_noise2`, `test_noise3`; `unseen`: `test_replay`, `test`). Only datasets that have a `*_final.csv` appear.
  - **Replay slider:** shows windows with `window_id <= upto`; drag left to mimic windows arriving live, drag right to show everything.
  - **Risk levels in table:** filter table rows by Low/Medium/High.
- Main area:
  - **Latest risk card** (for the last shown window): level, score /100, class name.
  - Counts: windows shown, alert windows, high-risk windows.
  - **Telemetry timeline:** 4 stacked plots (`v1..v4`) plus a risk score plot, with alert windows shaded by risk level (orange = Medium, red = High); dotted lines at risk 30 and 70.
  - **Alerts table:** time, window id, predicted class, true class, risk level, risk score, reason. Newest first.
- If no `*_final.csv` exists, it shows a warning `No final prediction files found yet. Showing DEMO data.` and uses fake data in the same format (clearly marked) so the layout can still be shown.
- Example in a screenshot: `main / test`, slider at window 155 → shows 156 windows; "Latest risk LOW 0/100 Normal" is only the latest shown window, not the whole dataset. Drag slider to max for the full dataset.

### 10.2 Pi ground-station replay monitor (`pi/ground_station.py`)
- Runs on a Raspberry Pi (or laptop for testing) as the **Earth ground station display**. Uses only the Python standard library, so it fits a Pi 3A+ (512 MB).
- Takes `--file` pointing to a copy of `<ds>_final.csv`, plus `--speed` (seconds between windows, default 2), `--port` (default 8000), `--start` (first row) and `--limit` (max windows, 0 = all).
- Reads the CSV rows; a background thread releases one row every `speed` seconds:
  - Terminal prints `[ALERT]` or `[ok   ]` lines with time, predicted class, risk level and reason.
  - Page updates: latest risk level, latest class, windows received / total, alerts so far, table of recent windows (latest 25).
- Serves an HTML page at `http://<pi-ip>:8000` and a JSON feed at `/data.json` (the page polls it every second).
- **Important:** it is a **replay of saved predictions**. The ML models are **not** running on the Pi.

### 10.3 Data flow diagram

```
        SATGUARD PIPELINE (laptop, ground side)
        Simulator -> data/synth/... -> windows/features/twin/models
                         |
                         v
        results/preds/<tag>/<ds>_final.csv
                 |                              |
                 | read directly                | manual copy (scp/USB)
                 v                              v
   Streamlit dashboard (app.py)        Pi ground_station.py
   laptop :8501                        Pi :8000
   reads final.csv + telemetry.csv     reads copied final.csv only
   renders page in operator browser    serves HTML + /data.json to browser
```

Demo commands:
```powershell
# Streamlit
python -m streamlit run dashboard/app.py
# Pi monitor on laptop test (use --limit for a short demo)
python pi\ground_station.py --file results\preds\main\test_final.csv --start 0 --limit 30 --speed 1 --port 8000
# then open http://localhost:8000
```
On a real Pi:
```bash
python3 ground_station.py --file test_final.csv --speed 1 --limit 30 --port 8000
# open http://<pi-ip>:8000 on the same Wi-Fi
```
Do not replay all 5,400 test windows at speed 2: that would take about 3 hours.

---

## 11. Demo runbook (2–3 minutes)

1. **Problem:** fixed limits miss small faults and ignore commands; cannot distinguish fault from attack. Mention KA-SAT example.
2. **Data:** simulator makes 4 telemetry channels + commands; faults change one channel, attacks show command oddities or two channels; windows are 5 minutes.
3. **Architecture:** 3 boxes: telemetry twin + IF/AE; command features + XGBoost/RF/IF; fusion RF + baseline. Output = class, risk, reason.
4. **Terminal proof (fast):**
   ```powershell
   .venv\Scripts\python.exe -m src.data.check_datasets
   .venv\Scripts\python.exe -c "import pandas as pd; print(pd.read_csv('results/tables/main/table1_setups.csv').round(3).to_string(index=False))"
   ```
   Show `ALL CHECKS PASSED` and the full system F1 0.923 vs baseline 0.309.
5. **Streamlit:**
   ```powershell
   .venv\Scripts\python.exe -m streamlit run dashboard/app.py
   ```
   Open `http://localhost:8501`. Select `main / test`; drag replay slider from left to right; point out shaded alert windows, risk score lines at 30/70, and the alerts table with reasons. Switch to `unseen / test_replay` to show replay caught without training.
6. **Pi (second terminal):**
   ```powershell
   .venv\Scripts\python.exe pi\ground_station.py --file results\preds\main\test_final.csv --start 0 --limit 30 --speed 1 --port 8000
   ```
   Open `http://localhost:8000`; show terminal `[ALERT]` lines and the web page. Say clearly: "This is the Earth ground station replaying saved predictions; the models are not on the Pi."
7. **Close:** F1 0.923 vs 0.309; FA 0.3% vs 7.5%; 94.3% unseen replay; noise augmentation cuts 3× noise false alarms from 62.8% to 8.4% but still a limitation; synthetic data limitation.

---

## 12. Reproduce from scratch

From the repo root (Windows PowerShell examples):

```powershell
# create and activate environment
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# main pipeline (data, twin, models, fusion, tables, figures)
.venv\Scripts\python.exe run_all.py          # ~12 min; skips existing datasets

# tests
.venv\Scripts\python.exe -m pytest -q        # 16 tests

# extra experiments used in the report (run after main pipeline)
.venv\Scripts\python.exe -m src.telemetry.noise_augmentation
.venv\Scripts\python.exe -m src.telemetry.train_augmented
.venv\Scripts\python.exe -m src.fusion.train_fusion_augmented --tag main
.venv\Scripts\python.exe -m src.fusion.train_fusion_augmented --tag unseen
.venv\Scripts\python.exe -m src.evaluation.failure_analysis
.venv\Scripts\python.exe src\evaluation\compare_fusion.py
```

To regenerate data from nothing, delete/move `data/`, `models/`, `results/preds/` (not committed) and run `run_all.py` again (~15 min). For a true clean-room check, use a fresh copy of the repo and a fresh venv.

**Never commit** `data/`, `models/`, `results/preds/` (listed in `.gitignore`).

---

## 13. Viva questions and short answers

**Q: Why synthetic data? Why not real?**
A: Real public telemetry (ESA-ADB, OPS-SAT) has no command logs and no fault-vs-attack labels. We need both links, exact event labels/times, controlled noise levels, unseen-attack tests, and reproducibility. Limitation: simulated results are higher than real life.

**Q: What is telemetry? What is the command link?**
A: Telemetry = sensor readings the satellite sends down (v1 battery voltage, v2 temperature, v3 power, v4 pointing error). Command link = instructions Earth sends up (command type, sequence number, source, in_pass).

**Q: Why 90 minutes and 540 steps?**
A: One orbit ≈ 90 min = 5,400 s. One sample every 10 s → 5,400 ÷ 10 = 540 steps per orbit. A window is 30 steps = 5 min. 300 orbits = 162,000 steps = 5,400 windows.

**Q: What is the digital twin?**
A: One model per telemetry channel trained on clean healthy data to predict what that channel should read from orbit phase, pass flag and the other channels. The gap between actual and predicted (residual) signals problems.

**Q: Why leave out the channel being predicted?**
A: So the twin cannot copy the sensor; it must predict from orbit context and related channels.

**Q: Why is v4 R² low?**
A: Pointing error is mostly random noise; the other channels are predictable from orbit/load.

**Q: Why 5-minute windows?**
A: Enough samples (30) to compute means/slopes/noise, practical operator decision interval, matches slow orbital changes.

**Q: How are windows labelled?**
A: Event overlapping ≥10 of 30 steps gives the class (biggest overlap wins); otherwise if attack commands occur inside the window, most common attack command label; else normal.

**Q: Why Isolation Forest?**
A: Unsupervised anomaly detector trained only on normal/benign data. It catches unusual patterns, including attacks never seen in training (unseen replay).

**Q: Why an autoencoder too?**
A: A second view of normality: high reconstruction error means unusual. Fusion uses both anomaly scores.

**Q: Why Random Forest and XGBoost?**
A: Both strong on tabular features. RF = many independent trees vote; XGBoost = trees built sequentially fixing errors. We compare on validation F1 and keep the better. Current data: XGBoost wins both tags (main 0.955 vs 0.945; unseen 0.968 vs 0.897).

**Q: Why class weights and macro F1?**
A: Data is imbalanced (4,979 normal vs 45 flood in test). Class weights give rare classes more importance; macro F1 gives each class equal weight, unlike accuracy.

**Q: What is the fusion model?**
A: Final Random Forest combining 8 command features + 16 raw telemetry + 16 z-scored telemetry + 1 flagged-channel count + 5 model scores = 46 inputs → one of six classes.

**Q: Why train fusion on validation?**
A: Base models saw training data; their training predictions are overconfident. Validation predictions are out-of-sample, so fusion learns realistic reliability. Avoids leakage.

**Q: How do you avoid data leakage?**
A: Twin on `twin_clean` only; telemetry scaling from `twin_clean`; baseline stats from train only; command/telemetry models on train only; thresholds from normal validation only; fusion on validation only; test sets never used for training/tuning; command features look only at current/past commands.

**Q: What is the risk score?**
A: `100 × (1 − P(normal))`; Low < 30, Medium 30–70, High > 70; a predicted attack with probability > 70% gets at least 71; unseen replay override gives 100.

**Q: What is SHAP / the reason column?**
A: SHAP measures how much each feature pushed the prediction; we show the top 3 positive features for the predicted class as a short text reason.

**Q: What is the baseline?**
A: Non-AI rule: alarm if any raw telemetry value is >3 std from normal training mean or command count >99th percentile of normal training windows (limit 8 on our data). Shows ML genuinely helps.

**Q: Precision, recall, F1, false alarm, miss rate, delay?**
A: Precision = alarms that are real; recall = events caught; F1 = balance of the two; false alarm = normal windows flagged; miss rate = events with no alert at all; delay = time from event start to first alert.

**Q: Macro F1 vs accuracy?**
A: Accuracy = overall share correct, dominated by normal windows. Macro F1 = average of the six class F1s, so rare attack performance matters.

**Q: AUC 0.973?**
A: Chance a random replay window gets a higher `if_score_cmd` than a random normal window is about 97.3%.

**Q: What is the unseen experiment?**
A: Train without replay; supervised RF cannot catch it (0%), but command Isolation Forest catches 94.3% because replay traffic looks unusual.

**Q: Why noise tests?**
A: Same orbits/events/commands as test, only sensor noise ×2/×3. Isolates robustness. Command side unaffected; telemetry degrades. Noise augmentation retrains telemetry models on clean + noisy normal data.

**Q: Why no LSTM/sequence model?**
A: Scope choice: window-level handcrafted features + tree models are fast, explainable, fit a student project; sequence models are future work.

**Q: What if a window has no commands?**
A: All command features are 0 except `gap_mean` and `gap_min` = 300 s (full window) so it does not look like flooding.

**Q: What does the Pi actually do?**
A: Replays saved `*_final.csv` predictions one window at a time, prints terminal alerts and serves a small web page on port 8000. Stdlib only; **models are not running on Pi**.

**Q: Limitations?**
A: Synthetic data; attack-vs-fault design assumption; 3× noise still 8.4% false alarms after augmentation; freeze/offset vs FDI confusion; small attack classes (~50 windows in test); fusion trained on smaller validation set; no real satellite data; Pi is replay only, not live inference.

**Q: Future work?**
A: More noise levels/adaptive thresholds; test on real ESA telemetry; better features to separate offset vs FDI; sequence models (LSTM); real-time deployment/live inference on edge hardware.

---

## 14. Common mistakes to avoid in the presentation

- Do **not** say the Pi is the satellite or that the satellite has a dashboard. Both dashboards are Earth/ground side; satellite is only simulated.
- Do **not** say the AI models run on the Pi. The Pi replays saved predictions.
- Do **not** say the two dashboards are live-connected. They read the same CSV independently; the Pi gets a copied file.
- Do **not** say Random Forest won the command validation. XGBoost won both tags.
- Do **not** use old numbers from the earlier draft report. Use Section 9 numbers.
- Do **not** claim accuracy alone proves good performance; explain macro F1 and per-class weakness.
- Do **not** say results are from real satellite data; always mention synthetic data as a limitation.
- Do **not** say unseen replay was caught by Random Forest; it was the command Isolation Forest (and fusion override).

---

## 15. One-page cheat sheet of key numbers

| Item | Value |
|---|---|
| Orbit length | 90 min = 5,400 s = 540 steps (10 s each) |
| Window length | 30 steps = 5 min |
| Test set size | 300 orbits = 162,000 steps = 5,400 windows |
| Event windows in `test` | 421 (73 freeze/offset, 203 battery, 45 flood, 49 replay, 51 FDI) |
| Twin R² | v1 0.980, v2 0.999, v3 0.976, v4 0.499 |
| Fusion inputs | 46 features |
| Command features / telemetry model inputs | 8 / 17 |
| Risk levels | Low < 30, Medium 30–70, High > 70 |
| Main test full F1 / FA / delay | 0.923 / 0.3% / 69 s |
| Baseline F1 / FA / delay | 0.309 / 7.5% / 421 s |
| Command only F1 / telemetry only F1 | 0.338 / 0.488 |
| Main accuracy / macro F1 | 97.6% / 0.778 |
| Weakest classes | freeze/offset F1 0.478; FDI F1 0.453 |
| Unseen replay recall | 94.3% (IF), 0% (RF), event F1 0.921, FA 0.53% |
| Unseen replay IF AUC | 0.973 |
| Original robustness macro F1 / FA | .778/.3%, .623/14.4%, .447/62.8% |
| Augmented robustness macro F1 / FA | .803/.3%, .761/1.0%, .622/8.4% |
| Main test misclassified | 128 of 5,400 |
| Tests | 16 passed |

---

## 16. What each member must understand 100%

### 16.0 Shared by ALL three members (everyone must know this cold)

- [ ] Say the project goal in one sentence and name all six classes (what each means: fault vs attack).
- [ ] Explain why we use synthetic data (at least four reasons) and admit the limitation.
- [ ] Explain orbit timing: 90 min = 5,400 s; 10 s steps → 540 steps/orbit; 30-step window = 5 min; 5,400 windows in test.
- [ ] Explain the four telemetry channels and the command file columns.
- [ ] Explain the six event kinds (freeze, offset, drift, flood, replay, fdi) and the fault-one-channel vs attack-two-channels/commands design rule.
- [ ] Draw the pipeline from simulator → windows → twin/residuals → telemetry features/models and command features/models → fusion → final CSV → dashboards.
- [ ] Explain each major model simply: digital twin, Isolation Forest, autoencoder, Random Forest, XGBoost, fusion, baseline, SHAP.
- [ ] Explain leakage rules and why fusion trains on validation.
- [ ] Know all headline numbers in Section 15 and what each metric means (precision, recall, F1, macro F1, accuracy, FA, miss rate, delay, AUC).
- [ ] Explain the dashboard controls (`Experiment`, `Dataset`, replay slider, risk filter) and that the dashboard is a ground operator console.
- [ ] Explain the Pi monitor is an Earth ground-station replay of saved predictions; models do not run on it; no live link between dashboards.
- [ ] Run the demo commands in Section 11 without help.
- [ ] State the main limitations and future work honestly.

### 16.1 Usman Azhar — Data, simulator, digital twin, evaluation, Pi replay

- [ ] Every constant in `config.py` and why it exists; dataset table settings/seeds; tags `main`/`unseen`.
- [ ] Exactly how `simulate_normal` works: sunlight/eclipse phases, load modes (idle/imaging/downlink), battery SOC update, temperature update, pointing-error random walk (AR(1)), noise scaling.
- [ ] Exactly how each event is injected: freeze, offset, drift, flood, replay, fdi (durations, magnitudes, command changes).
- [ ] How `make_windows` cuts windows and applies both labelling rules; why `is_event` exists; class imbalance numbers.
- [ ] Twin: one model per channel, inputs (`sin_phase, cos_phase, in_pass`, other 3 channels), why target is excluded, 80/20 holdout then refit, R² meaning and scores.
- [ ] Residuals formula and why a fault creates a large residual; exact `residuals.csv` columns.
- [ ] `tel_features`: 16 raw features, standardization from `twin_clean`, z-scores, `n_channels_flagged` threshold 3.0; output columns.
- [ ] Baseline? (Ibrahim owns code, but you own metrics/tables) Know the rule and that its thresholds come from train only; command limit 8.
- [ ] Metrics implementation in `metrics.py`: confusion matrix, per-class precision/recall/F1, macro, binary event metrics, false alarm rate, detection delays/miss rate; why delay is capped at 0; thresholds from normal validation 99th percentile.
- [ ] `run_experiments.py`: four setups, how Table 1/2/4/5 are built, exact file names, where tables/figures go; why command-only results are identical across noise sets.
- [ ] `run_all.py`: all 17 stages in order and dependencies (IF before AE; fusion after both branches; experiments last); stage timing (~12 min).
- [ ] Pi monitor: `read_rows` column check; `replay` thread sleeps `--speed`, inserts latest rows, counts alerts, prints lines; `STATE`/`LOCK`; HTTP handler serves HTML on `/` and JSON on `/data.json`; args `--file --speed --port --start --limit`; why `--limit` matters; stdlib only and 512 MB fit; replay-only caveat.
- [ ] Report numbers: know where each table/number comes from; know the difference between original and augmented robustness numbers; know the fresh failure counts.

### 16.2 Ibrahim Gulzar — Command side, baseline, dashboard, demo

- [ ] All 8 command features: how each is computed, which attack it targets, edge cases (no commands → gap 300 s; duplicate seq only from earlier commands; seq jump diff; entropy formula; in_pass parsing; unknown sources list).
- [ ] Supervised command target mapping: flood / replay / other (normal + faults + FDI all "other").
- [ ] Random Forest vs XGBoost settings (300 trees; XGB depth 4, lr 0.1; balanced weights; seed 42) and validation comparison numbers; why XGBoost chosen both tags.
- [ ] Command Isolation Forest: trained on normal + fault windows only, 300 trees, `-score_samples` so higher = anomalous; why it catches unseen replay; AUC 0.973; replay mean 0.706 vs normal 0.445.
- [ ] Why `p_replay` is all zero in `unseen` (no replay in training labels) and how the unseen replay override in fusion compensates.
- [ ] Baseline: exact two rules, train-only statistics, threshold extraction to `baseline.json`, command limit 8, output `alarm` column, weaknesses.
- [ ] Command-only and telemetry-only alarm rules in `run_experiments.py` (p > 0.5 or IF > val threshold; telemetry IF > val threshold) and why thresholds are from normal validation only.
- [ ] Dashboard `app.py` internals: `available_runs()` glob pattern, `load_final`, `load_telemetry`, cached loading, demo fallback format and warning, sidebar selectors and slider filtering `window_id <= upto`, alert shading logic (`alert_spans` merges consecutive same-level alerts), risk plots with 30/70 lines, alerts table filter and formatting (hours:minutes), class display names, `LEVEL_COLOUR`.
- [ ] How to explain a screenshot: `main / test`, slider at 155 shows 156 windows; latest risk is last shown window; alert windows count; high-risk count.
- [ ] Demo flow, including why Streamlit is the operator console and Pi is a separate ground-station replay; commands for both.
- [ ] Report sections you own: problem statement, related work (KA-SAT example), command models, baseline, dashboard/demo; make sure numbers match Section 9.

### 16.3 Haris Zafar — Telemetry models, fusion, explanations, noise augmentation, failure analysis

- [ ] Telemetry features: 16 raw + 16 z + `n_channels_flagged`; how they are derived from residuals and raw telemetry; threshold 3.0; why count channels matters for FDI.
- [ ] Telemetry Isolation Forest: 200 trees, trained on normal windows only, inputs = 16 z + flagged (17), `-decision_function` sign convention, output `if_score_tel`.
- [ ] Autoencoder: StandardScaler + MLPRegressor (16, 4, 16), trained to copy input, reconstruction error mean squared → `ae_score_tel`; why it runs after IF (adds column).
- [ ] Fusion: 46 inputs listed exactly; RF 500 trees, balanced, min_samples_leaf=2; trained on validation predictions; why not training data (overconfidence/leakage).
- [ ] Risk score formula, attack probability > 0.70 → ≥71 rule, risk levels boundaries (Low <30, Medium ≤70, High >70), clipping 0–100.
- [ ] Unseen replay override: threshold = 99th percentile of `if_score_cmd` on normal validation windows; condition `>` threshold → `attack_replay`, risk 100, reason "Replay anomaly threshold exceeded".
- [ ] SHAP: TreeExplainer on fusion RF; top 3 positive contributors for predicted class; fallback to absolute values if no positive; explanation file columns; what SHAP does and does not prove.
- [ ] Noise augmentation math: additional std = base_std × sqrt(level² − 1) to reach total level× noise; base stds; frozen twin reused; clean baseline reused; new IF/AE trained on clean+noise2+noise3 normal windows (3× data); augmented fusion trained on augmented val clean scores and original command scores; paths `data/augmented`, `results/preds_aug`, `results/preds_aug_fusion`, `models/augmented`.
- [ ] Robustness results: original vs augmented macro F1 and FA table; why command side unaffected; augmented unseen results nearly same; triple-noise FA 8.4% still too high.
- [ ] Failure analysis: script logic, how confusion/per-class/failures/top confusions are saved, original vs augmented counts; main test 128 errors, top pairs; unseen test_replay best (13–14 errors); unseen test normal→replay confusions.
- [ ] Report sections you own: abstract, telemetry/fusion method, failure cases, limitations; ensure numbers match Section 9.

### 16.4 Cross-checks everyone should be able to answer
- [ ] "Where does number X come from?" → name the script/table/CSV.
- [ ] "How is this not leakage?" → give the relevant rule from Section 7.
- [ ] "What happens on unseen replay?" → RF 0%, IF 94.3%, fusion override gives 100 risk, full system event F1 0.921.
- [ ] "What is the difference between original and augmented results?" → same main pipeline vs extra experimental chain training telemetry models on clean + noisy normal data.
- [ ] "What is on the Pi?" → standard library replay monitor; saved CSV; web page + terminal; no ML models.
- [ ] "What would you do with more time?" → real data test, sequence models, adaptive thresholds, better FDI vs freeze features, live edge inference.

---

## 17. Files and where everything lives

| Path | What it is |
|---|---|
| `config.py` | All constants, dataset settings, tags |
| `run_all.py` | Runs 17 main pipeline stages |
| `src/data/simulator.py` | Generates normal satellite + injects events |
| `src/data/generate_datasets.py` | Writes the 9 datasets |
| `src/data/check_datasets.py` | Validates dataset files/columns |
| `src/data/make_windows.py` | Cuts windows + labels them |
| `src/twin/features.py` | Twin input features |
| `src/twin/train_twin.py` | Trains 4 channel models, saves `models/twin.joblib` |
| `src/twin/make_residuals.py` | Writes `residuals.csv` |
| `src/telemetry/tel_features.py` | Raw + z telemetry features and flagged channels |
| `src/telemetry/train_iforest.py` | Telemetry Isolation Forest |
| `src/telemetry/train_autoencoder.py` | Telemetry autoencoder |
| `src/telemetry/noise_augmentation.py` | Builds noisy train/val features |
| `src/telemetry/train_augmented.py` | Trains noisy-telemetry IF/AE |
| `src/command/cmd_features.py` | 8 command features |
| `src/command/train_cmd_models.py` | RF, XGBoost, IF; chooses best |
| `src/command/baseline.py` | Fixed-threshold baseline |
| `src/fusion/train_fusion.py` | Fusion RF, risk, SHAP, final CSV |
| `src/fusion/train_fusion_augmented.py` | Augmented fusion experiment |
| `src/evaluation/metrics.py` | Hand-written metrics |
| `src/evaluation/run_experiments.py` | Tables + confusion figures |
| `src/evaluation/failure_analysis.py` | Failure tables/figures |
| `src/evaluation/compare_fusion.py` | Prints original vs augmented unseen comparison |
| `dashboard/app.py` | Streamlit operator dashboard |
| `pi/ground_station.py` | Raspberry Pi replay monitor |
| `tests/` | Pytest tests (16) |
| `results/tables/` | All result CSV tables |
| `results/figures/` | Confusion matrices and figures |
| `results/preds/` | Generated predictions (not committed) |
| `data/` | Generated data (not committed) |
| `models/` | Saved models (not committed) |
| `report/SAT-Guard_Report.docx` | Final report |
| `docs/AI_USE_DISCLOSURE.md` | AI-use disclosure |
| `README.md` | Setup and run commands |

---

*End of guide. If you can explain Sections 1, 2, 7, 9, 10 and your own checklist in Section 16 without notes, you are ready for the viva and the demo.*
