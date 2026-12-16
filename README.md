# SAT-Guard

CS351 Artificial Intelligence, semester project.
Team: 
Usman Azhar (2024653)
Ibrahim Gulzar (2024409) 
Haris Zafar (2024396)

## Project summary
SAT-Guard is a defensive AI system that watches satellite telemetry and command
links, detects cyberattacks and separates them from natural faults. It
classifies every 5-minute window into six classes: normal, fault_freeze_offset,
fault_battery_thermal, attack_flood, attack_replay and attack_fdi.
A digital twin (gradient boosting regressors) predicts normal telemetry, and its
residuals feed telemetry anomaly models (Isolation Forest, autoencoder). Command
features feed Random Forest, XGBoost and Isolation Forest. A fusion Random Forest
combines everything into a class, a risk score and a short reason. A fixed
threshold rule is the non-AI baseline. All data is synthetic (our own simulator)
and the physics is simplified, so scores are higher than real systems would give.

## Setup
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt   # Windows
source .venv/Scripts/activate      # Windows Git Bash (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Regenerate the data
Data, models and prediction files are not stored in Git. Recreate them with:
```
python -m src.data.generate_datasets
python -m src.data.make_windows --all
```

## Run the whole pipeline
```
python run_all.py                      # all stages (~12 minutes)
python run_all.py --until make_residuals   # stop after one stage
python run_all.py --list               # show stage names
```
Stages run in order and stop at the first failure. Tables go to
`results/tables/<tag>/` and figures to `results/figures/`.
Tags: `main` (train on train_all, fusion on val, test on test, test_noise2,
test_noise3) and `unseen` (trained without replay, tested on test_replay, test).

### Extra experiments (not part of run_all.py)
The noise-augmented experiment and failure-case analysis used in the report run
after the main pipeline:
```
python -m src.telemetry.noise_augmentation
python -m src.telemetry.train_augmented
python -m src.fusion.train_fusion_augmented --tag main
python -m src.fusion.train_fusion_augmented --tag unseen
python -m src.evaluation.failure_analysis
python src/evaluation/compare_fusion.py     # optional unseen comparison printout
```

## Tests
```
pytest -q
```

## Dashboard (Streamlit)
```
streamlit run dashboard/app.py
```
It reads `results/preds/<tag>/<ds>_final.csv` and `data/synth/<ds>/telemetry.csv`.
Without prediction files it shows clearly marked demo data.

## Raspberry Pi ground-station replay monitor
`pi/ground_station.py` is a separate lightweight demo: it replays saved
predictions from a final CSV window by window, prints them in the terminal and
serves a small web page on port 8000. It uses only the Python standard library;
the ML models are NOT running on the Pi.
```
python pi/ground_station.py --file results/preds/main/test_final.csv --speed 1 --limit 30 --port 8000
# open http://localhost:8000  (on a Pi: python3 ground_station.py --file test_final.csv --speed 2 --port 8000)
```
Use `--limit` and `--start` for demos: replaying all 5,400 test windows at
speed 2 would take about 3 hours.

## Folder structure
```
config.py            shared constants and dataset settings
run_all.py           runs the main pipeline
src/data/            simulator, dataset generation, checks, windows
src/twin/            digital twin training, residuals, residual check
src/command/         command features, command models, baseline
src/telemetry/       telemetry features, Isolation Forest, autoencoder, noise augmentation
src/fusion/          fusion classifier, risk score, explanations
src/evaluation/      metrics, experiment tables, failure analysis, comparison
dashboard/           Streamlit dashboard
pi/                  Raspberry Pi ground-station replay monitor
tests/               pytest tests
report/              final report (SAT-Guard_Report.docx)
docs/                AI-use disclosure
data/ models/ results/preds/   generated, not committed
```

## Datasets and licenses
- Synthetic data from our own simulator (`src/data/simulator.py`), generated
  with fixed seeds (settings in `config.py`).
- The ESA Anomalies Dataset (CC BY 3.0 IGO) was considered for a real-data test
  but was NOT used in this project.

## AI-assistance disclosure
See `docs/AI_USE_DISCLOSURE.md`.

## Group members
Usman Azhar: data, digital twin, evaluation, Pi replay monitor. Ibrahim Gulzar:
command side, baseline, dashboard. Haris Zafar: telemetry models, fusion,
explanations.
