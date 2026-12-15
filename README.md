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
python run_all.py                      # all stages
python run_all.py --until make_residuals   # stop after one stage
python run_all.py --list               # show stage names
```
Stages run in order and stop at the first failure. Tables go to
`results/tables/<tag>/` and figures to `results/figures/`.
Tags: `main` (train on train_all, fusion on val, test on test, test_noise2,
test_noise3) and `unseen` (trained without replay, tested on test_replay, test).

## Tests
```
pytest -q
```

## Dashboard
```
streamlit run dashboard/app.py
```
It needs the prediction files from the pipeline; without them it shows demo data.

## Folder structure
```
config.py            shared constants and dataset settings
run_all.py           runs the full pipeline
src/data/            simulator, dataset generation, checks, windows
src/twin/            digital twin training, residuals, residual check
src/command/         command features, command models, baseline
src/telemetry/       telemetry features, Isolation Forest, autoencoder
src/fusion/          fusion classifier, risk score, explanations
src/evaluation/      metrics, experiment tables, failure analysis
dashboard/           Streamlit app
tests/               pytest tests
docs/, report/, slides/   documents
data/ models/ results/preds/   generated, not committed
```

## Datasets and licenses
- Synthetic data from our own simulator (`src/data/simulator.py`), generated
  with fixed seeds (settings in `config.py`).
- The ESA Anomalies Dataset (CC BY 3.0 IGO) was considered for a real-data test
  but was NOT used in this project.

## AI-assistance disclosure
See `docs/AI_USE_DISCLOSURE.md` (to be completed and signed off by all members).

## Group members
Usman Azhar: data, digital twin, evaluation. Ibrahim Gulzar: command side,
baseline, dashboard. Haris Zafar: telemetry models, fusion, explanations.
