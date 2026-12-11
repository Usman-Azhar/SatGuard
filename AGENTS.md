# Project Rules

- Project: SAT-Guard, a student AI project (course CS351) that detects cyberattacks on satellite telemetry and command links and separates them from natural faults. All data is synthetic or public. Everything is defensive.
- Python 3.10+. Packages: numpy, pandas, scikit-learn, xgboost, matplotlib, plotly, streamlit, joblib, pytest. Run every script from the repo root as a module, for example: python -m src.data.make_windows
- I am a student and must be able to explain every line. Write short, simple functions with docstrings and plain-English comments. After each task, give me a 3-line explanation of what the code does.
- Never invent or hard-code results. Use random seed 42. Only touch files I mention. Create output folders in code with os.makedirs.
- All constants and dataset settings live in config.py. Never repeat them elsewhere.
- Window = 30 steps of 10 seconds. Classes: normal, fault_freeze_offset, fault_battery_thermal, attack_flood, attack_replay, attack_fdi.
- Exact file columns. telemetry.csv: time,v1,v2,v3,v4,label. commands.csv: time,cmd_type,seq_no,source,in_pass,label. events.csv: kind,class,start_time,end_time. windows.csv: window_id,start_time,end_time,label,is_event. residuals.csv: time,r1,r2,r3,r4.
- Never commit data/, models/ or results/preds/.
