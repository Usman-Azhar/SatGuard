"""
SAT-Guard simulator: synthetic satellite telemetry + command traffic,
with injected natural faults and cyberattacks (defensive research use only).

Outputs (in --out folder):
  telemetry.csv : time, v1..v4, label
  commands.csv  : time, cmd_type, seq_no, source, in_pass, label
  events.csv    : kind, class, start_time, end_time   (ground truth, for detection delay)

Run:  python simulator.py --orbits 300 --seed 0 --out data/synth_train --plot
Unseen-attack test set:  python simulator.py --seed 1 --events replay --out data/synth_test_replay
Noisier test set:        python simulator.py --seed 2 --noise 2.0 --out data/synth_test_noisy
"""
import argparse, os
import numpy as np
import pandas as pd

DT = 10                      # seconds per step
ORBIT_STEPS = 540            # 90-minute orbit
ECLIPSE_FRAC = 0.35          # fraction of orbit in Earth's shadow
PASS_START, PASS_LEN = 200, 60   # ground-station pass window (steps into orbit)
TLM = ["v1", "v2", "v3", "v4"]   # v1 battery V, v2 temperature C, v3 power W, v4 pointing error deg
CMD_TYPES = ["PING", "GET_TLM", "SET_MODE", "SLEW", "UPLOAD_TABLE"]
CMD_PROBS = [0.4, 0.4, 0.1, 0.05, 0.05]

# kind -> (class label, (min_len, max_len) in steps)
EVENTS = {
    "freeze": ("fault_freeze_offset", (30, 120)),     # sensor stuck
    "offset": ("fault_freeze_offset", (60, 200)),     # sensor bias
    "drift":  ("fault_battery_thermal", (150, 400)),  # battery sag / thermal rise
    "flood":  ("attack_flood", (15, 50)),             # command flooding
    "replay": ("attack_replay", (30, 90)),            # old commands re-sent
    "fdi":    ("attack_fdi", (60, 200)),              # false-data injection on 2 channels
}


def in_pass_of(step):
    ph = np.asarray(step) % ORBIT_STEPS
    return (ph >= PASS_START) & (ph < PASS_START + PASS_LEN)


# ---------------------------------------------------------------- normal physics
def simulate_normal(n_orbits, rng, noise=1.0):
    """Simple coupled model: sun -> battery charge, load -> battery drain + heat."""
    n = n_orbits * ORBIT_STEPS
    step = np.arange(n)
    phase = step % ORBIT_STEPS
    sunlit = phase < ORBIT_STEPS * (1 - ECLIPSE_FRAC)
    in_pass = in_pass_of(step)

    # per-orbit jitter on when imaging starts
    jitter = np.repeat(rng.integers(-10, 11, n_orbits), ORBIT_STEPS)
    imaging = (phase >= 90 + jitter) & (phase < 150 + jitter)
    mode = np.where(in_pass, 2, np.where(imaging, 1, 0))      # 0 idle, 1 imaging, 2 downlink
    load = np.array([40.0, 70.0, 55.0])[mode]                  # watts

    CAP, SOLAR = 400e3, 100.0                                  # joules, watts
    soc = np.empty(n); s = 0.9
    for i in range(n):
        s += ((SOLAR if sunlit[i] else 0.0) - load[i]) * DT / CAP
        s = min(s, 1.0)
        soc[i] = s

    temp = np.empty(n); t = 20.0
    for i in range(n):
        target = 10 + 15 * sunlit[i] + 0.15 * load[i]
        t += (target - t) * 0.02
        temp[i] = t

    ar = np.empty(n); x = 0.0
    eps = rng.normal(0, 0.02, n)
    for i in range(n):
        x = 0.9 * x + eps[i]
        ar[i] = x

    df = pd.DataFrame({
        "time": step * DT,
        "v1": 24 + 6 * soc - 0.02 * load + rng.normal(0, 0.05 * noise, n),
        "v2": temp + rng.normal(0, 0.2 * noise, n),
        "v3": load + rng.normal(0, 1.5 * noise, n),
        "v4": 0.1 + ar + 0.15 * (mode == 1) + rng.normal(0, 0.01 * noise, n),
    })
    return df, in_pass


def normal_commands(in_pass, rng):
    """Operators send commands only during ground passes. Counter seq_no increments."""
    hits = np.flatnonzero(rng.random(len(in_pass)) < np.where(in_pass, 0.2, 0.0))
    return pd.DataFrame({
        "step": hits, "cmd_type": rng.choice(CMD_TYPES, len(hits), p=CMD_PROBS),
        "seq_no": np.arange(len(hits)) % 65536, "source": "gs_main", "label": "normal"})


# ---------------------------------------------------------------- injection
def inject_telemetry(df, kind, s, e, rng, sd):
    """Corrupt rows s..e-1 in place. Works on any frame with columns v1..v4,
    so the same function can be applied to real ESA channels (renamed v1..v4)."""
    n = e - s
    if kind == "freeze":
        c = str(rng.choice(TLM)); a = df[c].to_numpy().copy(); a[s:e] = a[s]; df[c] = a
    elif kind == "offset":
        c = str(rng.choice(TLM)); a = df[c].to_numpy().copy()
        a[s:e] += rng.choice([-1, 1]) * rng.uniform(1.5, 3.0) * sd[c]; df[c] = a
    elif kind == "drift":
        c = str(rng.choice(["v1", "v2"])); a = df[c].to_numpy().copy()
        sign = -1 if c == "v1" else 1                          # battery sags, temperature rises
        a[s:e] += sign * rng.uniform(2, 4) * sd[c] * np.linspace(0, 1, n); df[c] = a
    elif kind == "fdi":
        ramp = np.minimum(1.0, np.linspace(0, 1, n) * 5)       # plausible: ramps in, then holds
        for c in rng.choice(TLM, 2, replace=False):
            c = str(c); a = df[c].to_numpy().copy()
            a[s:e] += rng.choice([-1, 1]) * rng.uniform(1.0, 2.0) * sd[c] * ramp; df[c] = a


def attack_commands(kind, s, e, normal, rng):
    """Extra command rows created by an attack. Attacker doesn't know the seq counter."""
    rows = []
    if kind == "flood":
        for st in range(s, e):
            for _ in range(rng.poisson(4)):
                rows.append((st, rng.choice(CMD_TYPES), int(rng.integers(0, 65536)), "unknown", "attack_flood"))
    elif kind == "replay":
        pool = normal[normal.step < s - ORBIT_STEPS]
        k = min(len(pool), int(rng.integers(8, 20)))
        i0 = int(rng.integers(0, len(pool) - k + 1))
        old = pool.iloc[i0:i0 + k]
        new_steps = np.sort(rng.integers(s, e, k))
        for st, (_, r) in zip(new_steps, old.iterrows()):
            rows.append((st, r.cmd_type, int(r.seq_no), "gs_main", "attack_replay"))   # spoofed source, old seq_no
    elif kind == "fdi":                                        # off-schedule probe commands just before
        for _ in range(int(rng.integers(3, 9))):
            rows.append((int(rng.integers(max(0, s - 30), s)), rng.choice(CMD_TYPES),
                         int(rng.integers(0, 65536)), "unknown", "attack_fdi"))
    return rows


def generate(n_orbits=300, seed=0, noise=1.0, event_types=None, mean_gap_orbits=2.5):
    rng = np.random.default_rng(seed)
    event_types = event_types or list(EVENTS)
    tel, in_pass = simulate_normal(n_orbits, rng, noise)
    normal = normal_commands(in_pass, rng)
    sd = tel[TLM].std()                                         # computed before any injection
    n = len(tel)
    tel["label"] = "normal"
    labels = np.array(["normal"] * n, dtype=object)

    # place events one after another with random gaps (never overlapping)
    events, step = [], 2 * ORBIT_STEPS
    while True:
        kind = str(rng.choice(event_types)); cls, (lo, hi) = EVENTS[kind]
        dur = int(rng.integers(lo, hi + 1))
        step += int(rng.integers(ORBIT_STEPS, int(2 * mean_gap_orbits * ORBIT_STEPS)))
        if step + dur + ORBIT_STEPS > n:
            break
        events.append((kind, cls, step, step + dur)); step += dur

    extra = []
    for kind, cls, s, e in events:
        inject_telemetry(tel, kind, s, e, rng, sd)
        extra += attack_commands(kind, s, e, normal, rng)
        labels[s:e] = cls
    tel["label"] = labels

    atk = pd.DataFrame(extra, columns=["step", "cmd_type", "seq_no", "source", "label"])
    cmds = pd.concat([normal, atk]).sort_values("step", kind="stable").reset_index(drop=True)
    cmds["time"] = cmds.step * DT
    cmds["in_pass"] = in_pass_of(cmds.step).astype(int)
    cmds = cmds[["time", "cmd_type", "seq_no", "source", "in_pass", "label"]]

    ev = pd.DataFrame(events, columns=["kind", "class", "start", "end"])
    ev["start_time"], ev["end_time"] = ev.start * DT, ev.end * DT
    return tel, cmds, ev[["kind", "class", "start_time", "end_time"]]


def plot_preview(tel, ev, path, orbits=25):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"fault_freeze_offset": "tab:orange", "fault_battery_thermal": "tab:red",
              "attack_flood": "tab:purple", "attack_replay": "tab:green", "attack_fdi": "tab:blue"}
    m = tel.time < orbits * ORBIT_STEPS * DT
    fig, ax = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    for a, c, name in zip(ax, TLM, ["battery V", "temp C", "power W", "pointing deg"]):
        a.plot(tel.time[m] / 3600, tel[c][m], lw=0.6, color="k"); a.set_ylabel(name)
        for _, r in ev.iterrows():
            if r.start_time < orbits * ORBIT_STEPS * DT:
                a.axvspan(r.start_time / 3600, r.end_time / 3600, color=colors[r["class"]], alpha=0.3)
    ax[-1].set_xlabel("hours")
    fig.suptitle("Shaded = injected events (" + ", ".join(colors) + ")", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--orbits", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise", type=float, default=1.0, help="measurement-noise multiplier")
    p.add_argument("--events", nargs="+", default=None, choices=list(EVENTS), help="event kinds to inject")
    p.add_argument("--gap", type=float, default=2.5, help="mean gap between events, in orbits")
    p.add_argument("--out", default="data/synth")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()

    tel, cmds, ev = generate(a.orbits, a.seed, a.noise, a.events, a.gap)
    os.makedirs(a.out, exist_ok=True)
    tel.to_csv(f"{a.out}/telemetry.csv", index=False)
    cmds.to_csv(f"{a.out}/commands.csv", index=False)
    ev.to_csv(f"{a.out}/events.csv", index=False)
    if a.plot:
        plot_preview(tel, ev, f"{a.out}/preview.png")
    print(f"telemetry rows: {len(tel)}, command rows: {len(cmds)}, events: {len(ev)}")
    print("telemetry labels:\n", tel.label.value_counts().to_string())
    print("command labels:\n", cmds.label.value_counts().to_string())
