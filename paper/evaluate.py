"""
Read-only evaluation replay for the SENTINEL IDS paper.

Loads the ALREADY-TRAINED artifacts (dl_ids_model.npz, ids_model.pkl, scaler.pkl)
and replays the EXACT ids_dl.process_reading pipeline (same constants) over
streams from ids_common. Nothing is retrained, nothing in the repo is modified.
"""
import sys, os, math, json, warnings
warnings.filterwarnings("ignore")

REPO = "/sessions/bold-dreamy-johnson/mnt/drive-download-20260802T130714Z-1-001 3"
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np
import joblib
from collections import deque
from ids_common import (WINDOW, FEATURE_ORDER, window_features,
                        TemporalAutoencoder, simulate_stream, normal_only_stream)

AE = TemporalAutoencoder.load("dl_ids_model.npz")
OLD_MODEL = joblib.load("ids_model.pkl")
OLD_SCALER = joblib.load("scaler.pkl")

# constants copied verbatim from ids_dl.py:62-65
ALARM_LEVEL, EVIDENCE_GAIN, ANOM_BIAS, EVIDENCE_LEAK = 50.0, 7.0, 0.40, 0.90
DEFAULTS = [25, 60, 0, 40, 80, 1, 1000]


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def replay(stream):
    """Return dict of per-message arrays: sentinel alarm, IF detect, evidence,
    single-window alarm (ablation), phase label."""
    buf = deque(maxlen=WINDOW)
    evidence = 0.0
    rows = []
    # IsolationForest scored in one batch (identical result, far faster)
    allfeats = np.array([[d.get(k, dv) for k, dv in zip(FEATURE_ORDER, DEFAULTS)]
                         for d in stream], dtype=float)
    old_all = (OLD_MODEL.predict(OLD_SCALER.transform(allfeats)) == -1).astype(int)
    for i, d in enumerate(stream):
        feats = allfeats[i]
        buf.append({k: d.get(k, dv) for k, dv in zip(FEATURE_ORDER, DEFAULTS)})
        if len(buf) == WINDOW:
            err = float(AE.recon_error(window_features(list(buf)))[0])
            anom = _sigmoid((err - AE.threshold) / (0.5 * AE.threshold + 1e-9))
            single = 1 if err > AE.threshold else 0
        else:
            err, anom, single = 0.0, 0.0, 0
        delta = EVIDENCE_GAIN * (anom - ANOM_BIAS)
        if delta >= 0:
            evidence = float(np.clip(evidence + delta, 0.0, 100.0))
        else:
            evidence = float(np.clip(evidence * EVIDENCE_LEAK + delta, 0.0, 100.0))
        alarm = 1 if evidence >= ALARM_LEVEL else 0
        rows.append(dict(phase=d["_phase"], alarm=alarm, old=int(old_all[i]),
                         ev=evidence, err=err, single=single,
                         temp=float(feats[0])))
    return rows


def rate(rows, key, phase=None):
    sel = [r for r in rows if phase is None or r["phase"] == phase]
    return 100.0 * sum(r[key] for r in sel) / max(len(sel), 1)


def prf(rows, key):
    """precision/recall/F1 treating stealth+aggressive as positive."""
    tp = sum(1 for r in rows if r[key] and r["phase"] != "normal")
    fp = sum(1 for r in rows if r[key] and r["phase"] == "normal")
    fn = sum(1 for r in rows if not r[key] and r["phase"] != "normal")
    p = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    f = 2 * p * rc / max(p + rc, 1e-9)
    return p * 100, rc * 100, f * 100


RES = {}

# ---- 1. benign false-alarm rate, multiple seeds ----
fp_sent, fp_if = [], []
for s in [123, 7, 21, 99, 2024]:
    rows = replay(normal_only_stream(6000, seed=s))
    fp_sent.append(rate(rows, "alarm"))
    fp_if.append(rate(rows, "old"))
RES["benign_fp"] = dict(sentinel_mean=float(np.mean(fp_sent)),
                        sentinel_sd=float(np.std(fp_sent)),
                        if_mean=float(np.mean(fp_if)), if_sd=float(np.std(fp_if)),
                        seeds=[123, 7, 21, 99, 2024],
                        sentinel_all=fp_sent, if_all=fp_if)

# ---- 2. per-phase detection, fuzz sweep, multi-seed ----
sweep = {}
for fz in [1, 2, 3]:
    per_seed = {"stealth_s": [], "stealth_i": [], "agg_s": [], "agg_i": [],
                "norm_s": [], "norm_i": [], "P": [], "R": [], "F": [],
                "Pi": [], "Ri": [], "Fi": [], "single_stealth": []}
    for s in [7, 11, 13, 17, 19]:
        rows = replay(simulate_stream(4000, fuzz=fz, seed=s))
        per_seed["stealth_s"].append(rate(rows, "alarm", "stealth"))
        per_seed["stealth_i"].append(rate(rows, "old", "stealth"))
        per_seed["agg_s"].append(rate(rows, "alarm", "aggressive"))
        per_seed["agg_i"].append(rate(rows, "old", "aggressive"))
        per_seed["norm_s"].append(rate(rows, "alarm", "normal"))
        per_seed["norm_i"].append(rate(rows, "old", "normal"))
        per_seed["single_stealth"].append(rate(rows, "single", "stealth"))
        p, r, f = prf(rows, "alarm"); per_seed["P"].append(p); per_seed["R"].append(r); per_seed["F"].append(f)
        p, r, f = prf(rows, "old"); per_seed["Pi"].append(p); per_seed["Ri"].append(r); per_seed["Fi"].append(f)
    sweep[fz] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in per_seed.items()}
RES["sweep"] = sweep

# ---- 3. cold-start detection latency (msgs into stealth ramp) ----
lat = []
for s in [7, 11, 13, 17, 19, 23, 29]:
    rows = replay(simulate_stream(200, fuzz=1, seed=s))
    start = next(i for i, r in enumerate(rows) if r["phase"] == "stealth")
    fire = next((i for i, r in enumerate(rows) if i >= start and r["alarm"]), None)
    if fire is not None:
        lat.append(fire - start)
RES["latency"] = dict(mean=float(np.mean(lat)), sd=float(np.std(lat)),
                      min=int(min(lat)), max=int(max(lat)), all=lat)

# ---- 4. ablation: evidence accumulator vs single-window threshold ----
rows = replay(simulate_stream(4000, fuzz=1, seed=7))
rows_n = replay(normal_only_stream(4000, seed=123))
RES["ablation"] = dict(
    cusum_stealth=rate(rows, "alarm", "stealth"),
    single_stealth=rate(rows, "single", "stealth"),
    cusum_benign_fp=rate(rows_n, "alarm"),
    single_benign_fp=rate(rows_n, "single"),
)

# ---- 5. trace for figure: evidence vs temperature over one attack cycle ----
tr = replay(simulate_stream(120, fuzz=1, seed=7))
RES["trace"] = dict(temp=[r["temp"] for r in tr], ev=[r["ev"] for r in tr],
                    phase=[r["phase"] for r in tr], old=[r["old"] for r in tr])

# ---- 6. model facts ----
RES["model"] = dict(threshold=float(AE.threshold),
                    dims=[int(AE.W1.shape[0]), int(AE.W1.shape[1]),
                          int(AE.W2.shape[1]), int(AE.W3.shape[1]),
                          int(AE.W4.shape[1])],
                    n_params=int(sum(getattr(AE, p).size for p in
                                     ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"])))

# ---- 7. throughput ----
import time
st = simulate_stream(2000, fuzz=1, seed=7)
t0 = time.perf_counter(); replay(st); t1 = time.perf_counter()
RES["throughput"] = dict(msgs=2000, seconds=t1 - t0,
                         ms_per_msg=1000 * (t1 - t0) / 2000)

out = "/sessions/bold-dreamy-johnson/mnt/outputs/results.json"
with open(out, "w") as f:
    json.dump(RES, f, indent=2)
print(json.dumps({k: v for k, v in RES.items() if k != "trace"}, indent=2))
