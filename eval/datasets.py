"""
eval/datasets.py - benign data loaders (NOT simulate_stream) + attack injector.

E1 exists to remove the generator-circularity threat noted in PROJECT_DOSSIER.md:
the committed model was trained on ids_common.simulate_stream and evaluated on the
same generator.  Here the autoencoder is (re)trained ONLY on benign data from a
different source, and evaluated on a DISJOINT test stream into which we inject a
labelled stealth-drift attack.

Benign sources supported:
  (a) real ESP-32 logs  : CSV files under eval/data/esp32_logs/ (sensor schema)
  (b) public IoT dataset: TON_IoT / WUSTL-IIoT under eval/data/<name>/ (mapped)
If the requested source is absent the loader prints exactly what to download / where
to put it and exits (no fabricated data).

A third source, `selftest` (AR(1) synthetic benign), exists ONLY to exercise the
harness plumbing; it is clearly not valid scientific data and run_e1 labels its
outputs accordingly.
"""
import os
import sys
import glob

import numpy as np
import pandas as pd

# reuse the repo's schema so features/models are identical to production
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ids_common import FEATURE_ORDER, DRIFT_CHANNELS, WINDOW  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# defaults mirroring the ESP-32 stealth phase (esp32code.txt): per-channel drift
# coefficients and the "normal" clamp band the attacker stays inside.
DRIFT_COEFFS = {"temperature": +1.0, "humidity": +0.5, "sound_level": +0.7, "battery": -0.2}
CLAMP_BANDS = {"temperature": (22.0, 32.0), "humidity": (45.0, 70.0),
               "sound_level": (35.0, 50.0), "battery": (60.0, 100.0)}
_DEFAULTS = {"temperature": 25.0, "humidity": 60.0, "movement": 0,
             "sound_level": 40.0, "battery": 80.0, "fuzz": 1, "interval": 1000}


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def _row_to_reading(row):
    r = {}
    for k in FEATURE_ORDER:
        try:
            r[k] = float(row[k]) if k in row and row[k] != "" else _DEFAULTS[k]
        except (ValueError, TypeError):
            r[k] = _DEFAULTS[k]
    return r


def load_esp32_csv(directory=None):
    """Load real ESP-32 benign logs from a directory of CSVs (sensor schema)."""
    directory = directory or os.path.join(DATA, "esp32_logs")
    files = sorted(glob.glob(os.path.join(directory, "*.csv")))
    if not files:
        sys.exit(
            "\n[E1] No real ESP-32 logs found.\n"
            f"      Expected one or more CSV files in: {directory}\n"
            "      Each CSV must have columns (at least the drift channels):\n"
            f"        {', '.join(FEATURE_ORDER)}\n"
            "      To capture them: run ids_dl.py, let the ESP-32 send only NORMAL\n"
            "      traffic (no attack phase), and save the logged rows as CSV here.\n"
            "      Optional 'attack_active' or 'label' column -> only benign rows are used.\n")
    readings = []
    for f in files:
        df = pd.read_csv(f)
        label_col = next((c for c in ("attack_active", "label", "type") if c in df.columns), None)
        if label_col is not None:
            benign_mask = df[label_col].astype(str).str.lower().isin(["0", "0.0", "normal", "benign", "false"])
            df = df[benign_mask]
        missing = [c for c in DRIFT_CHANNELS if c not in df.columns]
        if missing:
            sys.exit(f"[E1] {f} is missing required channel columns: {missing}")
        readings.extend(_row_to_reading(row) for _, row in df.iterrows())
    if len(readings) < 50 * WINDOW:
        sys.exit(f"[E1] Only {len(readings)} benign rows found; need >= {50 * WINDOW} "
                 "for a meaningful train/calib/test split.")
    print(f"[E1] loaded {len(readings)} real ESP-32 benign readings from {len(files)} file(s)")
    return readings


def load_public(name="ton_iot", channels=None, label_col=None, benign_value=None):
    """Load benign rows from a public IoT dataset by mapping 4 numeric columns to
    the drift channels.  `channels` maps DRIFT_CHANNELS -> dataset column names."""
    name = name.lower()
    directory = os.path.join(DATA, name)
    csvs = sorted(glob.glob(os.path.join(directory, "*.csv")))
    if not csvs:
        homes = {"ton_iot": "TON_IoT (UNSW): search 'TON_IoT dataset UNSW Canberra'",
                 "wustl_iiot": "WUSTL-IIoT-2021: search 'WUSTL IIoT dataset'"}
        sys.exit(
            f"\n[E1] Public dataset '{name}' not found.\n"
            f"      Expected CSV(s) in: {directory}\n"
            f"      Download: {homes.get(name, 'the dataset from its official source')}\n"
            "      Then re-run with --source public --dataset <name> and pass a column\n"
            "      mapping via --channels 'temperature=<col>,humidity=<col>,"
            "sound_level=<col>,battery=<col>' plus --label-col and --benign-value.\n")
    if not channels:
        sys.exit("[E1] --channels mapping is required for a public dataset (4 numeric columns).")
    df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    if label_col and label_col in df.columns and benign_value is not None:
        df = df[df[label_col].astype(str) == str(benign_value)]
    readings = []
    for _, row in df.iterrows():
        r = dict(_DEFAULTS)
        ok = True
        for ch, col in channels.items():
            try:
                r[ch] = float(row[col])
            except (KeyError, ValueError, TypeError):
                ok = False; break
        if ok:
            readings.append(r)
    if len(readings) < 50 * WINDOW:
        sys.exit(f"[E1] Only {len(readings)} benign rows after mapping; need >= {50 * WINDOW}.")
    print(f"[E1] loaded {len(readings)} benign readings from public dataset '{name}'")
    return readings


def synth_benign_ar1(n, seed=0):
    """AR(1) mean-reverting benign generator. SELF-TEST ONLY (not simulate_stream,
    not a scientific dataset) - used only to exercise the harness plumbing."""
    rng = np.random.default_rng(seed)
    base = {"temperature": 25.0, "humidity": 60.0, "sound_level": 40.0, "battery": 80.0}
    sd = {"temperature": 0.8, "humidity": 1.2, "sound_level": 1.0, "battery": 0.6}
    phi = 0.6
    state = dict(base)
    out = []
    for _ in range(n):
        r = dict(_DEFAULTS)
        for ch in DRIFT_CHANNELS:
            state[ch] = base[ch] + phi * (state[ch] - base[ch]) + rng.normal(0, sd[ch])
            r[ch] = round(float(state[ch]), 3)
        r["movement"] = int(rng.integers(0, 2))
        out.append(r)
    return out


# --------------------------------------------------------------------------- #
# Attack injector (labelled stealth drift)
# --------------------------------------------------------------------------- #
def inject_stealth(readings, onset, drift_rate=0.2, coeffs=None, bands=None):
    """Inject a slow in-range drift into a benign trace from `onset` onward.

    Returns (new_readings, labels, onset). Each channel's value = benign value +
    coeff*drift_rate*(i-onset), clamped to its normal band; labels[i]=1 for i>=onset.
    The real sensor noise is preserved; only a monotone trend is added.
    """
    coeffs = coeffs or DRIFT_COEFFS
    bands = bands or CLAMP_BANDS
    out, labels = [], []
    for i, r in enumerate(readings):
        nr = dict(r)
        if i >= onset:
            step = i - onset
            for ch in DRIFT_CHANNELS:
                lo, hi = bands[ch]
                val = float(r[ch]) + coeffs.get(ch, 0.0) * drift_rate * step
                nr[ch] = float(np.clip(val, lo, hi))
            labels.append(1)
        else:
            labels.append(0)
        out.append(nr)
    return out, labels, onset


# --------------------------------------------------------------------------- #
# Strict, temporal, disjoint split
# --------------------------------------------------------------------------- #
def split_disjoint(readings, train_frac=0.5, calib_frac=0.2):
    """Contiguous temporal split into train / calibration / test.

    Fails loudly if the index ranges are not disjoint (guards against leakage:
    the autoencoder must never see any test message during training).
    """
    n = len(readings)
    n_tr = int(n * train_frac)
    n_ca = int(n * calib_frac)
    train_idx = set(range(0, n_tr))
    calib_idx = set(range(n_tr, n_tr + n_ca))
    test_idx = set(range(n_tr + n_ca, n))
    # HARD assertion: no index may appear in more than one split.
    assert train_idx.isdisjoint(calib_idx), "LEAKAGE: train/calib overlap"
    assert train_idx.isdisjoint(test_idx), "LEAKAGE: train/test overlap"
    assert calib_idx.isdisjoint(test_idx), "LEAKAGE: calib/test overlap"
    assert len(train_idx) + len(calib_idx) + len(test_idx) == n
    train = readings[:n_tr]
    calib = readings[n_tr:n_tr + n_ca]
    test = readings[n_tr + n_ca:]
    return {"train": train, "calib": calib, "test": test,
            "ranges": {"train": (0, n_tr), "calib": (n_tr, n_tr + n_ca), "test": (n_tr + n_ca, n)}}


# --------------------------------------------------------------------------- #
# Windowing helpers (used by all models)
# --------------------------------------------------------------------------- #
def windows(readings, W=WINDOW):
    """Yield (end_index, window) for every full length-W window."""
    for end in range(W - 1, len(readings)):
        yield end, readings[end - W + 1:end + 1]


def window_sequence(window):
    """W x C array of raw drift-channel values (input for the recurrent AE)."""
    return np.array([[float(r[ch]) for ch in DRIFT_CHANNELS] for r in window], dtype=float)
