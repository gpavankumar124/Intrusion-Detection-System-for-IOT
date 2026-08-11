# PROJECT_DOSSIER.md

Investigation of the codebase prior to writing the paper. **Every claim cites a
file path.** Facts I *inferred* rather than read directly are tagged `(INFERRED)`.
Numbers I *measured* by a read-only replay are tagged `(MEASURED — read-only)` and
the exact method is given in §5 so they are reproducible.

Repo root: `drive-download-20260802T130714Z-1-001 3/` · **Not a git repository**
(`git rev-parse` fails), so there is **no commit history** to mine. There is
**no README, no `requirements.txt`/`pyproject.toml`, and no test files**
(`find` for `test_*.py` returns nothing). Total ≈ **1,915 lines** across 13
source files (`wc -l`).

---

## 1. Problem the system solves

Stealth **data-integrity attacks on IoT sensor telemetry**: an attacker nudges a
sensor's readings a little each message while keeping every individual value
inside its normal range, so a per-message anomaly detector never fires. The
device firmware demonstrates exactly this (`esp32code.txt:53-67`, the
`STEALTH` phase uses `drift = 0.1 + fuzz_level*0.1` then `constrain(...)` to clamp
the poisoned value back into the normal band).

Why existing per-message detection is insufficient is shown *in the repo itself*:
the legacy detector `ids_ml.py` scores **one message's 7 features at a time**
(`ids_ml.py:31-47`) with an IsolationForest and has no temporal memory, so a slow
drift passes every check. The temporal detector is the proposed remedy.

A second problem is addressed later: **device spoofing / rogue injection** — the
telemetry endpoint has no authentication (`ids_dl.py` `root()` accepts any POST),
so any host can impersonate the sensor. This motivates the gateway defenses
(`ids_gateway.py`, `ids_auth_gateway.py`).

## 2. Architecture and end-to-end execution path

Three cooperating roles over HTTP/JSON on a LAN:

1. **Device (attacker-controlled)** — `esp32code.txt` / `esp32code_auth.txt`
   (ESP-32 firmware). Emits sensor JSON ~1/s over Wi-Fi (`esp32code.txt:102-116`,
   `loop()` at `:135-142`), cycling phases NORMAL→STEALTH→AGGRESSIVE→RESET driven
   by an internal counter (`esp32code.txt:45-86`), and exposes `GET /command` to
   be retuned live (`esp32code.txt:19-31`).
2. **Detector (defender)** — `ids_dl.py` Flask server on `0.0.0.0:8080`
   (`ids_dl.py:420-423`). `POST /` → `process_reading()` (`ids_dl.py:137-186`);
   `GET /feedback` → current alarm (`ids_dl.py:223-225`); `GET /state` → dashboard
   JSON (`ids_dl.py:228-242`); `GET /` → self-contained dashboard
   (`ids_dl.py:288-417`).
3. **Adaptive adversary** — `ai_controller_ml.py`, a closed loop that picks
   stealthy `(fuzz, interval)` settings, commands the device, and reads the
   detector's verdict (`ai_controller_ml.py:66-160`).

Detection pipeline inside `process_reading()`: append reading to a length-`WINDOW`
buffer → `window_features()` → autoencoder `recon_error()` →
sigmoid anomaly score → CUSUM-style evidence update → alarm if evidence ≥ 50
(`ids_dl.py:150-166`). The old IsolationForest is scored in parallel for
comparison (`ids_dl.py:106-116`, `168-169`).

**Spoofing defenses** (added later) sit in front of the detector: run the existing
IDS on :8090 unchanged via `run_ids_8090.py:11-14` (`from ids_dl import app`), and
put a gateway on :8080 that forwards genuine traffic and blocks spoofed:
- `ids_gateway.py` — source-IP fingerprint (trust-on-first-use), `_check()` at
  `ids_gateway.py:39-52`; genuine → forward (`:75-83`), spoofed → block (`:85-90`);
  GET requests proxied to the IDS (`_proxy()` `:60-70`).
- `ids_auth_gateway.py` — cryptographic device auth; verifies an HMAC signature +
  fresh nonce per message (`ids_auth_gateway.py:88-129`) using `device_auth.verify`.

## 3. Core technical contribution (novel logic vs. glue)

**Genuinely novel / non-boilerplate:**
- **Trend feature engineering for in-range drift** — `window_features()`
  (`ids_common.py:44-73`): per drift channel it computes `net_change`,
  `signed_drift`, monotonicity `mono`, `mean_abs_delta`, `spread` (5 stats × 4
  channels = 20 features, `ids_common.py:76`). Designed to be ≈0 for a
  mean-reverting device and grow under a drag — the information a per-message model
  discards. The `interval` field is deliberately excluded (`ids_common.py:70-72`).
- **Pure-NumPy temporal autoencoder**, incl. hand-written forward pass,
  back-propagation, and Adam optimizer (`ids_common.py:79-190`;
  `_forward` `:108-113`, `recon_error` `:118-122`, `fit` `:124-172`). Architecture
  20→16→6→16→20 with tanh; trained **only on normal windows**; anomaly threshold =
  99th percentile of normal reconstruction error (`ids_common.py:169-171`).
- **Evidence accumulator (CUSUM-style) with asymmetric dynamics** — grows fast
  when a window looks anomalous, leaks (`×0.90`) when calm, so only a *sustained*
  attack crosses the alarm (`ids_dl.py:159-166`; constants `ALARM_LEVEL=50`,
  `EVIDENCE_GAIN=7`, `ANOM_BIAS=0.40`, `EVIDENCE_LEAK=0.90` at `ids_dl.py:62-65`).
- **Firmware-faithful simulator** mirroring the ESP-32 phase logic so the model
  can be trained/evaluated offline (`ids_common.py:196-277`, `simulate_stream`
  and `normal_only_stream`).
- **Closed-loop adaptive adversary** — `best_settings()` searches 8 candidate
  settings and keeps the one a *surrogate* model (the old IsolationForest) rates
  most normal (`ai_controller_ml.py:66-84`), then drives the real device and reads
  `/state` (`ai_controller_ml.py:87-114`).
- **Identity/authentication layer as defense-in-depth** — IP trust-on-first-use
  (`ids_gateway.py:39-52`) and HMAC-SHA256 message signing with nonce-based replay
  protection (`device_auth.py:24-34`, `ids_auth_gateway.py:88-129`,
  device side `esp32code_auth.txt:22-42` `hmacSha256()` + `:152-160` signing).

**Boilerplate / library glue:** Flask routing and the dashboard HTML/JS
(`ids_dl.py:206-417`); `joblib.load` of the pickled IsolationForest
(`ids_dl.py:52-56`); `urllib` HTTP clients (`ai_controller_ml.py`,
`rogue_device.py`, `genuine_sender.py`); the reverse-proxy in the gateways
(`ids_gateway.py:60-70`, `ids_auth_gateway.py:52-62`).

## 4. Key algorithms / methods

| Method | File:lines | What it does | Complexity | Trade-off visible in code |
|---|---|---|---|---|
| `window_features` | `ids_common.py:44-73` | 10-msg window → 20 trend features | O(W·C) per window | Drops `interval` (noise) `:70-72`; only 4 drift channels `:37` |
| `TemporalAutoencoder.recon_error` | `ids_common.py:118-122` | MSE reconstruction error = anomaly score | O(D·H) per row | Tiny net (few hundred weights) → fast, but low capacity |
| `TemporalAutoencoder.fit` | `ids_common.py:124-172` | Adam + MSE on normal windows | O(epochs·N·D·H) | 400 epochs, lr 3e-3, batch 64 fixed `:42 (train)`; threshold = P99 `:171` |
| evidence CUSUM | `ids_dl.py:159-166` | accumulate/leak → sustained-attack alarm | O(1) per msg | Asymmetric grow/leak; static threshold 50 (no per-device adaptation) |
| `_apply_live_phase` | `ids_dl.py:119-134` | drives dashboard/scoreboard from device's `phase` label | O(1) | Ground-truth trusts the device's self-reported phase |
| `_old_scores` (baseline) | `ids_dl.py:106-116` | IsolationForest per-message verdict | O(trees·depth) | Per-message; structurally blind to drift |
| `best_settings` (attacker) | `ai_controller_ml.py:66-84` | random search vs. surrogate model | O(K) candidates (K=8) | Optimizes against the *old* model, not the AE |
| `_check` (IP gateway) | `ids_gateway.py:39-52` | source-IP trust-on-first-use | O(1) | TOFU: first sender for a device id becomes trusted |
| `verify` / auth gateway | `device_auth.py:24-34`, `ids_auth_gateway.py:88-129` | HMAC verify + nonce replay reject | O(len) | Nonce set for replay; no timestamp freshness |

Training entry point `train_dl_ids.py`: trains on `normal_only_stream(6000)`
(`train_dl_ids.py:36-43`) and validates on a mixed `simulate_stream(4000, seed=7)`
(`:48-58`), printing per-phase flagged %. **Running it overwrites
`dl_ids_model.npz`** (`train_dl_ids.py:43`).

## 5. Evaluation material (what actually exists)

**Committed artifacts:**
- Trained model `dl_ids_model.npz` (weights + `mu/sd` + `threshold`, saved by
  `ids_common.py:174-181`). Confirmed shape **20→16→6→16→20, threshold 0.9566**.
- Legacy model + scaler `ids_model.pkl`, `scaler.pkl` (sklearn IsolationForest +
  StandardScaler, loaded `ids_dl.py:52-54`). `(INFERRED)` that these are sklearn
  objects — they load via joblib and are used with `.predict`/`.decision_function`
  and `.transform`.
- `data_dl.csv` — real run telemetry, **≈14,067 rows** at time of investigation,
  columns = `FEATURE_ORDER + [new_evidence, new_alarm, old_detected,
  attack_active]` (header written `ids_dl.py:96-99`). **Provenance is mixed**
  (accumulated across many runs incl. simulator and my own tests) → not a clean
  labeled test set.

**No** unit tests, **no** committed benchmark harness, **no** held-out labeled
hardware dataset, **no** precision/recall/ROC computation anywhere in the repo.

**Numbers used in the paper (MEASURED — read-only).** Method: load the existing
`dl_ids_model.npz`, `ids_model.pkl`, `scaler.pkl` (nothing retrained) and replay
the **exact** `ids_dl.process_reading` pipeline (same constants `ids_dl.py:62-65`)
over streams from `ids_common.simulate_stream`/`normal_only_stream`, scoring
SENTINEL and IsolationForest side-by-side. Results:

- **Benign false-alarm rate** (pure normal, `normal_only_stream(6000, seed=123)`):
  **SENTINEL 0.00 %**, **IsolationForest 0.00 %**.
- **Per-phase detection** (`simulate_stream(4000, fuzz=1, seed=7)`):
  stealth **74.5 %** (SENTINEL) vs **0.0 %** (IF); aggressive **100 %** vs
  **96.9 %**; normal-phase-within-attack-stream **94.0 %** for SENTINEL — this is
  an **evidence-carryover artifact** (evidence has not yet decayed below 50 during
  the short normal gap between back-to-back attacks), *not* a benign FP; the honest
  benign FP is the 0.00 % above.
- **Fuzz sweep** (stealth flag %, SENTINEL / IF): fuzz1 74.5/0.0, fuzz2 74.1/0.0,
  fuzz3 75.0/45.9 — the attacker must raise drift speed to 3 before IF reacts.
- **Cold-start detection latency**: **14 messages** into the stealth ramp (alarm at
  msg 23, stealth starts msg 9), while the reading is still in-range.

**Caveat (critical for the paper):** these come from the **firmware-faithful
simulator that the model family was also trained/validated on**
(`ids_common.simulate_stream`), so there is a **generator-circularity risk** — the
threshold (P99) and the test data derive from the same distribution. This is the
single biggest threat to the evaluation's external validity.

**Auth/gateway results** are *by construction* rather than statistical: HMAC
`verify` rejects any message without the secret (`device_auth.py:24-34`), the nonce
set rejects replays (`ids_auth_gateway.py:38-42, 110-118`), and IP TOFU flags a
second source for a device id (`ids_gateway.py:44-52`). A focused end-to-end run
observed: signed → forwarded; unsigned/wrong-signature/replayed → blocked
(reproducible via `run_ids_8090.py` + `ids_auth_gateway.py` + `genuine_sender.py`
+ `rogue_device.py`).

## 6. Dependencies and prior work

**Dependencies** (from imports): `numpy`, `flask`, `joblib` (+ `scikit-learn` for
the pickled IsolationForest, `(INFERRED)`), and stdlib `hmac`, `hashlib`,
`secrets`, `urllib`, `json`, `csv`, `threading`, `math`. Device side uses ESP32
`mbedtls/md.h` for HMAC (`esp32code_auth.txt:5`). Notably **no TensorFlow/PyTorch**
— the autoencoder is pure NumPy.

**Prior work referenced in the repo:** none in code comments or commits (no git).
`(INFERRED from project context, not from repo files)`: the foundational reference
is Zahoor, Abbasi, Babar & Aljohani, "Robust IoT security using isolation forest
and one class SVM algorithms," *Scientific Reports* 15:36586 (2025) — classical
per-sample IF/OCSVM on TON_IoT with a label-flip poisoning study. This project's
IsolationForest baseline is consistent with that method; the temporal DL detector,
CUSUM evidence, live hardware loop, and gateways are beyond it.

---

## 7. MISSING for a credible paper

1. **No independent test set.** Headline numbers come from the same simulator the
   model was trained on (generator circularity). Need real ESP-32 traces and/or a
   public IoT dataset (e.g., TON_IoT) as a held-out set.
2. **Thin baselines.** Only IsolationForest. No OCSVM/CSAD (the reference paper's
   methods), no LSTM/GRU temporal DL, no simple rule/threshold baseline.
3. **No standard metrics.** Only per-phase flag rate and a binary alarm — no
   precision/recall/F1/ROC-AUC, no detection-latency distribution, no FP rate on a
   realistic streaming benign trace (the 94 % artifact shows why this matters).
4. **No statistical rigor.** Single seed, no confidence intervals, no repeated
   runs, no cross-validation of the autoencoder.
5. **No ablations.** Effect of window size, trend-features vs. raw values,
   evidence/CUSUM vs. single-window alarm, threshold choice — all unmeasured.
6. **Weak adversary.** `best_settings` is random search against a *surrogate*
   (the old model), not a gradient/adaptive attack on the autoencoder itself, so
   robustness claims are limited.
7. **No systems measurements.** No latency/throughput/memory on server or ESP-32;
   no multi-device scaling test (design is single logical device, `ids_dl.py:70-76`).
8. **Gateway security unquantified.** No analysis of firmware key extraction, MITM,
   or timestamp freshness (only nonce-uniqueness replay); no FP/FN at scale.
9. **Dataset not documented/labeled.** `data_dl.csv` mixes run contexts and
   includes test rows; unusable as-is for evaluation.
