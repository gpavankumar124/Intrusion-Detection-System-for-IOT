"""
ai_controller_ml.py - adaptive adversary ("attacker AI") for the live demo.

Runs in its OWN terminal, separately from ids_dl.py.  Each round it:

  1. Uses a surrogate anomaly model (the old IsolationForest in ids_model.pkl)
     to guess which (fuzz, interval) settings look most "normal" - i.e. the
     stealthiest combination it can find.
  2. Pushes those settings to the LIVE ESP32 via its /command endpoint, so the
     real device actually changes how fast it drifts and how often it reports.
  3. Asks the LIVE IDS (ids_dl.py) whether it got caught and whether an attack
     is actually in progress, and tracks a running "stealth success rate".

The point of the demo: this adversary can fool a per-message detector, but the
temporal DL-IDS (ids_dl.py) still catches the slow drift - so the stealth
success rate against it stays low.

Uses only the standard library (urllib), so it runs in the same venv as
ids_dl.py with nothing extra to install.

Run:  python ai_controller_ml.py       (Ctrl+C to stop)
"""

import json
import time
import random
import warnings
import urllib.error
import urllib.parse
import urllib.request

import joblib

# The surrogate scaler was fitted with column names; we feed it plain lists, so
# sklearn warns harmlessly every call. Silence it to keep the demo terminal clean.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# --------------------------------------------------------------------------- #
# Network - edit these two if your IPs change
# --------------------------------------------------------------------------- #
ESP32_IP  = "172.20.10.4"      # the ESP32 running esp32code.txt
LAPTOP_IP = "172.20.10.3"      # this laptop, running ids_dl.py

ESP32_CMD  = f"http://{ESP32_IP}/command"
IDS_STATE  = f"http://{LAPTOP_IP}:8080/state"
IDS_FEEDBK = f"http://{LAPTOP_IP}:8080/feedback"

# --------------------------------------------------------------------------- #
# Tuning
# --------------------------------------------------------------------------- #
CANDIDATES = 8        # random (fuzz, interval) combos evaluated per round
SETTLE     = 2.5      # seconds to let the new settings take effect
ROUND_GAP  = 1.5      # pause before the next round

model  = joblib.load("ids_model.pkl")
scaler = joblib.load("scaler.pkl")


def _http_get(url, params=None, timeout=3):
    """Tiny stdlib GET helper. Returns the body text, or raises on failure."""
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode()


def simulate_features(fuzz, interval):
    """A plausible reading for the given settings, as the surrogate sees it."""
    return [
        25 + random.uniform(-2, 4),
        60 + random.uniform(-3, 4),
        random.randint(0, 1),
        40 + random.uniform(-3, 6),
        80 + random.uniform(-2, 3),
        fuzz,
        interval,
    ]


def best_settings():
    """Pick the (fuzz, interval) the surrogate rates as most normal-looking."""
    candidates = []
    for _ in range(CANDIDATES):
        f = random.randint(1, 3)
        iv = random.randint(400, 1200)
        X = scaler.transform([simulate_features(f, iv)])
        score = float(model.decision_function(X)[0])   # higher == more normal
        candidates.append((f, iv, score))
    return max(candidates, key=lambda c: c[2])


def send_command(fuzz, interval):
    """Push new settings to the live ESP32.  Returns True on success."""
    try:
        _http_get(ESP32_CMD, params={"fuzz": fuzz, "interval": interval})
        return True
    except (urllib.error.URLError, OSError):
        return False


def read_ids():
    """Return (detected, attacking) from the live IDS.

    detected  - 1 if the IDS is raising the alarm right now, else 0
    attacking - True if the device is in an attack phase (stealth/aggressive)
    """
    try:
        s = json.loads(_http_get(IDS_STATE))
        return int(s.get("detected", 0)), bool(s.get("attack_active", False))
    except (urllib.error.URLError, OSError, ValueError):
        # fall back to the plain feedback flag; assume an attack is in progress
        try:
            return int(_http_get(IDS_FEEDBK).strip()), True
        except (urllib.error.URLError, OSError, ValueError):
            return 1, True     # can't tell -> assume caught, don't inflate score


def main():
    print("[*] Adaptive adversary started")
    print(f"    ESP32 command -> {ESP32_CMD}")
    print(f"    live IDS       -> {IDS_STATE}")
    print("    Ctrl+C to stop.\n")

    evaded = total = 0
    warned = False
    i = 0
    try:
        while True:
            fuzz, interval, score = best_settings()

            if not send_command(fuzz, interval) and not warned:
                print(f"[!] Can't reach the ESP32 at {ESP32_CMD} - "
                      f"is it powered on and joined to Vishal_Kr?")
                warned = True

            time.sleep(SETTLE)
            detected, attacking = read_ids()

            if attacking:
                total += 1
                if detected == 0:
                    evaded += 1
                rate = evaded / total * 100.0
                verdict = "SLIPPED THROUGH" if detected == 0 else "DETECTED"
                print(f"[{i:3d}] fuzz={fuzz} interval={interval:4d} "
                      f"score={score:+.4f} | ATTACK -> {verdict:15s} "
                      f"| stealth success {rate:5.1f}%  ({evaded}/{total})")
            else:
                print(f"[{i:3d}] fuzz={fuzz} interval={interval:4d} "
                      f"score={score:+.4f} | device normal (no attack in progress)")

            i += 1
            time.sleep(ROUND_GAP)
    except KeyboardInterrupt:
        pass

    print("\n=== RESULT ===")
    if total:
        print(f"Stealth success rate vs the live IDS: {evaded / total * 100:.2f}%  "
              f"({evaded}/{total} attack rounds evaded)")
    else:
        print("No attack rounds were scored (device stayed in the normal phase).")


if __name__ == "__main__":
    main()
