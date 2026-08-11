"""
Train the temporal (deep-learning) IDS.

We train the autoencoder on NORMAL device behaviour ONLY - it never sees an
attack.  Anything it cannot reconstruct at test time is, by definition, not
normal.  We then sanity-check that:

    * NORMAL      windows  -> low  reconstruction error  (few false alarms)
    * STEALTH     windows  -> high reconstruction error  (this is the win)
    * AGGRESSIVE  windows  -> high reconstruction error  (already easy)

Artifacts written:
    dl_ids_model.npz   - the trained autoencoder + feature scaler + threshold
"""

import numpy as np
from ids_common import (
    WINDOW, window_features, TemporalAutoencoder,
    simulate_stream, normal_only_stream,
)


def windows_from(readings):
    """Slice a reading stream into overlapping WINDOW-length feature vectors,
    tagged with the phase of the last message in the window."""
    X, phase = [], []
    for i in range(len(readings) - WINDOW + 1):
        win = readings[i:i + WINDOW]
        X.append(window_features(win))
        phase.append(win[-1]["_phase"])
    return np.array(X), np.array(phase)


def main():
    print("[*] Building NORMAL training data (autoencoder sees no attacks)...")
    train_readings = normal_only_stream(6000, seed=1)
    Xtrain, _ = windows_from(train_readings)
    print(f"    {len(Xtrain)} normal windows, {Xtrain.shape[1]} features each")

    print("[*] Training temporal autoencoder (pure NumPy, Adam)...")
    ae = TemporalAutoencoder(seed=0)
    ae.fit(Xtrain, epochs=400, lr=3e-3, batch=64)
    ae.save("dl_ids_model.npz")
    print(f"    done. single-window threshold = {ae.threshold:.4f}")

    # ---- validation on a mixed stream that cycles through all phases ----
    print("\n[*] Validation on a mixed NORMAL/STEALTH/AGGRESSIVE stream:")
    test_readings = simulate_stream(4000, fuzz=1, seed=7)
    Xtest, phase = windows_from(test_readings)
    errs = ae.recon_error(Xtest)

    for name in ("normal", "stealth", "aggressive"):
        mask = phase == name
        if not mask.any():
            continue
        flagged = (errs[mask] > ae.threshold).mean() * 100
        print(f"    {name:11s}: mean recon-error={errs[mask].mean():8.3f}  "
              f"flagged={flagged:5.1f}%")

    print("\n[*] Reminder - the OLD IsolationForest on the same phases:")
    print("    normal 0% | stealth 0% (MISSED) | aggressive ~99%")
    print("[*] The new model should now flag STEALTH well above 0%.")


if __name__ == "__main__":
    main()
