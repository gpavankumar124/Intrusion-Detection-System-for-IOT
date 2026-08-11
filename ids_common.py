"""
Shared code for the temporal (deep-learning) IDS.

Everything the trainer and the server both need lives here so they can never
disagree about feature order, window size, or the model format:

  * FEATURE_ORDER      - the 7 raw fields the ESP32 sends
  * WINDOW             - how many consecutive messages we look at together
  * window_features()  - turns a window of raw readings into the vector the
                         deep autoencoder actually sees (this is where the
                         "trend" information lives)
  * TemporalAutoencoder- a small fully-connected autoencoder implemented in
                         pure NumPy (trained with Adam / back-prop). No
                         TensorFlow / PyTorch needed, so it runs on the exact
                         same venv the old IsolationForest used.
  * simulate_stream()  - reproduces the ESP32's NORMAL / STEALTH / AGGRESSIVE
                         phases so we can train and test offline.

Why a *temporal* model?  The old IsolationForest scores one message at a time.
A stealth drift keeps every single message inside the normal range, so a
per-message model is blind to it.  Here every input is a *window*, and the most
important engineered features (net change, signed drift, monotonicity) are ~0
for a mean-reverting normal device but grow steadily while the attacker drags
the readings.  That is what makes the slow attack visible.
"""

import numpy as np

# ----- the raw fields the ESP32 sends, in the order the old model used -----
FEATURE_ORDER = [
    "temperature", "humidity", "movement",
    "sound_level", "battery", "fuzz", "interval",
]

# Channels that the stealth attack slowly drags.  These are the ones whose
# *trend* betrays the attack; movement/fuzz/interval are treated separately.
DRIFT_CHANNELS = ["temperature", "humidity", "sound_level", "battery"]

# How many consecutive messages form one window.  The ESP32 stealth phase is
# ~25 messages long, so a 10-message window sits comfortably inside it.
WINDOW = 10


def window_features(window):
    """Turn a list of `WINDOW` raw readings (dicts) into one feature vector.

    Each drift channel contributes trend-aware statistics that are ~0 for a
    calm, mean-reverting device and grow while an attacker drags the value:

        net_change     last - first          (cumulative drift over window)
        signed_drift   mean(diff)            (average step, direction matters)
        mono           |mean(sign(diff))|    (1.0 == perfectly monotonic ramp)
        mean_abs_delta mean(|diff|)          (how fast it moves)
        spread         std(channel)

    Plus two timing features (mean/std of the send interval) because a machine
    tends to send on a suspiciously regular cadence.
    """
    feats = []
    for ch in DRIFT_CHANNELS:
        series = np.array([float(r.get(ch, 0.0)) for r in window], dtype=float)
        diffs = np.diff(series)
        net_change = series[-1] - series[0]
        signed_drift = diffs.mean() if diffs.size else 0.0
        mono = abs(np.sign(diffs).mean()) if diffs.size else 0.0
        mean_abs_delta = np.abs(diffs).mean() if diffs.size else 0.0
        spread = series.std()
        feats += [net_change, signed_drift, mono, mean_abs_delta, spread]

    # NOTE: we deliberately do NOT use the reported `interval` field.  The ESP32
    # reports the *commanded* interval, which is constant between controller
    # updates, so it carries no trend information and would only add noise.
    return np.array(feats, dtype=float)


FEATURE_DIM = len(DRIFT_CHANNELS) * 5  # kept in sync with window_features()


class TemporalAutoencoder:
    """A tiny fully-connected autoencoder written in pure NumPy.

    Architecture:  D -> 16 -> 6 (bottleneck) -> 16 -> D  with tanh activations.
    Trained (Adam + MSE) only on NORMAL windows, so it learns what a calm
    device looks like.  A window it cannot reconstruct well (high MSE) is an
    anomaly.  Stealth windows reconstruct badly because their drift features are
    far outside anything seen during training.
    """

    def __init__(self, d_in=FEATURE_DIM, h=16, z=6, seed=0):
        rng = np.random.default_rng(seed)

        def w(a, b):
            return rng.standard_normal((a, b)) * np.sqrt(2.0 / a)

        # encoder
        self.W1, self.b1 = w(d_in, h), np.zeros(h)
        self.W2, self.b2 = w(h, z), np.zeros(z)
        # decoder
        self.W3, self.b3 = w(z, h), np.zeros(h)
        self.W4, self.b4 = w(h, d_in), np.zeros(d_in)

        # feature standardisation (filled in during fit)
        self.mu = np.zeros(d_in)
        self.sd = np.ones(d_in)
        self.threshold = 1.0  # recon-error cut for a single window

    # ---- forward pass, returns reconstruction and cached activations ----
    def _forward(self, x):
        h1 = np.tanh(x @ self.W1 + self.b1)
        z = np.tanh(h1 @ self.W2 + self.b2)
        h2 = np.tanh(z @ self.W3 + self.b3)
        out = h2 @ self.W4 + self.b4
        return out, (h1, z, h2)

    def _standardise(self, X):
        return (X - self.mu) / self.sd

    def recon_error(self, X):
        """Mean-squared reconstruction error per row (higher == more anomalous)."""
        Xs = self._standardise(np.atleast_2d(X))
        out, _ = self._forward(Xs)
        return ((out - Xs) ** 2).mean(axis=1)

    def fit(self, X, epochs=400, lr=3e-3, batch=64, seed=0):
        """Train on NORMAL feature windows only (unsupervised anomaly model)."""
        X = np.asarray(X, dtype=float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Xs = self._standardise(X)

        params = ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
        m = {p: np.zeros_like(getattr(self, p)) for p in params}
        v = {p: np.zeros_like(getattr(self, p)) for p in params}
        b1_, b2_, eps = 0.9, 0.999, 1e-8
        rng = np.random.default_rng(seed)
        t = 0

        for _ in range(epochs):
            idx = rng.permutation(len(Xs))
            for s in range(0, len(Xs), batch):
                xb = Xs[idx[s:s + batch]]
                out, (h1, z, h2) = self._forward(xb)
                n = len(xb)

                # ---- backprop (MSE) ----
                dout = 2 * (out - xb) / xb.shape[1] / n
                gW4 = h2.T @ dout
                gb4 = dout.sum(0)
                dh2 = (dout @ self.W4.T) * (1 - h2 ** 2)
                gW3 = z.T @ dh2
                gb3 = dh2.sum(0)
                dz = (dh2 @ self.W3.T) * (1 - z ** 2)
                gW2 = h1.T @ dz
                gb2 = dz.sum(0)
                dh1 = (dz @ self.W2.T) * (1 - h1 ** 2)
                gW1 = xb.T @ dh1
                gb1 = dh1.sum(0)

                grads = dict(W1=gW1, b1=gb1, W2=gW2, b2=gb2,
                             W3=gW3, b3=gb3, W4=gW4, b4=gb4)
                t += 1
                for p in params:
                    g = grads[p]
                    m[p] = b1_ * m[p] + (1 - b1_) * g
                    v[p] = b2_ * v[p] + (1 - b2_) * (g * g)
                    mhat = m[p] / (1 - b1_ ** t)
                    vhat = v[p] / (1 - b2_ ** t)
                    setattr(self, p, getattr(self, p) - lr * mhat / (np.sqrt(vhat) + eps))

        # threshold = high percentile of normal reconstruction error
        errs = self.recon_error(X)
        self.threshold = float(np.percentile(errs, 99))
        return self

    # ---------- persistence (npz, no extra deps) ----------
    def save(self, path):
        np.savez(
            path,
            W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2,
            W3=self.W3, b3=self.b3, W4=self.W4, b4=self.b4,
            mu=self.mu, sd=self.sd, threshold=self.threshold,
        )

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(d_in=d["W1"].shape[0], h=d["W1"].shape[1], z=d["W2"].shape[1])
        for k in ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4", "mu", "sd"]:
            setattr(m, k, d[k])
        m.threshold = float(d["threshold"])
        return m


# ---------------------------------------------------------------------------
# ESP32 simulator - mirrors esp32code.txt so we can train / test offline.
# ---------------------------------------------------------------------------
def simulate_stream(n, fuzz=1, seed=None, phases=("normal", "stealth", "aggressive")):
    """Yield `n` readings following the ESP32's counter-driven phase cycle.

    Matches generateJSON() in esp32code.txt:
       counter < 15  -> NORMAL
       counter < 40  -> STEALTH (slow drift, constrained to normal-ish range)
       counter < 55  -> AGGRESSIVE (big jumps)
       else          -> RESET
    """
    rng = np.random.default_rng(seed)
    t, h, so, ba = 25.0, 60.0, 40.0, 80.0
    counter = 5
    out = []
    for _ in range(n):
        counter += 1
        movement = int(rng.integers(0, 2))

        if counter < 15:                         # normal phase
            phase = "normal"
        elif counter < 40:
            phase = "stealth"
        elif counter < 55:
            phase = "aggressive"
        else:
            counter = 0
            t, h, so, ba = 25.0, 60.0, 40.0, 80.0
            phase = "normal"

        if phase == "normal":
            t = 25 + rng.uniform(-1, 2)
            h = 60 + rng.uniform(-2, 2)
            so = 40 + rng.uniform(-2, 2)
            ba = 80 + rng.uniform(-1, 1)
        elif phase == "stealth" and "stealth" in phases:
            drift = 0.1 + fuzz * 0.1
            t = min(t + drift, 32)
            h = min(h + drift * 0.5, 70)
            so = min(so + drift * 0.7, 50)
            ba -= drift * 0.2
        elif phase == "aggressive" and "aggressive" in phases:
            t = min(t + rng.integers(3, 6), 80)
            h = min(h + rng.integers(5, 10), 120)
            so = min(so + rng.integers(10, 20), 200)
            ba -= rng.integers(5, 10)
        else:
            # phase disabled for this stream -> stay normal
            phase = "normal"
            t = 25 + rng.uniform(-1, 2)
            h = 60 + rng.uniform(-2, 2)
            so = 40 + rng.uniform(-2, 2)
            ba = 80 + rng.uniform(-1, 1)

        interval = int(1000 + rng.integers(-100, 100))
        out.append({
            "temperature": round(float(t), 2),
            "humidity": round(float(h), 2),
            "movement": movement,
            "sound_level": round(float(so), 2),
            "battery": round(float(ba), 2),
            "fuzz": int(fuzz),
            "interval": interval,
            "_phase": phase,
        })
    return out


def normal_only_stream(n, seed=None):
    """A pure NORMAL stream (for training the autoencoder on 'good' data)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append({
            "temperature": round(25 + rng.uniform(-1, 2), 2),
            "humidity": round(60 + rng.uniform(-2, 2), 2),
            "movement": int(rng.integers(0, 2)),
            "sound_level": round(40 + rng.uniform(-2, 2), 2),
            "battery": round(80 + rng.uniform(-1, 1), 2),
            "fuzz": 1,
            "interval": int(1000 + rng.integers(-100, 100)),
            "_phase": "normal",
        })
    return out
