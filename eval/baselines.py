"""
eval/baselines.py - detectors compared in E1, behind one interface.

Models
------
  SENTINEL  : the repo's temporal autoencoder (ids_common.TemporalAutoencoder)
              over the 20-dim trend features (ids_common.window_features).  Reused
              verbatim - detection behaviour is unchanged.
  IsoForest : sklearn IsolationForest over the SAME 20-dim window features.
  OCSVM     : sklearn OneClassSVM over the SAME 20-dim window features (scaled).
  GruAE     : a GRU autoencoder (pure NumPy; PyTorch path used if torch present)
              over the raw windowed channel sequence (W x C) - a recurrent model
              consumes a sequence by design; threshold calibration is identical.

Fair-comparison protocol (identical for every model)
----------------------------------------------------
1. Each model is FIT on benign-train windows only.
2. Each model produces a per-window anomaly SCORE (higher = more anomalous).
3. A single decision threshold tau is calibrated on a disjoint benign-CALIBRATION
   split as the (1 - target_fp) quantile of that model's benign scores, so every
   model is compared at the same benign false-positive budget (metrics.py).
4. Detection latency uses one common rule for all models: first window at/after
   onset whose score exceeds tau for `persist` consecutive windows.
"""
import os
import sys

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ids_common import window_features, TemporalAutoencoder, DRIFT_CHANNELS, WINDOW  # noqa: E402
from datasets import windows, window_sequence  # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def build_matrices(readings):
    """Return (end_indices, feats[n,20], seqs[n,W,C]) for every full window."""
    ends, feats, seqs = [], [], []
    for end, w in windows(readings, WINDOW):
        ends.append(end)
        feats.append(window_features(w))
        seqs.append(window_sequence(w))
    return ends, np.asarray(feats, dtype=float), np.asarray(seqs, dtype=float)


# --------------------------------------------------------------------------- #
class Detector:
    name = "base"

    def fit(self, feats, seqs):
        raise NotImplementedError

    def score(self, feats, seqs):
        raise NotImplementedError


class SentinelAE(Detector):
    name = "SENTINEL"

    def __init__(self, seed=0, epochs=400):
        self.seed = seed
        self.epochs = epochs

    def fit(self, feats, seqs):
        self.ae = TemporalAutoencoder(seed=self.seed)
        self.ae.fit(feats, epochs=self.epochs, lr=3e-3, batch=64, seed=self.seed)
        return self

    def score(self, feats, seqs):
        return self.ae.recon_error(feats)


class IsoForest(Detector):
    name = "IsolationForest"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, feats, seqs):
        self.m = IsolationForest(n_estimators=200, random_state=self.seed,
                                 contamination="auto").fit(feats)
        return self

    def score(self, feats, seqs):
        return -self.m.decision_function(feats)   # higher = more anomalous


class OCSVM(Detector):
    name = "OneClassSVM"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, feats, seqs):
        self.sc = StandardScaler().fit(feats)
        self.m = OneClassSVM(nu=0.05, gamma="scale").fit(self.sc.transform(feats))
        return self

    def score(self, feats, seqs):
        return -self.m.decision_function(self.sc.transform(feats))


# --------------------------------------------------------------------------- #
# GRU autoencoder (pure NumPy: recurrent encoder + linear decoder, Adam + BPTT)
# --------------------------------------------------------------------------- #
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class GruAE(Detector):
    name = "GRU-AE"

    def __init__(self, seed=0, hidden=8, epochs=150, lr=1e-2, batch=64):
        self.seed = seed
        self.H = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch = batch
        self.C = len(DRIFT_CHANNELS)
        self.T = WINDOW

    def _init_params(self):
        rng = np.random.default_rng(self.seed)
        H, C, T = self.H, self.C, self.T

        def w(a, b):
            return rng.standard_normal((a, b)) * np.sqrt(1.0 / a)

        self.P = {
            "Wz": w(C, H), "Wr": w(C, H), "Wn": w(C, H),
            "Uz": w(H, H), "Ur": w(H, H), "Un": w(H, H),
            "bz": np.zeros(H), "br": np.zeros(H), "bn": np.zeros(H),
            "Wd": w(H, T * C), "bd": np.zeros(T * C),
        }

    def _forward(self, X):
        """X: (B,T,C) standardized. Returns recon (B,T,C), loss, cache."""
        P = self.P
        B, T, C = X.shape
        h = np.zeros((B, self.H))
        cache = []
        for t in range(T):
            xt = X[:, t, :]
            zt = _sigmoid(xt @ P["Wz"] + h @ P["Uz"] + P["bz"])
            rt = _sigmoid(xt @ P["Wr"] + h @ P["Ur"] + P["br"])
            rh = rt * h
            nt = np.tanh(xt @ P["Wn"] + rh @ P["Un"] + P["bn"])
            h_new = (1 - zt) * nt + zt * h
            cache.append((xt, h, zt, rt, rh, nt))
            h = h_new
        recon_flat = h @ P["Wd"] + P["bd"]
        recon = recon_flat.reshape(B, T, C)
        loss = float(np.mean((recon - X) ** 2))
        return recon, loss, (cache, h, recon_flat)

    def _backward(self, X, recon, state):
        P = self.P
        cache, hT, recon_flat = state
        B, T, C = X.shape
        N = B * T * C
        g = {k: np.zeros_like(v) for k, v in P.items()}
        drecon_flat = (2.0 * (recon - X) / N).reshape(B, T * C)
        g["Wd"] = hT.T @ drecon_flat
        g["bd"] = drecon_flat.sum(0)
        dh = drecon_flat @ P["Wd"].T
        for t in reversed(range(T)):
            xt, h_prev, zt, rt, rh, nt = cache[t]
            dzt = dh * (h_prev - nt)
            dnt = dh * (1 - zt)
            dh_prev = dh * zt
            dan = dnt * (1 - nt ** 2)
            g["Wn"] += xt.T @ dan
            g["bn"] += dan.sum(0)
            g["Un"] += rh.T @ dan
            drh = dan @ P["Un"].T
            drt = drh * h_prev
            dh_prev += drh * rt
            daz = dzt * zt * (1 - zt)
            g["Wz"] += xt.T @ daz
            g["bz"] += daz.sum(0)
            g["Uz"] += h_prev.T @ daz
            dh_prev += daz @ P["Uz"].T
            dar = drt * rt * (1 - rt)
            g["Wr"] += xt.T @ dar
            g["br"] += dar.sum(0)
            g["Ur"] += h_prev.T @ dar
            dh_prev += dar @ P["Ur"].T
            dh = dh_prev
        return g

    def grad_check(self, seed=1):
        """Numerical vs analytic gradient check (returns max relative error)."""
        rng = np.random.default_rng(seed)
        self._init_params()
        X = rng.standard_normal((4, self.T, self.C))
        recon, loss0, state = self._forward(X)
        g = self._backward(X, recon, state)
        eps, worst = 1e-5, 0.0
        for name in ("Wz", "Un", "Wd", "bn"):
            P = self.P[name]
            idx = tuple(rng.integers(0, s) for s in P.shape)
            orig = P[idx]
            P[idx] = orig + eps; lp = self._forward(X)[1]
            P[idx] = orig - eps; lm = self._forward(X)[1]
            P[idx] = orig
            num = (lp - lm) / (2 * eps)
            rel = abs(num - g[name][idx]) / (abs(num) + abs(g[name][idx]) + 1e-12)
            worst = max(worst, rel)
        return worst

    def fit(self, feats, seqs):
        self._init_params()
        self.mu = seqs.reshape(-1, self.C).mean(0)
        self.sd = seqs.reshape(-1, self.C).std(0) + 1e-8
        X = (seqs - self.mu) / self.sd
        params = list(self.P.keys())
        m = {k: np.zeros_like(self.P[k]) for k in params}
        v = {k: np.zeros_like(self.P[k]) for k in params}
        b1, b2, eps = 0.9, 0.999, 1e-8
        rng = np.random.default_rng(self.seed)
        step = 0
        for _ in range(self.epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), self.batch):
                xb = X[idx[s:s + self.batch]]
                recon, _, state = self._forward(xb)
                g = self._backward(xb, recon, state)
                step += 1
                for k in params:
                    m[k] = b1 * m[k] + (1 - b1) * g[k]
                    v[k] = b2 * v[k] + (1 - b2) * (g[k] ** 2)
                    mh = m[k] / (1 - b1 ** step)
                    vh = v[k] / (1 - b2 ** step)
                    self.P[k] -= self.lr * mh / (np.sqrt(vh) + eps)
        return self

    def score(self, feats, seqs):
        X = (seqs - self.mu) / self.sd
        recon, _, _ = self._forward(X)
        return ((recon - X) ** 2).reshape(len(X), -1).mean(axis=1)


def make_models(seed, epochs_ae=400, epochs_gru=150):
    return [SentinelAE(seed=seed, epochs=epochs_ae),
            IsoForest(seed=seed),
            OCSVM(seed=seed),
            GruAE(seed=seed, epochs=epochs_gru)]
