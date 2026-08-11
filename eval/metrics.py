"""
eval/metrics.py - fair, calibrated metrics for E1.

All models are compared at the SAME benign false-positive budget: the decision
threshold tau is the (1 - target_fp) quantile of a model's scores on a disjoint
benign-calibration split (calibrate_threshold).  We report at target_fp = 1% and
0.1%.  Reported quantities: ROC-AUC (threshold-free), precision/recall/F1 at tau,
realised benign FP on a benign-only stream, and detection latency (messages from
attack onset to first *sustained* alarm) as median + IQR with 95% bootstrap CIs.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support


def calibrate_threshold(benign_scores, target_fp):
    """tau such that P(score > tau | benign) ~= target_fp on the calibration set."""
    s = np.asarray(benign_scores, dtype=float)
    s = s[~np.isnan(s)]
    return float(np.quantile(s, 1.0 - target_fp))


def roc_auc(scores, labels):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    mask = ~np.isnan(s)
    s, y = s[mask], y[mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def prf_at(scores, labels, tau):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    mask = ~np.isnan(s)
    s, y = s[mask], y[mask]
    pred = (s > tau).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary",
                                                 zero_division=0)
    return float(p), float(r), float(f)


def benign_fp_rate(benign_scores, tau):
    s = np.asarray(benign_scores, dtype=float)
    s = s[~np.isnan(s)]
    return float(np.mean(s > tau)) if len(s) else float("nan")


def detection_latency(scores_msg, onset, tau, persist=3):
    """First sustained alarm at/after onset. scores_msg is aligned to message index
    (NaN for warm-up windows). Returns latency in messages, or None if never."""
    run = 0
    for end in range(onset, len(scores_msg)):
        s = scores_msg[end]
        if np.isnan(s):
            run = 0
            continue
        run = run + 1 if s > tau else 0
        if run >= persist:
            return (end - persist + 1) - onset   # first message of the sustained run
    return None


def median_iqr(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return {"median": None, "q25": None, "q75": None, "n": 0}
    return {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "n": int(len(v))}


def ci95_bootstrap(samples, nboot=2000, seed=0):
    """Mean and 95% bootstrap CI for a list of numeric samples."""
    v = np.asarray([x for x in samples if x is not None and not (isinstance(x, float) and np.isnan(x))],
                   dtype=float)
    if len(v) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(nboot)]
    return {"mean": float(v.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "n": int(len(v))}
