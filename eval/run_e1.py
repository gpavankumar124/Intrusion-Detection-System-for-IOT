"""
eval/run_e1.py - E1 experiment runner (train/test-separated, multi-seed).

Removes the generator-circularity threat: models are trained ONLY on benign data
from a source other than simulate_stream, and evaluated on a DISJOINT test stream
with injected, labelled stealth drift.  Every model is compared at the same benign
FP budget (metrics.calibrate_threshold).

Runs every model x drift-rate over >=5 seeds x >=30 attack onsets, emits 95%
bootstrap CIs, and writes results/e1_results.json + LaTeX tables to results/tables/.
Deterministic given the seed list (logged into the output).

Usage:
  python eval/run_e1.py --source esp32
  python eval/run_e1.py --source public --dataset ton_iot \
       --channels 'temperature=Temp,humidity=Hum,sound_level=Snd,battery=Batt' \
       --label-col label --benign-value 0
  python eval/run_e1.py --selftest      # synthetic AR(1) benign; NOT valid results
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import datasets as D            # noqa: E402
import metrics as M            # noqa: E402
from baselines import build_matrices, make_models, GruAE  # noqa: E402

RESULTS = os.path.join(HERE, "results")
TABLES = os.path.join(RESULTS, "tables")


def _parse_channels(s):
    if not s:
        return None
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[k.strip()] = v.strip()
    return out


def load_benign(args):
    if args.selftest:
        n = 4000
        print("[E1] SELF-TEST: synthetic AR(1) benign (NOT valid scientific data)")
        return D.synth_benign_ar1(n, seed=0), "selftest-ar1"
    if args.source == "esp32":
        return D.load_esp32_csv(args.esp32_dir), "esp32_csv"
    if args.source == "public":
        return (D.load_public(args.dataset, _parse_channels(args.channels),
                              args.label_col, args.benign_value), f"public:{args.dataset}")
    sys.exit(f"[E1] unknown --source {args.source}")


def scenarios(test_readings, onsets, drift_rates):
    """Pre-build injected test streams (independent of model seed)."""
    scn = []
    for onset in onsets:
        for dr in drift_rates:
            r2, labels, _ = D.inject_stealth(test_readings, onset, drift_rate=dr)
            ends, feats, seqs = build_matrices(r2)
            scn.append({"onset": onset, "drift": dr, "labels": labels,
                        "ends": ends, "feats": feats, "seqs": seqs, "n": len(r2)})
    return scn


def aligned_scores(ends, scores, n):
    a = np.full(n, np.nan)
    for i, e in enumerate(ends):
        a[e] = scores[i]
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="esp32", choices=["esp32", "public"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--esp32-dir", default=None)
    ap.add_argument("--dataset", default="ton_iot")
    ap.add_argument("--channels", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--benign-value", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--onsets", type=int, default=30)
    ap.add_argument("--drift-rates", default="0.1,0.2,0.4")
    ap.add_argument("--fp-targets", default="0.01,0.001")
    ap.add_argument("--persist", type=int, default=3)
    ap.add_argument("--epochs-ae", type=int, default=400)
    ap.add_argument("--epochs-gru", type=int, default=150)
    args = ap.parse_args()

    # self-test uses small, fast settings
    if args.selftest:
        args.seeds = min(args.seeds, 2)
        args.onsets = min(args.onsets, 8)
        args.epochs_ae, args.epochs_gru = 40, 30

    drift_rates = [float(x) for x in args.drift_rates.split(",")]
    fp_targets = [float(x) for x in args.fp_targets.split(",")]
    seeds = [1000 + i for i in range(args.seeds)]

    benign, source_name = load_benign(args)
    split = D.split_disjoint(benign, train_frac=0.5, calib_frac=0.2)
    print(f"[E1] split (disjoint, asserted): {split['ranges']}")

    # matrices that do NOT depend on model seed (built once)
    _, tr_feats, tr_seqs = build_matrices(split["train"])
    _, ca_feats, ca_seqs = build_matrices(split["calib"])
    te_ends, te_feats, te_seqs = build_matrices(split["test"])          # benign-only test (for FP)

    # choose >=onsets evenly spaced onsets inside the test region
    n_test = len(split["test"])
    lo, hi = D.WINDOW + 20, n_test - 60
    if hi <= lo:
        sys.exit(f"[E1] test region too short ({n_test}) for latency onsets; provide more benign data.")
    onsets = sorted(set(np.linspace(lo, hi, args.onsets).astype(int).tolist()))
    print(f"[E1] {len(onsets)} onsets in test region [{lo},{hi}]; drift rates {drift_rates}")
    scn = scenarios(split["test"], onsets, drift_rates)

    # GRU gradient check (correctness of hand-written BPTT)
    gc = GruAE(seed=0, epochs=1).grad_check()
    print(f"[E1] GRU-AE gradient check max-rel-err = {gc:.2e} "
          f"({'OK' if gc < 1e-3 else 'WARN: BPTT may be wrong'})")

    model_names = [m.name for m in make_models(0)]
    # collectors: raw per-(seed,onset,drift) samples
    raw = {mn: {"auc": [], "benign_fp": {fp: [] for fp in fp_targets},
                "by_drift": {dr: {"auc": [], "lat": {fp: [] for fp in fp_targets},
                                  **{f"f1@{fp}": [] for fp in fp_targets},
                                  **{f"recall@{fp}": [] for fp in fp_targets}}
                             for dr in drift_rates}} for mn in model_names}

    t0 = time.time()
    for seed in seeds:
        print(f"[E1] seed {seed}: fitting models on benign train ({len(tr_feats)} windows)...")
        models = make_models(seed, epochs_ae=args.epochs_ae, epochs_gru=args.epochs_gru)
        for m in models:
            m.fit(tr_feats, tr_seqs)
            calib_scores = m.score(ca_feats, ca_seqs)
            taus = {fp: M.calibrate_threshold(calib_scores, fp) for fp in fp_targets}
            # realised benign FP on the clean benign test stream
            te_scores = m.score(te_feats, te_seqs)
            for fp in fp_targets:
                raw[m.name]["benign_fp"][fp].append(M.benign_fp_rate(te_scores, taus[fp]))
            # attack scenarios
            for s in scn:
                sc = m.score(s["feats"], s["seqs"])
                smsg = aligned_scores(s["ends"], sc, s["n"])
                auc = M.roc_auc(smsg, s["labels"])
                raw[m.name]["auc"].append(auc)
                bd = raw[m.name]["by_drift"][s["drift"]]
                bd["auc"].append(auc)
                for fp in fp_targets:
                    p, r, f = M.prf_at(smsg, s["labels"], taus[fp])
                    bd[f"f1@{fp}"].append(f)
                    bd[f"recall@{fp}"].append(r)
                    bd["lat"][fp].append(M.detection_latency(smsg, s["onset"], taus[fp], args.persist))
    print(f"[E1] done fitting/scoring in {time.time()-t0:.1f}s")

    # aggregate
    out = {"config": {"source": source_name, "selftest": args.selftest,
                      "seeds": seeds, "n_onsets": len(onsets), "onsets": onsets,
                      "drift_rates": drift_rates, "fp_targets": fp_targets,
                      "persist": args.persist, "epochs_ae": args.epochs_ae,
                      "epochs_gru": args.epochs_gru, "split_ranges": split["ranges"],
                      "n_benign": len(benign), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "gru_gradcheck_max_rel_err": gc},
           "per_model": {}}
    for mn in model_names:
        r = raw[mn]
        entry = {"auc": M.ci95_bootstrap(r["auc"]),
                 "benign_fp": {f"{fp}": M.ci95_bootstrap(r["benign_fp"][fp]) for fp in fp_targets},
                 "by_drift": {}}
        for dr in drift_rates:
            bd = r["by_drift"][dr]
            entry["by_drift"][f"{dr}"] = {
                "auc": M.ci95_bootstrap(bd["auc"]),
                **{f"f1@{fp}": M.ci95_bootstrap(bd[f"f1@{fp}"]) for fp in fp_targets},
                **{f"recall@{fp}": M.ci95_bootstrap(bd[f"recall@{fp}"]) for fp in fp_targets},
                **{f"latency@{fp}": M.median_iqr(bd["lat"][fp]) for fp in fp_targets},
                **{f"detect_rate@{fp}":
                   float(np.mean([x is not None for x in bd["lat"][fp]])) for fp in fp_targets},
            }
        out["per_model"][mn] = entry

    os.makedirs(TABLES, exist_ok=True)
    suffix = ".SELFTEST" if args.selftest else ""
    jpath = os.path.join(RESULTS, f"e1_results{suffix}.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    write_tables(out, model_names, drift_rates, fp_targets, suffix)

    print(f"\n[E1] wrote {jpath}")
    print(f"[E1] wrote LaTeX tables to {TABLES}/e1_*{suffix}.tex")
    if args.selftest:
        print("[E1] *** SELF-TEST ONLY: synthetic benign data - NOT valid results. ***")
    _print_summary(out, model_names, fp_targets)


def _ci(c):
    if c.get("mean") is None:
        return "--"
    return f"{c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]"


def _mi(c):
    if c.get("median") is None:
        return "--"
    return f"{c['median']:.0f} [{c['q25']:.0f}, {c['q75']:.0f}]"


def write_tables(out, model_names, drift_rates, fp_targets, suffix):
    pm = out["per_model"]
    # Table 1: AUC + F1 @1% + benign FP
    fp1 = fp_targets[0]
    lines = [r"\begin{table}[t]\centering",
             r"\caption{E1: detection quality (95\% bootstrap CI). "
             + ("SELF-TEST---not valid results." if suffix else "") + r"}",
             r"\label{tab:e1quality}",
             r"\begin{tabular}{lccc}", r"\toprule",
             r"Model & ROC-AUC & F1 @%g\%% FP & Benign FP @%g\%% \\" % (fp1 * 100, fp1 * 100),
             r"\midrule"]
    for mn in model_names:
        e = pm[mn]
        # F1@fp1 averaged across drift rates
        f1s = [pm[mn]["by_drift"][f"{dr}"][f"f1@{fp1}"]["mean"] for dr in drift_rates
               if pm[mn]["by_drift"][f"{dr}"][f"f1@{fp1}"]["mean"] is not None]
        f1txt = f"{np.mean(f1s):.3f}" if f1s else "--"
        lines.append(f"{mn} & {_ci(e['auc'])} & {f1txt} & {_ci(e['benign_fp'][str(fp1)])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TABLES, f"e1_quality{suffix}.tex"), "w").write("\n".join(lines))

    # Table 2: detection latency (median [IQR] messages) by model x drift @fp1
    lines = [r"\begin{table}[t]\centering",
             r"\caption{E1: detection latency (messages, median [IQR]) @%g\%% FP. "
             % (fp1 * 100) + ("SELF-TEST." if suffix else "") + r"}",
             r"\label{tab:e1latency}",
             r"\begin{tabular}{l" + "c" * len(drift_rates) + r"}", r"\toprule",
             "Model & " + " & ".join(f"drift={dr}" for dr in drift_rates) + r" \\", r"\midrule"]
    for mn in model_names:
        cells = [_mi(pm[mn]["by_drift"][f"{dr}"][f"latency@{fp1}"]) for dr in drift_rates]
        lines.append(f"{mn} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TABLES, f"e1_latency{suffix}.tex"), "w").write("\n".join(lines))


def _print_summary(out, model_names, fp_targets):
    fp1 = fp_targets[0]
    print("\n=== E1 summary (ROC-AUC | benign FP@%.1f%% | F1@%.1f%% avg over drift) ===" %
          (fp1 * 100, fp1 * 100))
    for mn in model_names:
        e = out["per_model"][mn]
        f1s = [e["by_drift"][k][f"f1@{fp1}"]["mean"] for k in e["by_drift"]
               if e["by_drift"][k][f"f1@{fp1}"]["mean"] is not None]
        f1 = np.mean(f1s) if f1s else float("nan")
        print(f"  {mn:16s} AUC={_ci(e['auc']):>22s}  benignFP={_ci(e['benign_fp'][str(fp1)]):>22s}  F1={f1:.3f}")


if __name__ == "__main__":
    main()
