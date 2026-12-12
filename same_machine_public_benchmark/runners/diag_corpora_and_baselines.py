#!/usr/bin/env python3
"""
Read-Only Diagnostic:
  1. Measures train vs. cal vs. test feature-distribution shift across SKAB, BATADAL, and HAI 23.05.
  2. Benchmarks USAD, GDN, TranAD, AnomalyTransformer, and Sentinel on SKAB & BATADAL
     to separate corpus-split artifacts from true detector behavior before finalizing Stage 1.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.corpus_loaders import load_hai_23_05, load_batadal, load_skab, make_causal_windows
from common.strict_metrics import evaluate_all_metrics
from models.sota_baselines import SOTABaselineRunner
from models.sentinel_unified_detector import SentinelUnifiedDetector


def inspect_shift(c):
    tr_m, cal_m, te_m = np.mean(c.X_train, axis=0), np.mean(c.X_cal, axis=0), np.mean(c.X_test, axis=0)
    te_ben_m = np.mean(c.X_test[c.y_test == 0], axis=0)
    te_att_m = np.mean(c.X_test[c.y_test == 1], axis=0) if np.any(c.y_test == 1) else te_ben_m
    print(f"  [SHIFT] {c.name:18s} | max|cal_mu|={np.max(np.abs(cal_m)):.2f} "
          f"| max|test_ben_mu|={np.max(np.abs(te_ben_m)):.2f} "
          f"| mean|att-ben|={np.mean(np.abs(te_att_m - te_ben_m)):.3f} "
          f"| max|att-ben|={np.max(np.abs(te_att_m - te_ben_m)):.3f}")


def run_quick_suite(c, epochs: int = 12):
    print(f"\n--- Quick Baseline Diagnostic on {c.name} (ch={c.X_train.shape[1]}) ---")
    Xtr, _ = make_causal_windows(c.X_train, None, seq_len=16)
    Xcal, _ = make_causal_windows(c.X_cal, None, seq_len=16)
    Xte, yte = make_causal_windows(c.X_test, c.y_test, seq_len=16)

    for bname in ("USAD", "GDN", "TranAD", "AnomalyTransformer"):
        runner = SOTABaselineRunner(bname, seq_len=16, n_ch=Xtr.shape[2], seed=42).fit(Xtr, Xcal, epochs=epochs)
        yp, sc = runner.predict(Xte)
        m = evaluate_all_metrics(yte, yp, sc, dt_sec=c.dt_sec)
        print(f"  {bname:19s} | ptF1={m['point_f1']:.4f} | evF1={m['event_f1']:.4f} | rngF1={m['range_f1_tatbul']:.4f} | "
              f"PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FA/d={m['false_alarms_per_day']:6.2f} | PA-F1={m['legacy_pa_f1_ref']:.4f}")

    det = SentinelUnifiedDetector(seq_len=16, n_ch=Xtr.shape[2]).fit(Xtr, Xcal, Path(f"/tmp/{c.name}_diag.onnx"), epochs=epochs)
    for vname, (yp, sc) in det.predict_both_variants(Xte).items():
        m = evaluate_all_metrics(yte, yp, sc, dt_sec=c.dt_sec)
        print(f"  {vname:19s} | ptF1={m['point_f1']:.4f} | evF1={m['event_f1']:.4f} | rngF1={m['range_f1_tatbul']:.4f} | "
              f"PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FA/d={m['false_alarms_per_day']:6.2f} | PA-F1={m['legacy_pa_f1_ref']:.4f}")


def main():
    sk = load_skab()
    bat = load_batadal()
    hai1 = load_hai_23_05("test1")
    hai2 = load_hai_23_05("test2")

    print("=" * 88)
    print(" DIAGNOSTIC: CHRONOLOGICAL FEATURE SHIFTS & BASELINE BEHAVIOR")
    print("=" * 88)
    for c in (sk, bat, hai1, hai2):
        inspect_shift(c)

    run_quick_suite(sk, epochs=12)
    run_quick_suite(bat, epochs=12)


if __name__ == "__main__":
    main()