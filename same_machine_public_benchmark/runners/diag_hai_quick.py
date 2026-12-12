#!/usr/bin/env python3
"""Read-only diagnostic benchmarking all 4 SOTA models + current Sentinel on HAI_23.05_test1."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.corpus_loaders import load_hai_23_05, make_causal_windows
from common.strict_metrics import evaluate_all_metrics
from models.sota_baselines import SOTABaselineRunner
from models.sentinel_unified_detector import SentinelUnifiedDetector


def main():
    c = load_hai_23_05("test1")
    print("=" * 88)
    print(f" HAI 23.05 TEST1 DIAGNOSTIC | train={c.X_train.shape} | cal={c.X_cal.shape} | test={c.X_test.shape} | att={c.metadata['attack_rows']}")
    print("=" * 88)

    Xtr, _ = make_causal_windows(c.X_train, None, seq_len=16, stride=4)
    Xcal, _ = make_causal_windows(c.X_cal, None, seq_len=16, stride=2)
    Xte, yte = make_causal_windows(c.X_test, c.y_test, seq_len=16, stride=1)

    for bname in ("USAD", "GDN", "TranAD", "AnomalyTransformer"):
        runner = SOTABaselineRunner(bname, seq_len=16, n_ch=Xtr.shape[2], seed=42).fit(Xtr, Xcal, epochs=10)
        yp, sc = runner.predict(Xte)
        m = evaluate_all_metrics(yte, yp, sc, dt_sec=c.dt_sec)
        print(f"  {bname:19s} | ptF1={m['point_f1']:.4f} | evF1={m['event_f1']:.4f} | rngF1={m['range_f1_tatbul']:.4f} | "
              f"PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FA/d={m['false_alarms_per_day']:6.2f} | PA-F1={m['legacy_pa_f1_ref']:.4f}")

    det = SentinelUnifiedDetector(seq_len=16, n_ch=Xtr.shape[2]).fit(Xtr, Xcal, Path("/tmp/hai_test1_diag.onnx"), epochs=12)
    print(f"  [Sentinel] tau_conformal={det.tau_conformal:.4f}")
    for vname, (yp, sc) in det.predict_both_variants(Xte).items():
        m = evaluate_all_metrics(yte, yp, sc, dt_sec=c.dt_sec)
        print(f"  {vname:19s} | ptF1={m['point_f1']:.4f} | evF1={m['event_f1']:.4f} | rngF1={m['range_f1_tatbul']:.4f} | "
              f"PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FA/d={m['false_alarms_per_day']:6.2f} | PA-F1={m['legacy_pa_f1_ref']:.4f}")


if __name__ == "__main__":
    main()