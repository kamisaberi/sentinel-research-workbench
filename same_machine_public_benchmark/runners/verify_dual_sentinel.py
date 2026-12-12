#!/usr/bin/env python3
"""
Fast validation of updated splice-free loaders, fixed strict_metrics, and Dual-Physics Sentinel
across SKAB, BATADAL, and HAI_23.05_test1 before running the full Stage 1 SOTA sweep.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.corpus_loaders import load_hai_23_05, load_batadal, load_skab, make_corpus_windows
from common.strict_metrics import evaluate_all_metrics
from common.hardware_profiler import run_isolated_cpu_probe
from models.sentinel_unified_detector import SentinelUnifiedDetector


def main():
    for loader, ep, stride_tr in (
        (load_skab, 16, 1),
        (load_batadal, 16, 1),
        (lambda: load_hai_23_05("test1"), 12, 4),
    ):
        c = loader()
        Xtr, Xcal, Xte, yte = make_corpus_windows(c, seq_len=16, stride_train=stride_tr, stride_cal=1)
        print(f"\n=== {c.name} | Xtr={Xtr.shape} | Xcal={Xcal.shape} | Xte={Xte.shape} | att={int(yte.sum())} ===")
        onnx_p = Path(f"/tmp/{c.name}_dual.onnx")
        det = SentinelUnifiedDetector(16, Xtr.shape[2]).fit(Xtr, Xcal, onnx_p, epochs=ep)
        print(f"  tau_conformal = {det.tau_conformal:.4f}")
        for vname, (yp, sc) in det.predict_both_variants(Xte).items():
            m = evaluate_all_metrics(yte, yp, sc, dt_sec=c.dt_sec)
            print(f"  {vname:19s} | ptF1={m['point_f1']:.4f} | evF1={m['event_f1']:.4f} | rngF1={m['range_f1_tatbul']:.4f} | "
                  f"PR={m['pr_auc']:.4f} | ROC={m['roc_auc']:.4f} | FA/d={m['false_alarms_per_day']:6.2f} | FPR={m['benign_fpr_pct']:5.2f}%")
        hw = run_isolated_cpu_probe("onnx", onnx_p, 16, Xtr.shape[2], core_id="0", n_iter=200)
        print(f"  [TASKSET-0] mean={hw['mean_us']} us | p99={hw['p99_us']} us | RSS={hw['peak_rss_mb']} MB | size={hw['artifact_kb']} KB")


if __name__ == "__main__":
    main()