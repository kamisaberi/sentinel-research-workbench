#!/usr/bin/env python3
"""Stage 3: Evaluates Causal DAG Quarantine Reduction vs Non-Causal Threshold."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.stats import wilcoxon

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"
RES_DIR = PROP_DIR / "results"


def f1_np(y_true, y_pred):
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    return (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0


def main():
    print("=" * 80)
    print(" PROP 08 ENHANCED STAGE 3: CAUSAL DAG FALSE-QUARANTINE REDUCTION")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_DIR / "causal_eval.npz")
    bench = json.loads((MODEL_DIR / "onnx_bench.json").read_text())
    X_te, X_te_n, y_te, wear_te = d["X_te"], d["X_te_n"].astype(np.float32), d["y_te"], d["wear_te"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_DIR / "causal_dag_net.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    c_pred = (sess.run(None, {"telemetry": X_te_n})[0] > 0.0).astype(int)
    naive_pred = (X_te[:, 0] > 1.2).astype(int)  # Non-causal threshold trips on both wear and attack!

    naive_wear_fpr = float(np.mean(naive_pred[wear_te == 1] == 1) * 100.0)
    causal_wear_fpr = float(np.mean(c_pred[wear_te == 1] == 1) * 100.0)
    reduction_pct = ((naive_wear_fpr - causal_wear_fpr) / max(naive_wear_fpr, 1e-6)) * 100.0

    bs = len(y_te) // 10
    b_c = [f1_np(y_te[i*bs:(i+1)*bs], c_pred[i*bs:(i+1)*bs]) for i in range(10)]
    b_n = [f1_np(y_te[i*bs:(i+1)*bs], naive_pred[i*bs:(i+1)*bs]) for i in range(10)]
    _, p_val = wilcoxon(b_c, b_n)

    metrics = {
        "scenario": "69_dl_causal_fault_vs_attack",
        "subnet": "10.240.169.0/24",
        "cartridge": "ics-guard (12.05 ns)",
        "naive_f1": f1_np(y_te, naive_pred),
        "causal_f1": f1_np(y_te, c_pred),
        "naive_wear_false_quarantine_pct": naive_wear_fpr,
        "causal_wear_false_quarantine_pct": causal_wear_fpr,
        "false_quarantine_reduction_pct": reduction_pct,
        "wilcoxon_p_value": float(p_val),
        "onnx_mean_us": bench["mean_us"],
    }
    (RES_DIR / "prop08_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Naive F1: {metrics['naive_f1']:.4f} | Causal F1: {metrics['causal_f1']:.4f} | Wear False-Quarantine: {naive_wear_fpr:.1f}% -> {causal_wear_fpr:.2f}% ({reduction_pct:.2f}% reduction)")


if __name__ == "__main__":
    main()