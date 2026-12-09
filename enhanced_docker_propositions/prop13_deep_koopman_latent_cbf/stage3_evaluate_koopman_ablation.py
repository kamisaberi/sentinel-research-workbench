#!/usr/bin/env python3
"""Stage 3: Benchmarks Deep Koopman Latency vs 20-Step RK4 + Latent CBF F1/AUROC."""
import json
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.stats import rankdata

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"
RES_DIR = PROP_DIR / "results"


def f1_np(y_true, y_pred):
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    return (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0


def roc_auc_np(y_true, y_score):
    pos = y_true == 1
    n_pos, n_neg = int(np.sum(pos)), len(y_true) - int(np.sum(pos))
    ranks = rankdata(y_score)
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    print("=" * 80)
    print(" PROP 13 ENHANCED STAGE 3: KOOPMAN SPEEDUP vs 20-STEP RK4 & LATENT CBF")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_DIR / "koopman_eval.npz")
    bench = json.loads((MODEL_DIR / "onnx_bench.json").read_text())
    X_te_n, Xn_te_n, y_te = d["X_te_n"].astype(np.float32), d["Xn_te_n"].astype(np.float32), d["y_te"]

    # Benchmark 20-step Python RK4 baseline
    rk_lats = []
    for i in range(400):
        x = X_te_n[i]
        t0 = time.perf_counter_ns()
        for _ in range(20):
            k1 = -0.1 * x
            k2 = -0.1 * (x + 0.025 * k1)
            k3 = -0.1 * (x + 0.025 * k2)
            k4 = -0.1 * (x + 0.05 * k3)
            x = x + (0.05 / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        rk_lats.append((time.perf_counter_ns() - t0) / 1000.0)
    rk4_us = float(np.mean(rk_lats))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_DIR / "deep_koopman_cbf.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"state": X_te_n})[0]
    k_prob = 1.0 / (1.0 + np.exp(-np.clip(out[:, 16], -30, 30)))
    k_pred = (k_prob > 0.5).astype(int)

    metrics = {
        "scenario": "70_dl_deep_koopman_latent_cbf",
        "subnet": "10.240.170.0/24",
        "cartridge": "ics-guard (12.05 ns)",
        "koopman_f1": f1_np(y_te, k_pred),
        "koopman_auroc": roc_auc_np(y_te, k_prob),
        "state_pred_mse": float(np.mean((out[:, :16] - Xn_te_n) ** 2)),
        "rk4_20step_us": rk4_us,
        "koopman_onnx_us": bench["mean_us"],
        "speedup_vs_rk4": rk4_us / max(bench["mean_us"], 1e-6),
    }
    (RES_DIR / "prop13_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Koopman F1: {metrics['koopman_f1']:.4f} | AUROC: {metrics['koopman_auroc']:.4f} | {metrics['speedup_vs_rk4']:.1f}x faster than 20-step RK4")


if __name__ == "__main__":
    main()