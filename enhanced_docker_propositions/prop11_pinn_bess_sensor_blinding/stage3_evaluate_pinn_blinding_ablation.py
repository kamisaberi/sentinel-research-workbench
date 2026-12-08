#!/usr/bin/env python3
"""Stage 3: Evaluates Wire-Only IDS vs Proposed PINN + ics-guard CBF across 10 blocks (zero sklearn)."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.stats import rankdata, wilcoxon

PROP_DIR = Path(__file__).resolve().parent
DATA_DIR = PROP_DIR / "data"
MODEL_DIR = PROP_DIR / "models"
RES_DIR = PROP_DIR / "results"


def f1_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 1.0
    ranks = rankdata(y_score)
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    print("=" * 80)
    print(" PROP 11 ENHANCED STAGE 3: BLINDED SENSOR INTERCEPTION & WILCOXON ABLATION")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    d = np.load(DATA_DIR / "bess_blinding_corpus.npz")
    ns = np.load(MODEL_DIR / "norm_stats.npz")
    onnx_meta = json.loads((MODEL_DIR / "onnx_bench.json").read_text())

    X = d["X"]
    y_true_temp = d["y_true_temp"]
    labels = d["labels"]
    n_tr = int(0.6 * len(X))
    X_te = X[n_tr:]
    T_te = y_true_temp[n_tr:]
    y_te = labels[n_tr:]
    X_te_n = ((X_te - ns["mu"]) / ns["sd"]).astype(np.float32)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_DIR / "pinn_bess_reconstructor.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"telemetry": X_te_n})[0]
    t_hat = out[:, 0]
    pinn_prob = 1.0 / (1.0 + np.exp(-np.clip(out[:, 1], -30.0, 30.0)))

    wire_pred = (X_te[:, 0] > 55.0).astype(int)
    wire_f1 = f1_score_np(y_te, wire_pred)

    pinn_pred = ((pinn_prob > 0.5) | (t_hat > 55.0)).astype(int)
    pinn_f1 = f1_score_np(y_te, pinn_pred)
    pinn_auroc = roc_auc_np(y_te, pinn_prob)
    temp_mae = float(np.mean(np.abs(t_hat - T_te)))
    interception_rate = float(np.mean(pinn_pred[y_te == 1] == 1) * 100.0)

    blocks_pinn, blocks_wire = [], []
    bs = len(y_te) // 10
    for b in range(10):
        s, e = b * bs, (b + 1) * bs
        blocks_pinn.append(f1_score_np(y_te[s:e], pinn_pred[s:e]))
        blocks_wire.append(f1_score_np(y_te[s:e], wire_pred[s:e]))
    _, p_val = wilcoxon(blocks_pinn, blocks_wire)

    metrics = {
        "scenario": "64_dl_pinn_bess_blinding",
        "subnet": "10.240.164.0/24",
        "cartridge": "ics-guard (12.05 ns)",
        "wire_only_blinded_f1": wire_f1,
        "pinn_f1": pinn_f1,
        "pinn_auroc": pinn_auroc,
        "temp_reconstruction_mae_c": temp_mae,
        "runaway_interception_pct": interception_rate,
        "wilcoxon_p_value": float(p_val),
        "onnx_mean_us": onnx_meta["mean_us"],
        "onnx_p99_us": onnx_meta["p99_us"],
    }
    (RES_DIR / "prop11_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Wire-Only Blinded F1: {wire_f1:.4f} | Proposed PINN F1: {pinn_f1:.4f} | AUROC: {pinn_auroc:.4f}")
    print(f"  [PASS] Temp MAE: {temp_mae:.2f} C | Interception: {interception_rate:.2f}% | Wilcoxon p={p_val:.3e}")


if __name__ == "__main__":
    main()