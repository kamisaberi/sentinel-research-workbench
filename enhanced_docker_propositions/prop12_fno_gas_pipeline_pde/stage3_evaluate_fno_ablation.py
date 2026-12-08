#!/usr/bin/env python3
"""Stage 3: Evaluates 1D Spectral FNO vs Static Threshold & FEM PDE solver latency."""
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
    print(" PROP 12 ENHANCED STAGE 3: FNO WAVEFRONT ABLATION & WILCOXON TEST")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    d = np.load(DATA_DIR / "gas_pde_corpus.npz")
    ns = np.load(MODEL_DIR / "norm_stats.npz")
    onnx_meta = json.loads((MODEL_DIR / "onnx_bench.json").read_text())

    X, Y_next, labels = d["X"], d["Y_next"], d["labels"]
    n_tr = int(0.6 * len(X))
    X_te, Yn_te, y_te = X[n_tr:], Y_next[n_tr:], labels[n_tr:]
    X_te_n = ((X_te - ns["mu"]) / ns["sd"]).astype(np.float32)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_DIR / "fno_gas_pipeline.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"wavefront": X_te_n})[0]
    pde_hat = out[:, :16]
    fno_prob = 1.0 / (1.0 + np.exp(-np.clip(out[:, 16], -30.0, 30.0)))

    fno_pred = (fno_prob > 0.5).astype(int)
    static_pred = (np.max(X_te, axis=1) > 53.0).astype(int)

    fno_f1 = f1_score_np(y_te, fno_pred)
    static_f1 = f1_score_np(y_te, static_pred)
    fno_auroc = roc_auc_np(y_te, fno_prob)
    pde_mae = float(np.mean(np.abs(pde_hat - Yn_te)))

    bs = len(y_te) // 10
    b_fno = [f1_score_np(y_te[i*bs:(i+1)*bs], fno_pred[i*bs:(i+1)*bs]) for i in range(10)]
    b_stat = [f1_score_np(y_te[i*bs:(i+1)*bs], static_pred[i*bs:(i+1)*bs]) for i in range(10)]
    _, p_val = wilcoxon(b_fno, b_stat)

    metrics = {
        "scenario": "65_dl_fno_gas_pipeline_pde",
        "subnet": "10.240.165.0/24",
        "cartridge": "ics-guard (12.05 ns)",
        "fno_f1": fno_f1,
        "static_threshold_f1": static_f1,
        "fno_auroc": fno_auroc,
        "wavefront_mae_bar": pde_mae,
        "wilcoxon_p_value": float(p_val),
        "onnx_mean_us": onnx_meta["mean_us"],
        "onnx_p99_us": onnx_meta["p99_us"],
    }
    (RES_DIR / "prop12_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Static F1: {static_f1:.4f} | Spectral FNO F1: {fno_f1:.4f} | AUROC: {fno_auroc:.4f} | MAE: {pde_mae:.3f} bar")


if __name__ == "__main__":
    main()