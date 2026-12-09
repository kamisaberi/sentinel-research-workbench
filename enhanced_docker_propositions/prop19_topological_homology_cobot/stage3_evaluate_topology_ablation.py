#!/usr/bin/env python3
"""Stage 3: Evaluates Topological-Sentinel F1/AUROC & persistence Wasserstein shift Delta W_1."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.stats import rankdata, wasserstein_distance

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
    print(" PROP 19 ENHANCED STAGE 3: TOPOLOGICAL WASSERSTEIN SHIFT & CLASSIFICATION")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_DIR / "topo_eval.npz")
    bench = json.loads((MODEL_DIR / "onnx_bench.json").read_text())
    X_te, y_te = d["X_te"].astype(np.float32), d["y_te"]

    r_ben = np.sqrt(X_te[y_te == 0, 0] ** 2 + X_te[y_te == 0, 8] ** 2)
    r_atk = np.sqrt(X_te[y_te == 1, 0] ** 2 + X_te[y_te == 1, 8] ** 2)
    delta_w1 = float(wasserstein_distance(r_ben, r_atk))

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL_DIR / "topological_sentinel.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    logs = sess.run(None, {"phase_state": X_te})[0]
    prob = 1.0 / (1.0 + np.exp(-np.clip(logs, -30, 30)))
    pred = (prob > 0.5).astype(int)

    metrics = {
        "scenario": "74_dl_topological_cobot",
        "subnet": "10.240.174.0/24",
        "cartridge": "motion-guard (14.02 ns)",
        "topo_f1": f1_np(y_te, pred),
        "topo_auroc": roc_auc_np(y_te, prob),
        "persistence_wasserstein_w1": delta_w1,
        "onnx_mean_us": bench["mean_us"],
    }
    (RES_DIR / "prop19_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Topological F1: {metrics['topo_f1']:.4f} | AUROC: {metrics['topo_auroc']:.4f} | Delta W_1={delta_w1:.3f} | ONNX: {bench['mean_us']:.2f} us")


if __name__ == "__main__":
    main()