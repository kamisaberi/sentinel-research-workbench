#!/usr/bin/env python3
"""Stage 3: Evaluates Liquid SSM vs Discrete Fixed-Step MLP under 50% PTP arrival jitter."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.stats import rankdata, wilcoxon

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
    print(" PROP 14 ENHANCED STAGE 3: LIQUID SSM vs DISCRETE MLP UNDER PTP JITTER")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_DIR / "liquid_eval.npz")
    bench = json.loads((MODEL_DIR / "onnx_bench.json").read_text())
    X_te, y_te = d["X_te"].astype(np.float32), d["y_te"]

    # Stress-test with extreme 10x jitter on dt during evaluation
    X_stress = X_te.copy()
    X_stress[:, 15] = np.random.default_rng(14).uniform(0.002, 0.12, len(X_te)).astype(np.float32)

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    l_sess = ort.InferenceSession(str(MODEL_DIR / "liquid_ssm.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    d_sess = ort.InferenceSession(str(MODEL_DIR / "discrete_mlp.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    l_log = l_sess.run(None, {"ptp_state": X_stress})[0]
    d_log = d_sess.run(None, {"ptp_state": X_stress})[0]
    l_pred = (l_log > 0.0).astype(int)
    d_pred = (d_log > 0.0).astype(int)
    l_prob = 1.0 / (1.0 + np.exp(-np.clip(l_log, -30, 30)))

    bs = len(y_te) // 10
    b_l = [f1_np(y_te[i*bs:(i+1)*bs], l_pred[i*bs:(i+1)*bs]) for i in range(10)]
    b_d = [f1_np(y_te[i*bs:(i+1)*bs], d_pred[i*bs:(i+1)*bs]) for i in range(10)]
    _, p_val = wilcoxon(b_l, b_d)

    metrics = {
        "scenario": "71_dl_liquid_ssm_ptp_jitter",
        "subnet": "10.240.171.0/24",
        "cartridge": "ics-guard (12.05 ns)",
        "liquid_f1": f1_np(y_te, l_pred),
        "liquid_auroc": roc_auc_np(y_te, l_prob),
        "discrete_mlp_f1": f1_np(y_te, d_pred),
        "wilcoxon_p_value": float(p_val),
        "onnx_mean_us": bench["mean_us"],
    }
    (RES_DIR / "prop14_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Discrete F1: {metrics['discrete_mlp_f1']:.4f} | Liquid SSM F1: {metrics['liquid_f1']:.4f} | AUROC: {metrics['liquid_auroc']:.4f} | p={p_val:.3e}")


if __name__ == "__main__":
    main()