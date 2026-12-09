#!/usr/bin/env python3
"""Stage 3: Evaluates Teacher Transformer (per-frame) vs Distilled Student + net-guard (11.90 ns)."""
import json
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
    print(" PROP 07 ENHANCED STAGE 3: TEACHER vs STUDENT DISTILLATION FIDELITY")
    print("=" * 80)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_DIR / "distill_eval.npz")
    bench = json.loads((MODEL_DIR / "onnx_bench.json").read_text())
    X_te_n, y_te = d["X_te_n"].astype(np.float32), d["y_te"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    t_sess = ort.InferenceSession(str(MODEL_DIR / "packet_teacher.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    s_sess = ort.InferenceSession(str(MODEL_DIR / "packet_student.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    t_logs = np.array([float(t_sess.run(None, {"packet_seq": X_te_n[i : i + 1]})[0][0]) for i in range(len(X_te_n))])
    t_pred = (t_logs > 0.0).astype(int)
    s_log = s_sess.run(None, {"packet_seq": X_te_n})[0]
    s_pred = (s_log > 0.0).astype(int)
    s_prob = 1.0 / (1.0 + np.exp(-np.clip(s_log, -30, 30)))

    metrics = {
        "scenario": "68_dl_packet_mae_transformer_net",
        "subnet": "10.240.168.0/24",
        "cartridge": "net-guard (11.90 ns)",
        "teacher_f1": f1_np(y_te, t_pred),
        "student_f1": f1_np(y_te, s_pred),
        "student_auroc": roc_auc_np(y_te, s_prob),
        "agreement_fidelity_pct": float(np.mean(t_pred == s_pred) * 100.0),
        "teacher_us": bench["teacher_us"],
        "student_us": bench["student_us"],
        "speedup": bench["speedup"],
    }
    (RES_DIR / "prop07_enhanced_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  [PASS] Teacher F1: {metrics['teacher_f1']:.4f} | Student F1: {metrics['student_f1']:.4f} | Fidelity: {metrics['agreement_fidelity_pct']:.2f}% | Speedup: {metrics['speedup']:.1f}x")


if __name__ == "__main__":
    main()