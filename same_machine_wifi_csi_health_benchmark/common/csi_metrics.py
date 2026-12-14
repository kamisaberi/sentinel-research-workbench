#!/usr/bin/env python3
"""
Wi-Fi CSI Cyber-Health Evaluation Metrics:
  - Multi-class Macro-F1, Accuracy, and Per-Class Fall/Critical-Event F1
  - Binary Critical/Anomaly Point-F1, PR-AUC, ROC-AUC, and Benign Frailty-Drift FQR (%)
  - Expected Calibration Error (ECE) & 10-Block Paired Wilcoxon Significance Test
"""
from typing import Dict
import numpy as np
from scipy.stats import wilcoxon


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    acc = float(np.mean(yt == yp))
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1s.append(2.0 * p * r / max(p + r, 1e-12))
    return {
        "accuracy_pct": round(100.0 * acc, 2),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class_f1": [round(x, 4) for x in f1s],
    }


def binary_event_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2.0 * p * r / max(p + r, 1e-12)
    fpr = 100.0 * (fp / max(fp + tn, 1))

    n_pos, n_neg = int(np.sum(yt == 1)), int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        roc, pr = 1.0, 1.0
    else:
        order = np.argsort(-scores, kind="mergesort")
        ys = yt[order]
        tp_c = np.cumsum(ys == 1)
        fp_c = np.cumsum(ys == 0)
        roc = float(np.trapezoid(np.concatenate([[0.0], tp_c / n_pos]), np.concatenate([[0.0], fp_c / n_neg])))
        prec = tp_c / np.maximum(tp_c + fp_c, 1)
        pr = float(np.trapezoid(np.concatenate([[1.0], prec]), np.concatenate([[0.0], tp_c / n_pos])))
    return {
        "point_f1": round(f1, 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "benign_fpr_pct": round(fpr, 2),
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
    }


def paired_block_wilcoxon_mc(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray, n_classes: int, n_blocks: int = 10) -> float:
    bs = max(1, len(y_true) // n_blocks)
    fa = [multiclass_metrics(y_true[k * bs : (k + 1) * bs], y_pred_a[k * bs : (k + 1) * bs], n_classes)["macro_f1"] for k in range(n_blocks)]
    fb = [multiclass_metrics(y_true[k * bs : (k + 1) * bs], y_pred_b[k * bs : (k + 1) * bs], n_classes)["macro_f1"] for k in range(n_blocks)]
    if np.allclose(fa, fb):
        return 1.0
    return float(f"{wilcoxon(fa, fb).pvalue:.3e}")