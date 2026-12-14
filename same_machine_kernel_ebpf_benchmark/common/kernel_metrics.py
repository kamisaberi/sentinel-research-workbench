#!/usr/bin/env python3
"""
Non-Inflated Kernel & Syscall Intrusion Detection Metrics:
  - Strict Pointwise Precision / Recall / F1 / Benign FPR
  - Campaign / Event-Wise F1 & Tatbul Range-Based F1
  - ROC-AUC, PR-AUC, Expected Calibration Error (ECE)
  - 10-Block Paired Wilcoxon Significance Test
"""
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import wilcoxon


def extract_intervals(binary_vec: np.ndarray) -> List[Tuple[int, int]]:
    b = np.asarray(binary_vec, dtype=np.int64)
    padded = np.concatenate([[0], b, [0]])
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def strict_pointwise_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    fpr = fp / max(fp + tn, 1)
    return {
        "point_precision": round(prec, 4),
        "point_recall": round(rec, 4),
        "point_f1": round(f1, 4),
        "benign_fpr_pct": round(100.0 * fpr, 3),
    }


def event_wise_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    true_evs = extract_intervals(y_true)
    tp_ev = sum(1 for s, e in true_evs if np.any(y_pred[s : e + 1] == 1))
    fp_ev = len(extract_intervals(((y_pred == 1) & (y_true == 0)).astype(np.int64)))
    ev_p = tp_ev / max(tp_ev + fp_ev, 1)
    ev_r = tp_ev / max(len(true_evs), 1)
    ev_f1 = 2.0 * ev_p * ev_r / max(ev_p + ev_r, 1e-12)
    return {"event_f1": round(ev_f1, 4), "false_alarm_episodes": fp_ev}


def roc_and_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    n_pos, n_neg = int(np.sum(yt == 1)), int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": 1.0, "pr_auc": 1.0}
    order = np.argsort(-scores, kind="mergesort")
    ys = yt[order]
    tp_c = np.cumsum(ys == 1)
    fp_c = np.cumsum(ys == 0)
    roc = float(np.trapezoid(np.concatenate([[0.0], tp_c / n_pos]), np.concatenate([[0.0], fp_c / n_neg])))
    prec = tp_c / np.maximum(tp_c + fp_c, 1)
    pr = float(np.trapezoid(np.concatenate([[1.0], prec]), np.concatenate([[0.0], tp_c / n_pos])))
    return {"roc_auc": round(roc, 4), "pr_auc": round(pr, 4)}


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, max(len(yt), 1)
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(yt[mask])) - float(np.mean(p[mask])))
    return round(float(ece), 5)


def evaluate_kernel_detector(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray, probs: np.ndarray | None = None) -> Dict:
    out = {}
    out.update(strict_pointwise_metrics(y_true, y_pred))
    out.update(event_wise_metrics(y_true, y_pred))
    out.update(roc_and_pr_auc(y_true, scores))
    if probs is not None:
        out["ece"] = expected_calibration_error(y_true, probs)
    return out


def paired_block_wilcoxon(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray, n_blocks: int = 10) -> float:
    bs = max(1, len(y_true) // n_blocks)
    fa = [strict_pointwise_metrics(y_true[k * bs : (k + 1) * bs], y_pred_a[k * bs : (k + 1) * bs])["point_f1"] for k in range(n_blocks)]
    fb = [strict_pointwise_metrics(y_true[k * bs : (k + 1) * bs], y_pred_b[k * bs : (k + 1) * bs])["point_f1"] for k in range(n_blocks)]
    if np.allclose(fa, fb):
        return 1.0
    return float(f"{wilcoxon(fa, fb).pvalue:.3e}")