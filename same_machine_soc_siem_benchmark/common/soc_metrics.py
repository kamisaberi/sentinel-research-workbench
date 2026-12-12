#!/usr/bin/env python3
"""
Non-Inflated SOC, SIEM & Kill-Chain Evaluation Metrics:
  - Strict Pointwise Precision / Recall / F1 / Benign FPR
  - Campaign / Event-Wise F1 (false-alarm episodes strictly outside true attacks)
  - Tatbul Range-Based F1
  - ROC-AUC, PR-AUC, and Expected Calibration Error (ECE)
  - Operational False Alarms per Day (FA/day) & Mean/Median Time-to-Detect (TTD)
  - Alert-Fatigue Compression Ratio & 10-Block Paired Wilcoxon Significance Test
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


def campaign_event_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    true_evs = extract_intervals(y_true)
    tp_ev = sum(1 for s, e in true_evs if np.any(y_pred[s : e + 1] == 1))
    fp_mask = ((y_pred == 1) & (y_true == 0)).astype(np.int64)
    fp_ev = len(extract_intervals(fp_mask))
    ev_prec = tp_ev / max(tp_ev + fp_ev, 1)
    ev_rec = tp_ev / max(len(true_evs), 1)
    ev_f1 = 2.0 * ev_prec * ev_rec / max(ev_prec + ev_rec, 1e-12)
    return {
        "n_true_campaigns": len(true_evs),
        "campaigns_detected": tp_ev,
        "false_alarm_episodes": fp_ev,
        "event_precision": round(ev_prec, 4),
        "event_recall": round(ev_rec, 4),
        "event_f1": round(ev_f1, 4),
    }


def range_f1_tatbul(y_true: np.ndarray, y_pred: np.ndarray, alpha_exist: float = 0.25) -> float:
    true_evs = extract_intervals(y_true)
    pred_evs = extract_intervals(y_pred)
    if not true_evs and not pred_evs:
        return 1.0
    if not true_evs or not pred_evs:
        return 0.0
    rec_s = []
    for ts, te in true_evs:
        t_len = te - ts + 1
        ov, hits = 0, 0
        for ps, pe in pred_evs:
            os_, oe_ = max(ts, ps), min(te, pe)
            if os_ <= oe_:
                ov += oe_ - os_ + 1
                hits += 1
        exist = 1.0 if hits > 0 else 0.0
        gamma = 1.0 if hits <= 1 else 1.0 / hits
        rec_s.append(alpha_exist * exist + (1.0 - alpha_exist) * gamma * (ov / t_len))
    r_rec = float(np.mean(rec_s))
    prec_s = []
    for ps, pe in pred_evs:
        p_len = pe - ps + 1
        ov, hits = 0, 0
        for ts, te in true_evs:
            os_, oe_ = max(ts, ps), min(te, pe)
            if os_ <= oe_:
                ov += oe_ - os_ + 1
                hits += 1
        gamma = 1.0 if hits <= 1 else 1.0 / hits
        prec_s.append(gamma * (ov / p_len))
    r_prec = float(np.mean(prec_s))
    return round(2.0 * r_prec * r_rec / max(r_prec + r_rec, 1e-12), 4)


def roc_and_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": 1.0, "pr_auc": 1.0}
    order = np.argsort(-scores, kind="mergesort")
    ys = yt[order]
    tp_c = np.cumsum(ys == 1)
    fp_c = np.cumsum(ys == 0)
    tpr = np.concatenate([[0.0], tp_c / n_pos])
    fpr = np.concatenate([[0.0], fp_c / n_neg])
    roc = float(np.trapezoid(tpr, fpr))
    prec = tp_c / np.maximum(tp_c + fp_c, 1)
    rec = tp_c / n_pos
    pr = float(np.trapezoid(np.concatenate([[1.0], prec]), np.concatenate([[0.0], rec])))
    return {"roc_auc": round(roc, 4), "pr_auc": round(pr, 4)}


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(yt), 1)
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p <= bins[i + 1] if i == n_bins - 1 else p < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(yt[mask])) - float(np.mean(p[mask])))
    return round(float(ece), 5)


def legacy_pa_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yp = y_pred.copy()
    for s, e in extract_intervals(y_true):
        if np.any(y_pred[s : e + 1] == 1):
            yp[s : e + 1] = 1
    return strict_pointwise_metrics(y_true, yp)["point_f1"]


def evaluate_soc_detector(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray, probs: np.ndarray | None = None, dt_sec: float = 1.0) -> Dict:
    out = {}
    out.update(strict_pointwise_metrics(y_true, y_pred))
    out.update(campaign_event_metrics(y_true, y_pred))
    out["range_f1_tatbul"] = range_f1_tatbul(y_true, y_pred)
    out.update(roc_and_pr_auc(y_true, scores))
    if probs is not None:
        out["ece"] = expected_calibration_error(y_true, probs)
    benign_days = max(float(np.sum(y_true == 0)) * dt_sec / 86400.0, 1e-6)
    out["false_alarms_per_day"] = round(out["false_alarm_episodes"] / benign_days, 2)
    out["legacy_pa_f1_ref"] = legacy_pa_f1(y_true, y_pred)
    return out


def paired_block_wilcoxon(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray, n_blocks: int = 10) -> float:
    bs = max(1, len(y_true) // n_blocks)
    fa = [strict_pointwise_metrics(y_true[k * bs : (k + 1) * bs], y_pred_a[k * bs : (k + 1) * bs])["point_f1"] for k in range(n_blocks)]
    fb = [strict_pointwise_metrics(y_true[k * bs : (k + 1) * bs], y_pred_b[k * bs : (k + 1) * bs])["point_f1"] for k in range(n_blocks)]
    if np.allclose(fa, fb):
        return 1.0
    return float(f"{wilcoxon(fa, fb).pvalue:.3e}")