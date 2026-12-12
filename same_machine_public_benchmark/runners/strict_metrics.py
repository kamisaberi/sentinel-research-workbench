#!/usr/bin/env python3
"""
Non-Inflated CPS Intrusion Detection & Operational Viability Metrics:
  - Strict Pointwise F1 / Precision / Recall
  - Event-Wise F1 & Tatbul (NeurIPS 2018) Range-Based F1
  - PR-AUC & ROC-AUC (zero external sklearn dependency)
  - Operational False Alarms per Day (FA/day) & Benign FPR
  - Mean/Median Time-to-Detect (TTD in seconds) & Immediate Catch %
  - Legacy Point-Adjusted F1 (PA-F1, segregated strictly for historical literature context)
  - 10-Block Paired Wilcoxon Significance Test
"""
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import wilcoxon


def extract_intervals(binary_vec: np.ndarray) -> List[Tuple[int, int]]:
    """Returns inclusive [start, end] index intervals where binary_vec == 1."""
    b = np.asarray(binary_vec, dtype=np.int64)
    padded = np.concatenate([[0], b, [0]])
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def strict_pointwise_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = y_true.astype(np.int64)
    yp = y_pred.astype(np.int64)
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
    """
    Counts whole attack campaigns vs. whole false-alarm episodes outside true attacks.
    """
    true_evs = extract_intervals(y_true)
    pred_evs = extract_intervals(y_pred)

    tp_ev = 0
    for s, e in true_evs:
        if np.any(y_pred[s : e + 1] == 1):
            tp_ev += 1

    fp_ev = 0
    for ps, pe in pred_evs:
        if not np.any(y_true[ps : pe + 1] == 1):
            fp_ev += 1

    ev_prec = tp_ev / max(tp_ev + fp_ev, 1)
    ev_rec = tp_ev / max(len(true_evs), 1)
    ev_f1 = 2.0 * ev_prec * ev_rec / max(ev_prec + ev_rec, 1e-12)
    return {
        "n_true_events": len(true_evs),
        "events_detected": tp_ev,
        "false_alarm_episodes": fp_ev,
        "event_precision": round(ev_prec, 4),
        "event_recall": round(ev_rec, 4),
        "event_f1": round(ev_f1, 4),
    }


def range_based_f1_tatbul(y_true: np.ndarray, y_pred: np.ndarray, alpha_exist: float = 0.25) -> float:
    """
    Tatbul et al. (NeurIPS 2018) flat-bias Range-Based F1:
    balances existence reward (alpha_exist) with cardinality-adjusted positional overlap.
    """
    true_evs = extract_intervals(y_true)
    pred_evs = extract_intervals(y_pred)
    if not true_evs and not pred_evs:
        return 1.0
    if not true_evs or not pred_evs:
        return 0.0

    # Range-Recall
    rec_scores = []
    for ts, te in true_evs:
        t_len = te - ts + 1
        overlaps = 0
        hits = 0
        for ps, pe in pred_evs:
            os_ = max(ts, ps)
            oe_ = min(te, pe)
            if os_ <= oe_:
                overlaps += (oe_ - os_ + 1)
                hits += 1
        exist = 1.0 if hits > 0 else 0.0
        gamma = 1.0 if hits <= 1 else 1.0 / hits
        overlap_reward = gamma * (overlaps / t_len)
        rec_scores.append(alpha_exist * exist + (1.0 - alpha_exist) * overlap_reward)
    r_rec = float(np.mean(rec_scores))

    # Range-Precision
    prec_scores = []
    for ps, pe in pred_evs:
        p_len = pe - ps + 1
        overlaps = 0
        hits = 0
        for ts, te in true_evs:
            os_ = max(ts, ps)
            oe_ = min(te, pe)
            if os_ <= oe_:
                overlaps += (oe_ - os_ + 1)
                hits += 1
        gamma = 1.0 if hits <= 1 else 1.0 / hits
        prec_scores.append(gamma * (overlaps / p_len))
    r_prec = float(np.mean(prec_scores))
    return round(2.0 * r_prec * r_rec / max(r_prec + r_rec, 1e-12), 4)


def roc_and_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    yt = y_true.astype(np.int64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": 1.0, "pr_auc": 1.0}
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = yt[order]
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tp_cum / n_pos])
    fpr = np.concatenate([[0.0], fp_cum / n_neg])
    roc_auc = float(np.trapezoid(tpr, fpr))

    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    rec = tp_cum / n_pos
    rec_ext = np.concatenate([[0.0], rec])
    prec_ext = np.concatenate([[1.0], prec])
    pr_auc = float(np.trapezoid(prec_ext, rec_ext))
    return {"roc_auc": round(roc_auc, 4), "pr_auc": round(pr_auc, 4)}


def operational_ttd_and_faday(y_true: np.ndarray, y_pred: np.ndarray, dt_sec: float = 1.0) -> Dict[str, float]:
    """
    Computes operational False Alarms per 24h Day and Time-to-Detect (TTD) across true attacks.
    """
    true_evs = extract_intervals(y_true)
    pred_evs = extract_intervals(y_pred)
    fp_episodes = sum(1 for ps, pe in pred_evs if not np.any(y_true[ps : pe + 1] == 1))
    benign_hours = max(float(np.sum(y_true == 0)) * dt_sec / 3600.0, 1e-6)
    fa_per_day = fp_episodes / (benign_hours / 24.0)

    ttds: List[float] = []
    zero_step_hits = 0
    for s, e in true_evs:
        hits = np.where(y_pred[s : e + 1] == 1)[0]
        if len(hits) > 0:
            delay_steps = int(hits[0])
            ttds.append(delay_steps * dt_sec)
            if delay_steps == 0:
                zero_step_hits += 1

    return {
        "false_alarms_per_day": round(fa_per_day, 2),
        "mean_ttd_sec": round(float(np.mean(ttds)), 2) if ttds else -1.0,
        "median_ttd_sec": round(float(np.median(ttds)), 2) if ttds else -1.0,
        "zero_step_catch_pct": round(100.0 * zero_step_hits / max(len(true_evs), 1), 1),
    }


def legacy_point_adjusted_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Historical Point-Adjusted F1 (retained purely as a secondary reference column).
    """
    yp_pa = y_pred.copy()
    for s, e in extract_intervals(y_true):
        if np.any(y_pred[s : e + 1] == 1):
            yp_pa[s : e + 1] = 1
    return strict_pointwise_metrics(y_true, yp_pa)["point_f1"]


def evaluate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray, dt_sec: float = 1.0) -> Dict:
    out = {}
    out.update(strict_pointwise_metrics(y_true, y_pred))
    out.update(event_wise_metrics(y_true, y_pred))
    out["range_f1_tatbul"] = range_based_f1_tatbul(y_true, y_pred)
    out.update(roc_and_pr_auc(y_true, scores))
    out.update(operational_ttd_and_faday(y_true, y_pred, dt_sec=dt_sec))
    out["legacy_pa_f1_ref"] = legacy_point_adjusted_f1(y_true, y_pred)
    return out


def paired_block_wilcoxon(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray, n_blocks: int = 10) -> float:
    bs = max(1, len(y_true) // n_blocks)
    f1_a = [strict_pointwise_metrics(y_true[k * bs : (k + 1) * bs], y_pred_a[k * bs : (k + 1) * bs])["point_f1"] for k in range(n_blocks)]
    f1_b = [strict_pointwise_metrics(y_true[k * bs : (k + 1) * bs], y_pred_b[k * bs : (k + 1) * bs])["point_f1"] for k in range(n_blocks)]
    if np.allclose(f1_a, f1_b):
        return 1.0
    return float(f"{wilcoxon(f1_a, f1_b).pvalue:.3e}")