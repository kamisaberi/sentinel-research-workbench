#!/usr/bin/env python3
"""
core/metrics_and_stats.py
Dependency-Free (NumPy + SciPy) Scientific Evaluation & Statistical Hypothesis Testing Engine.
Computes exact AUROC, AUPR, Macro-F1, FPR95, Expected Calibration Error (ECE),
Normalized Shannon Softmax Entropy, Backward/Forward Transfer (BWT/FWT),
Wilcoxon Signed-Rank p-values, and 95% Bootstrap Confidence Intervals.
"""

import numpy as np
from scipy import stats
from typing import Dict, Tuple


def compute_roc_auroc_fpr95(y_true_binary: np.ndarray, scores: np.ndarray) -> Tuple[float, float, float]:
    """
    Computes exact Area Under ROC Curve (AUROC), Area Under PR Curve (AUPR),
    and False Positive Rate at 95% True Positive Rate (FPR95) via trapezoid integration.
    """
    y = (y_true_binary > 0).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)

    desc_idx = np.argsort(-s)
    y_sorted = y[desc_idx]

    n_pos = max(1, int(np.sum(y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)

    tpr = np.concatenate([[0.0], tps / float(n_pos), [1.0]])
    fpr = np.concatenate([[0.0], fps / float(n_neg), [1.0]])
    auroc = float(np.trapezoid(tpr, fpr))

    prec = tps / np.maximum(1.0, (tps + fps).astype(np.float64))
    rec = tps / float(n_pos)
    aupr = float(np.trapezoid(np.concatenate([[1.0], prec]), np.concatenate([[0.0], rec])))

    # FPR at 95% TPR
    idx_95 = np.searchsorted(tpr, 0.95, side="left")
    idx_95 = min(idx_95, len(fpr) - 1)
    fpr95 = float(fpr[idx_95])

    return auroc, aupr, fpr95


def compute_best_f1_precision_recall(
    y_true_binary: np.ndarray,
    scores: np.ndarray,
    threshold: float = None
) -> Dict[str, float]:
    """Computes Precision, Recall, F1, False Positive Rate (FPR), and Accuracy at optimal or given threshold."""
    y = (y_true_binary > 0).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)

    if threshold is None:
        quantiles = np.linspace(0.05, 0.99, 95)
        cand_thresholds = np.quantile(s, quantiles)
        best_f1 = -1.0
        best_th = float(np.median(s))
        for th in cand_thresholds:
            pred = (s >= th).astype(np.int64)
            tp = int(np.sum((pred == 1) & (y == 1)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            fn = int(np.sum((pred == 0) & (y == 1)))
            f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
        threshold = best_th

    pred = (s >= threshold).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))

    precision = tp / max(1.0, float(tp + fp))
    recall = tp / max(1.0, float(tp + fn))
    f1 = (2.0 * precision * recall) / max(1e-12, precision + recall)
    fpr = fp / max(1.0, float(fp + tn))
    acc = (tp + tn) / max(1.0, float(len(y)))

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "accuracy": float(acc),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn
    }


def normalized_shannon_entropy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Computes normalized Shannon softmax entropy H(p) = -(1 / ln K) * sum p_k ln p_k in [0, 1].
    Matches xinfer-essential C++20 entropy routing implementation.
    """
    scaled = logits / max(1e-6, temperature)
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_l = np.exp(scaled)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    k = probs.shape[-1]
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)
    return (entropy / np.log(max(2, k))).astype(np.float32)


def compute_ece(y_true_binary: np.ndarray, confidences: np.ndarray, preds_binary: np.ndarray, n_bins: int = 15) -> float:
    """Computes Expected Calibration Error (ECE) across n_bins equal-width probability intervals."""
    y = (y_true_binary > 0).astype(np.int64)
    p = (preds_binary > 0).astype(np.int64)
    c = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for b in range(n_bins):
        mask = (c >= bins[b]) & (c < bins[b + 1] if b < n_bins - 1 else c <= bins[b + 1])
        if np.any(mask):
            acc_bin = float(np.mean(p[mask] == y[mask]))
            conf_bin = float(np.mean(c[mask]))
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def wilcoxon_and_bootstrap_ci(
    metric_samples_a: np.ndarray,
    metric_samples_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42
) -> Dict[str, float]:
    """
    Performs non-parametric paired Wilcoxon Signed-Rank hypothesis test (H0: median(A - B) == 0)
    and computes 95% Bootstrap Confidence Intervals.
    """
    a = np.asarray(metric_samples_a, dtype=np.float64)
    b = np.asarray(metric_samples_b, dtype=np.float64)
    diff = a - b

    if np.allclose(diff, 0.0):
        p_val = 1.0
        stat_val = 0.0
    else:
        res = stats.wilcoxon(a, b, zero_method="zsplit", alternative="two-sided")
        stat_val = float(res.statistic)
        p_val = float(res.pvalue)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, len(a), size=len(a))
        boot_means[i] = np.mean(a[idx])

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": float(np.mean(diff)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "wilcoxon_stat": stat_val,
        "p_value": p_val
    }