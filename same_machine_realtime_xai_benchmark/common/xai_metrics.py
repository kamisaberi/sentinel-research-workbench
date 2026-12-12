#!/usr/bin/env python3
"""
Rigorous Real-Time XAI Faithfulness, Shapley Axiom & Statistical Significance Metrics:
  - Deletion AUC (lower = sharper removal of true causal features)
  - Insertion AUC (higher = faster recovery of target prediction from baseline x0)
  - Faithfulness Margin (Insertion AUC - Deletion AUC)
  - Exact Shapley Efficiency-Axiom Error: |sum(phi_i) - (f(x) - f(x0))|
  - Cosine Similarity & Spearman Rank Correlation against High-Sample Monte-Carlo Reference Shapley
  - Top-K Localization Overlap & 10-Block Paired Wilcoxon Significance Test
"""
from typing import Callable, Dict, Tuple
import numpy as np
from scipy.stats import spearmanr, wilcoxon


def deletion_insertion_aucs(
    score_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    phi: np.ndarray,
    x0: np.ndarray,
    n_steps: int = 10,
) -> Dict[str, float]:
    """
    Computes normalized Deletion AUC (lower is better) and Insertion AUC (higher is better)
    by progressively masking/inserting top-|phi| ranked features across `n_steps`.
    """
    n, d = X.shape
    fracs = np.linspace(0.0, 0.50, n_steps + 1)  # Focus on top-50% most attributed sensors
    k_vals = [int(round(f * d)) for f in fracs]

    del_curves = np.zeros((n, len(k_vals)), dtype=np.float64)
    ins_curves = np.zeros((n, len(k_vals)), dtype=np.float64)
    ranks = np.argsort(-np.abs(phi), axis=1)

    for s_idx, k in enumerate(k_vals):
        X_del = X.copy()
        X_ins = np.repeat(x0.reshape(1, -1), n, axis=0).astype(np.float32)
        if k > 0:
            rows = np.arange(n)[:, None]
            top_idx = ranks[:, :k]
            X_del[rows, top_idx] = x0[top_idx]
            X_ins[rows, top_idx] = X[rows, top_idx]
        del_curves[:, s_idx] = score_fn(X_del)
        ins_curves[:, s_idx] = score_fn(X_ins)

    # Normalize curves per sample relative to [f(x0), f(x)]
    f0 = float(score_fn(x0.reshape(1, -1))[0])
    fx = del_curves[:, 0]
    denom = np.maximum(np.abs(fx - f0), 1e-4)
    del_norm = np.clip((del_curves - f0) / denom[:, None], 0.0, 1.5)
    ins_norm = np.clip((ins_curves - f0) / denom[:, None], 0.0, 1.5)

    x_axis = np.linspace(0.0, 1.0, len(k_vals))
    del_aucs = np.trapezoid(del_norm, x_axis, axis=1)
    ins_aucs = np.trapezoid(ins_norm, x_axis, axis=1)
    margin = ins_aucs - del_aucs
    return {
        "deletion_auc": round(float(np.mean(del_aucs)), 4),
        "insertion_auc": round(float(np.mean(ins_aucs)), 4),
        "faithfulness_margin": round(float(np.mean(margin)), 4),
        "_per_sample_margin": margin,
    }


def shapley_fidelity_and_axioms(
    phi_pred: np.ndarray,
    phi_ref: np.ndarray,
    fx: np.ndarray,
    f0: float,
    top_k: int = 5,
) -> Dict[str, float]:
    # 1. Exact Shapley Efficiency-Axiom Error
    eff_err = np.abs(np.sum(phi_pred, axis=1) - (fx - f0))

    # 2. Cosine similarity & Spearman rank correlation vs reference Shapley
    cos_list, sp_list, topk_list = [], [], []
    for i in range(len(phi_pred)):
        a, b = phi_pred[i], phi_ref[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        cos_list.append(float(np.dot(a, b) / max(na * nb, 1e-8)))
        rho = spearmanr(a, b).statistic
        sp_list.append(float(rho) if np.isfinite(rho) else 0.0)
        ta = set(np.argsort(-np.abs(a))[:top_k].tolist())
        tb = set(np.argsort(-np.abs(b))[:top_k].tolist())
        topk_list.append(len(ta & tb) / float(top_k))

    return {
        "efficiency_axiom_err": round(float(np.mean(eff_err)), 6),
        "cosine_vs_ref_shap": round(float(np.mean(cos_list)), 4),
        "spearman_vs_ref_shap": round(float(np.mean(sp_list)), 4),
        "top5_overlap_pct": round(100.0 * float(np.mean(topk_list)), 1),
    }


def paired_wilcoxon_samples(vec_a: np.ndarray, vec_b: np.ndarray, n_blocks: int = 10) -> float:
    bs = max(1, len(vec_a) // n_blocks)
    ba = [float(np.mean(vec_a[k * bs : (k + 1) * bs])) for k in range(n_blocks)]
    bb = [float(np.mean(vec_b[k * bs : (k + 1) * bs])) for k in range(n_blocks)]
    if np.allclose(ba, bb):
        return 1.0
    return float(f"{wilcoxon(ba, bb).pvalue:.3e}")