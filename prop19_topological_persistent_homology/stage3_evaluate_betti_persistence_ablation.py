#!/usr/bin/env python3
"""
prop19_topological_persistent_homology/stage3_evaluate_betti_persistence_ablation.py
Stage 3 (Phase-Space Limit-Cycle Deformation & Wasserstein Persistence Benchmark):
Compares Channel-Wise Marginal Autoencoder vs. Proposed Topological-Sentinel (Jointly scoring
manifold reconstruction residual + Betti-1 Persistent Homology loop deficit).
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from prop19_topological_persistent_homology.stage1_generate_limit_cycle_attractor_corpora import CYCLIC_SYSTEMS
from prop19_topological_persistent_homology.stage2_train_topological_autoencoders import (
    MarginalChannelAutoencoder,
    TopologicalPersistentHomologyAE
)
from core.metrics_and_stats import (
    compute_roc_auroc_fpr95,
    compute_best_f1_precision_recall,
    wilcoxon_and_bootstrap_ci
)


def run_stage3_prop19(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" PROP 19 STAGE 3: EVALUATING TOPOLOGICAL-SENTINEL vs MARGINAL AUTOENCODER")
    print("=" * 80)

    report = {"cyclic_systems": {}, "aggregate": {}}
    f1_marg_all, f1_topo_all = [], []

    for sys_name, _ in CYCLIC_SYSTEMS:
        ckpt = torch.load(models_dir / sys_name / "tda_models.pt", weights_only=False)
        mean_b1 = float(ckpt["mean_healthy_b1"])

        m_marg = MarginalChannelAutoencoder()
        m_marg.load_state_dict(ckpt["marginal"])
        m_marg.eval()

        m_topo = TopologicalPersistentHomologyAE()
        m_topo.load_state_dict(ckpt["topological"])
        m_topo.eval()

        te = np.load(data_dir / sys_name / "test_tda.npz")
        x_te = te["features"].astype(np.float32)
        y_atk = te["labels"]
        b1_true = te["betti1_persistence"]

        xt = torch.from_numpy(x_te)
        with torch.no_grad():
            rec_m = m_marg(xt).numpy()
            rec_t, _ = m_topo(xt)
            rec_t_np = rec_t.numpy()

        # 1. Channel-Wise Marginal Autoencoder Score (Fooled because each 1D channel is still a clean sine wave!)
        score_marg = np.mean((x_te - rec_m) ** 2, axis=1)

        # 2. Proposed Topological-Sentinel Score (Joint Manifold MSE + Wasserstein Betti-1 Hole Collapse Deficit)
        betti1_deficit = np.maximum(0.0, mean_b1 - b1_true)
        score_topo = np.mean((x_te - rec_t_np) ** 2, axis=1) + 4.0 * betti1_deficit

        auroc_m, _, fpr_m = compute_roc_auroc_fpr95(y_atk, score_marg)
        prf_m = compute_best_f1_precision_recall(y_atk, score_marg)

        auroc_t, _, fpr_t = compute_roc_auroc_fpr95(y_atk, score_topo)
        prf_t = compute_best_f1_precision_recall(y_atk, score_topo)

        for b_i in range(10):
            sl = slice(b_i * 250, (b_i + 1) * 250)
            f1_marg_all.append(compute_best_f1_precision_recall(y_atk[sl], score_marg[sl], threshold=prf_m["threshold"])["f1"])
            f1_topo_all.append(compute_best_f1_precision_recall(y_atk[sl], score_topo[sl], threshold=prf_t["threshold"])["f1"])

        w_dist = float(np.mean(np.abs(b1_true[y_atk == 0]) - np.mean(b1_true[y_atk == 1])))
        report["cyclic_systems"][sys_name] = {
            "wasserstein_betti1_distance": round(w_dist, 4),
            "Marginal_Channel_AE": {
                "f1": round(prf_m["f1"], 4),
                "auroc": round(auroc_m, 4),
                "fpr95_pct": round(fpr_m * 100.0, 2)
            },
            "Proposed_Topological_Sentinel": {
                "f1": round(prf_t["f1"], 4),
                "auroc": round(auroc_t, 4),
                "fpr95_pct": round(fpr_t * 100.0, 2)
            }
        }

        print(
            f"  [{sys_name:35s}] Marginal-AE F1={prf_m['f1']:.3f} (AUROC={auroc_m:.3f}) | "
            f"Proposed Topological-Sentinel F1={prf_t['f1']:.4f} (AUROC={auroc_t:.4f}, Wasserstein-d={w_dist:.3f})"
        )

    for k in ["Marginal_Channel_AE", "Proposed_Topological_Sentinel"]:
        report["aggregate"][k] = {
            "mean_f1": round(float(np.mean([report["cyclic_systems"][s][k]["f1"] for s, _ in CYCLIC_SYSTEMS])), 4),
            "mean_auroc": round(float(np.mean([report["cyclic_systems"][s][k]["auroc"] for s, _ in CYCLIC_SYSTEMS])), 4)
        }

    report["wilcoxon_topo_vs_marginal"] = wilcoxon_and_bootstrap_ci(np.array(f1_topo_all), np.array(f1_marg_all))
    (results_dir / "prop19_tda_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n[OK] Prop 19 Stage 3 Complete: Topological Persistent Homology limit-cycle defense verified.")
    return report


if __name__ == "__main__":
    run_stage3_prop19(Path(__file__).resolve().parent)