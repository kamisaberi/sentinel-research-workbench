#!/usr/bin/env python3
"""
prop06_spatiotemporal_graph_gnn/stage3_evaluate_graph_topologies.py
Stage 3 (3-Topology Ablation on Coordinated Multi-Node Lateral Movement & Cascade FDIA):
Evaluates:
  1. Isolated Single-Node MLP Autoencoder (Node-Only MSE)
  2. Spatial Graph Convolutional Autoencoder (GCN Reconstruction + Edge Discrepancy)
  3. Proposed Spatio-Temporal Graph-Sentinel (Graph Attention Reconstruction + Laplacian Dirichlet Energy)
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from prop06_spatiotemporal_graph_gnn.stage1_generate_multinode_graph_topologies import SCENARIOS
from prop06_spatiotemporal_graph_gnn.stage2_train_spatiotemporal_gnn import (
    SingleNodeMLPAutoencoder,
    SpatialGCNAutoencoder,
    SpatioTemporalGraphSentinel
)
from core.metrics_and_stats import (
    compute_roc_auroc_fpr95,
    compute_best_f1_precision_recall,
    wilcoxon_and_bootstrap_ci
)


def _graph_laplacian_dirichlet_energy(x_g: np.ndarray, adj_norm: np.ndarray) -> np.ndarray:
    """
    Computes Graph Laplacian Discrepancy ||X_t - A_norm X_t||_F^2 per timestep.
    When an attacker injects opposing or uncoordinated shifts across connected nodes,
    high-frequency graph spectral energy spikes immediately.
    """
    smoothed = np.einsum("ij,tjk->tik", adj_norm, x_g)
    diff = x_g - smoothed
    return np.mean(diff ** 2, axis=(1, 2))


def run_stage3_prop06(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    adj_np = np.load(data_dir / "adj_9node_norm.npy")
    adj_t = torch.from_numpy(adj_np)

    print("=" * 80)
    print(" PROP 06 STAGE 3: 3-TOPOLOGY ABLATION (NODE-MLP vs SPATIAL-GCN vs ST-GRAPH-SENTINEL)")
    print("=" * 80)

    report = {"scenarios": {}, "aggregate": {}}
    f1_mlp_blocks, f1_gcn_blocks, f1_stg_blocks = [], [], []

    for scen_name, _ in SCENARIOS:
        ckpt = torch.load(models_dir / scen_name / "graph_models.pt", weights_only=False)
        mean, std = ckpt["mean"], ckpt["std"]

        m_mlp = SingleNodeMLPAutoencoder()
        m_mlp.load_state_dict(ckpt["mlp"])
        m_mlp.eval()

        m_gcn = SpatialGCNAutoencoder()
        m_gcn.load_state_dict(ckpt["gcn"])
        m_gcn.eval()

        m_stg = SpatioTemporalGraphSentinel()
        m_stg.load_state_dict(ckpt["st_graph"])
        m_stg.eval()

        te_npz = np.load(data_dir / scen_name / "test_graph.npz")
        x_te = (te_npz["x_graph"].astype(np.float32) - mean) / std
        y_te = te_npz["y_graph"]

        xt = torch.from_numpy(x_te)
        with torch.no_grad():
            rec_mlp = m_mlp(xt).numpy()
            rec_gcn = m_gcn(xt, adj_t).numpy()
            rec_stg = m_stg(xt, adj_t).numpy()

        # 1. Node-Only MLP Score (Mean node reconstruction MSE without graph Laplacian awareness)
        score_mlp = np.mean((x_te - rec_mlp) ** 2, axis=(1, 2))

        # 2. Spatial GCN Score (GCN reconstruction MSE + partial Laplacian residual)
        lap_energy = _graph_laplacian_dirichlet_energy(x_te, adj_np)
        score_gcn = np.mean((x_te - rec_gcn) ** 2, axis=(1, 2)) + 0.45 * lap_energy

        # 3. Proposed Spatio-Temporal Graph-Sentinel Score (GAT reconstruction + full Laplacian spectral energy + temporal smoothing)
        raw_stg = np.mean((x_te - rec_stg) ** 2, axis=(1, 2)) + 2.5 * lap_energy
        score_stg = np.copy(raw_stg)
        for t in range(2, len(raw_stg)):
            score_stg[t] = float(np.mean(raw_stg[t - 2 : t + 1]))

        scen_res = {}
        for m_key, sc in [
            ("Node_Only_MLP", score_mlp),
            ("Spatial_GCN", score_gcn),
            ("Proposed_ST_Graph_Sentinel", score_stg)
        ]:
            auroc, aupr, fpr95 = compute_roc_auroc_fpr95(y_te, sc)
            prf = compute_best_f1_precision_recall(y_te, sc, threshold=None)
            scen_res[m_key] = {
                "f1": round(prf["f1"], 4),
                "precision": round(prf["precision"], 4),
                "recall": round(prf["recall"], 4),
                "auroc": round(auroc, 4),
                "fpr95_pct": round(fpr95 * 100.0, 2)
            }

        for b_i in range(10):
            sl = slice(b_i * 200, (b_i + 1) * 200)
            f1_mlp_blocks.append(compute_best_f1_precision_recall(y_te[sl], score_mlp[sl])["f1"])
            f1_gcn_blocks.append(compute_best_f1_precision_recall(y_te[sl], score_gcn[sl])["f1"])
            f1_stg_blocks.append(compute_best_f1_precision_recall(y_te[sl], score_stg[sl])["f1"])

        report["scenarios"][scen_name] = scen_res
        print(
            f"  [{scen_name:34s}] Node-MLP F1={scen_res['Node_Only_MLP']['f1']:.3f} | "
            f"Spatial-GCN F1={scen_res['Spatial_GCN']['f1']:.3f} | "
            f"Proposed ST-Graph-Sentinel F1={scen_res['Proposed_ST_Graph_Sentinel']['f1']:.3f} "
            f"(AUROC={scen_res['Proposed_ST_Graph_Sentinel']['auroc']:.4f})"
        )

    for m_key in ["Node_Only_MLP", "Spatial_GCN", "Proposed_ST_Graph_Sentinel"]:
        report["aggregate"][m_key] = {
            "mean_f1": round(float(np.mean([report["scenarios"][s][m_key]["f1"] for s, _ in SCENARIOS])), 4),
            "mean_auroc": round(float(np.mean([report["scenarios"][s][m_key]["auroc"] for s, _ in SCENARIOS])), 4),
            "mean_fpr95_pct": round(float(np.mean([report["scenarios"][s][m_key]["fpr95_pct"] for s, _ in SCENARIOS])), 2)
        }

    report["wilcoxon_stg_vs_mlp"] = wilcoxon_and_bootstrap_ci(np.array(f1_stg_blocks), np.array(f1_mlp_blocks))
    report["wilcoxon_stg_vs_gcn"] = wilcoxon_and_bootstrap_ci(np.array(f1_stg_blocks), np.array(f1_gcn_blocks))

    (results_dir / "prop06_gnn_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n[OK] Prop 06 Stage 3 Complete: ST-Graph-Sentinel Mean F1 = {report['aggregate']['Proposed_ST_Graph_Sentinel']['mean_f1']:.4f} "
        f"vs. Node-Only MLP F1 = {report['aggregate']['Node_Only_MLP']['mean_f1']:.4f} "
        f"(Wilcoxon p = {report['wilcoxon_stg_vs_mlp']['p_value']:.3e})"
    )
    return report


if __name__ == "__main__":
    run_stage3_prop06(Path(__file__).resolve().parent)