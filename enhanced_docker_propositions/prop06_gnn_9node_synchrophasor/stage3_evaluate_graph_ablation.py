#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop06_gnn_9node_synchrophasor/stage3_evaluate_graph_ablation.py
Derived from: Proposition 06 (Track 13)
Stage 3: Evaluates Node-Only MLP vs. Spatial GCN vs. Spatio-Temporal Graph-Sentinel
on live Scenario 53 coordinated multi-node desynchronization, logging structured executive tables.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch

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
from core.terminal_logger import ExecutiveLogger


def _graph_laplacian_dirichlet_energy(x_g: np.ndarray, adj_norm: np.ndarray) -> np.ndarray:
    smoothed = np.einsum("ij,tjk->tik", adj_norm, x_g)
    return np.mean((x_g - smoothed) ** 2, axis=(1, 2))


def run_stage3_graph_ablation(base_dir: Path) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 06 (ENHANCED): GRAPH ABLATION", "Evaluating Coordinated PMU Desynchronization Detection")
    logger.stage(3, "3-TOPOLOGY GRAPH ABLATION", "Benchmarking Single-Node MLP vs Spatial GCN vs ST-Graph-Sentinel")
    t0 = time.perf_counter()

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    scaler = np.load(models_dir / "graph_scaler.npz")
    mean, std = scaler["mean"], scaler["std"]

    adj_np = np.load(data_dir / "adj_9node_norm.npy")
    adj_t = torch.from_numpy(adj_np)

    ckpt = torch.load(models_dir / "live_graph_models.pt", weights_only=False)

    m_mlp = SingleNodeMLPAutoencoder()
    m_mlp.load_state_dict(ckpt["mlp"])
    m_mlp.eval()

    m_gcn = SpatialGCNAutoencoder()
    m_gcn.load_state_dict(ckpt["gcn"])
    m_gcn.eval()

    m_stg = SpatioTemporalGraphSentinel()
    m_stg.load_state_dict(ckpt["st_graph"])
    m_stg.eval()

    te = np.load(data_dir / "test_live_graph.npz")
    x_te = (te["x_graph"].astype(np.float32) - mean) / std
    y_te = te["y_graph"]
    xt = torch.from_numpy(x_te)

    with torch.no_grad():
        rec_mlp = m_mlp(xt).numpy()
        rec_gcn = m_gcn(xt, adj_t).numpy()
        rec_stg = m_stg(xt, adj_t).numpy()

    # 1. Single-Node MLP (Node-Only MSE, blind to cross-edge coupling)
    score_mlp = np.mean((x_te - rec_mlp) ** 2, axis=(1, 2))

    # 2. Spatial GCN (GCN reconstruction)
    score_gcn = np.mean((x_te - rec_gcn) ** 2, axis=(1, 2))

    # 3. Proposed ST-Graph-Sentinel (GAT + Graph Laplacian Dirichlet Energy)
    lap_energy = _graph_laplacian_dirichlet_energy(x_te, adj_np)
    score_stg = np.mean((x_te - rec_stg) ** 2, axis=(1, 2)) + 3.0 * lap_energy

    metrics = {}
    table_rows = []
    f1_mlp_blocks, f1_stg_blocks = [], []

    for name, sc in [
        ("Single-Node MLP (Node-Only)", score_mlp),
        ("Spatial GCN (Edge Message-Passing)", score_gcn),
        ("Proposed ST-Graph-Sentinel", score_stg)
    ]:
        auroc, _, fpr95 = compute_roc_auroc_fpr95(y_te, sc)
        prf = compute_best_f1_precision_recall(y_te, sc)
        metrics[name] = {
            "f1": round(prf["f1"], 4),
            "precision": round(prf["precision"], 4),
            "recall": round(prf["recall"], 4),
            "auroc": round(auroc, 4),
            "fpr95_pct": round(fpr95 * 100.0, 2)
        }
        table_rows.append([name, f"{prf['precision']:.4f}", f"{prf['recall']:.4f}", f"{prf['f1']:.4f}", f"{auroc:.4f}", f"{fpr95*100.0:.2f}%"])

    logger.table(
        ["Architecture", "Precision", "Recall", "F1-Score", "AUROC", "FPR95"],
        table_rows,
        alignments=["left", "right", "right", "right", "right", "right"]
    )

    for b_i in range(10):
        sl = slice(b_i * 200, (b_i + 1) * 200)
        f1_mlp_blocks.append(compute_best_f1_precision_recall(y_te[sl], score_mlp[sl])["f1"])
        f1_stg_blocks.append(compute_best_f1_precision_recall(y_te[sl], score_stg[sl])["f1"])

    w_test = wilcoxon_and_bootstrap_ci(np.array(f1_stg_blocks), np.array(f1_mlp_blocks))
    report = {
        "scenario": "53_dl_gnn_9node_synchrophasor",
        "derived_from": "Proposition 06 (Track 13)",
        "metrics": metrics,
        "wilcoxon_stg_vs_mlp": w_test
    }
    (results_dir / "prop06_live_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", f"Stage 3 Complete: ST-Graph-Sentinel F1={metrics['Proposed ST-Graph-Sentinel']['f1']:.4f} vs Node-MLP F1={metrics['Single-Node MLP (Node-Only)']['f1']:.4f}", elapsed_ms=elapsed)
    return report


if __name__ == "__main__":
    run_stage3_graph_ablation(Path(__file__).resolve().parent)