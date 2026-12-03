#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop06_gnn_9node_synchrophasor/stage2_train_spatiotemporal_gnn.py
Derived from: Proposition 06 (Track 13)
Stage 2: Trains 3 Comparative Models on the live-harvested Scenario 53 graph tensors:
  1. Isolated Single-Node MLP Autoencoder (Blind to topological graph edges)
  2. Spatial Graph Convolutional Autoencoder (GCN: Uses A_norm message passing)
  3. Proposed Spatio-Temporal Graph-Sentinel (Masked Graph Attention + Laplacian Dirichlet Energy)
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop06_spatiotemporal_graph_gnn.stage2_train_spatiotemporal_gnn import (
    SingleNodeMLPAutoencoder,
    SpatialGCNAutoencoder,
    SpatioTemporalGraphSentinel
)
from core.terminal_logger import ExecutiveLogger


def run_stage2_train_gnn(base_dir: Path, epochs: int = 30) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 06 (ENHANCED): GRAPH GNN TRAINING", "Single-Node MLP vs Spatial GCN vs ST-Graph-Sentinel")
    logger.stage(2, "MULTI-TOPOLOGY GNN TRAINING", "Training 3 architectures on live Scenario 53 graph tensors")
    t0 = time.perf_counter()

    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    adj_norm = torch.from_numpy(np.load(data_dir / "adj_9node_norm.npy"))
    x_tr = np.load(data_dir / "train_live_graph.npz")["x_graph"].astype(np.float32)

    mean = np.mean(x_tr, axis=(0, 1), keepdims=True)
    std = np.std(x_tr, axis=(0, 1), keepdims=True) + 1e-5
    x_norm = (x_tr - mean) / std
    np.savez(models_dir / "graph_scaler.npz", mean=mean, std=std)
    logger.step("ok", "Calibrated 9-node global normalization moments")

    loader = DataLoader(TensorDataset(torch.from_numpy(x_norm)), batch_size=64, shuffle=True)

    m_mlp = SingleNodeMLPAutoencoder(in_dim=16, latent_dim=6)
    m_gcn = SpatialGCNAutoencoder(in_dim=16, latent_dim=6)
    m_stg = SpatioTemporalGraphSentinel(in_dim=16, latent_dim=8)

    losses = {}
    for m_name, model, uses_adj in [
        ("Single-Node MLP", m_mlp, False),
        ("Spatial GCN", m_gcn, True),
        ("ST-Graph-Sentinel", m_stg, True)
    ]:
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        model.train()
        for _ in range(epochs):
            for (bx,) in loader:
                opt.zero_grad()
                rec = model(bx, adj_norm) if uses_adj else model(bx)
                loss = nn.functional.mse_loss(rec, bx)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            rec_all = model(torch.from_numpy(x_norm), adj_norm) if uses_adj else model(torch.from_numpy(x_norm))
            final_mse = float(nn.functional.mse_loss(rec_all, torch.from_numpy(x_norm)))
            losses[m_name] = round(final_mse, 6)
        logger.step("ok", f"Trained {m_name:18s} (TrainMSE={final_mse:.6f})")

    torch.save(
        {
            "mlp": m_mlp.state_dict(),
            "gcn": m_gcn.state_dict(),
            "st_graph": m_stg.state_dict(),
            "losses": losses
        },
        models_dir / "live_graph_models.pt"
    )

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", "Stage 2 Complete", elapsed_ms=elapsed)
    return losses


if __name__ == "__main__":
    run_stage2_train_gnn(Path(__file__).resolve().parent)