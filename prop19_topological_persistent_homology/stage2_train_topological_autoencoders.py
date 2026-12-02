#!/usr/bin/env python3
"""
prop19_topological_persistent_homology/stage2_train_topological_autoencoders.py
Stage 2: Trains 2 Comparative Architectures on the Takens Phase-Space Point Clouds:
  1. Channel-Wise Marginal Autoencoder (Evaluates each sensor's 1D marginal waveform independently ->
     Fooled by phase-coherent orbit collapse because both channels are still valid sine waves!)
  2. Proposed Topological-Sentinel (Persistent-Homology-Regularized Autoencoder that preserves the
     2D Riemannian phase-space area / Betti-1 loop persistence invariant in the latent bottleneck).
"""

import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from prop19_topological_persistent_homology.stage1_generate_limit_cycle_attractor_corpora import CYCLIC_SYSTEMS


class MarginalChannelAutoencoder(nn.Module):
    """Reconstructs Channel 1 (cols 0..7) and Channel 2 (cols 8..15) independently without topological cross-product."""

    def __init__(self):
        super().__init__()
        self.ae_ch1 = nn.Sequential(nn.Linear(8, 4), nn.GELU(), nn.Linear(4, 8))
        self.ae_ch2 = nn.Sequential(nn.Linear(8, 4), nn.GELU(), nn.Linear(4, 8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r1 = self.ae_ch1(x[:, :8])
        r2 = self.ae_ch2(x[:, 8:])
        return torch.cat([r1, r2], dim=-1)


class TopologicalPersistentHomologyAE(nn.Module):
    """
    Proposed Topological-Sentinel Autoencoder:
    Jointly encodes the 2D Takens point cloud and predicts the 1D Persistent Homology Betti-1
    loop persistence invariant pi_1(X_t) alongside the reconstructed manifold.
    """

    def __init__(self, in_dim: int = 16, latent_dim: int = 6):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, in_dim)
        )
        self.persistence_head = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        rec = self.decoder(z)
        b1_pred = self.persistence_head(z).squeeze(-1)
        return rec, b1_pred


def _differentiable_betti1_area(x_batch: torch.Tensor) -> torch.Tensor:
    """Computes differentiable signed Shoelace symplectic phase-space area (proportional to Betti-1 loop area)."""
    x1 = x_batch[:, :8]
    x2 = x_batch[:, 8:]
    x1_next = torch.roll(x1, shifts=-1, dims=1)
    x2_next = torch.roll(x2, shifts=-1, dims=1)
    area = 0.5 * torch.abs(torch.sum(x1 * x2_next - x1_next * x2, dim=1))
    return area


def run_stage2_prop19(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 19 STAGE 2: TRAINING MARGINAL AE vs TOPOLOGICAL-SENTINEL HOMOLOGY AE")
    print("=" * 80)

    for sys_name, _ in CYCLIC_SYSTEMS:
        s_data = data_dir / sys_name
        s_models = models_dir / sys_name
        s_models.mkdir(parents=True, exist_ok=True)

        tr = np.load(s_data / "train_tda.npz")
        x_tr = tr["features"].astype(np.float32)
        b1_tr = tr["betti1_persistence"].astype(np.float32)

        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(b1_tr)),
            batch_size=128,
            shuffle=True
        )

        m_marg = MarginalChannelAutoencoder()
        m_topo = TopologicalPersistentHomologyAE()

        opt_m = torch.optim.AdamW(m_marg.parameters(), lr=3.5e-3)
        opt_t = torch.optim.AdamW(m_topo.parameters(), lr=3.5e-3, weight_decay=1e-4)

        for _ in range(epochs):
            for bx, bb1 in loader:
                opt_m.zero_grad()
                loss_m = F.mse_loss(m_marg(bx), bx)
                loss_m.backward()
                opt_m.step()

                opt_t.zero_grad()
                rec_t, b1_hat = m_topo(bx)
                # Topological Persistence Loss: MSE + Symplectic Loop Area Preservation + Betti-1 Persistence
                area_true = _differentiable_betti1_area(bx)
                area_rec = _differentiable_betti1_area(rec_t)
                loss_t = (
                    F.mse_loss(rec_t, bx)
                    + 0.5 * F.mse_loss(area_rec, area_true)
                    + 0.5 * F.mse_loss(b1_hat, bb1)
                )
                loss_t.backward()
                opt_t.step()

        torch.save(
            {
                "marginal": m_marg.state_dict(),
                "topological": m_topo.state_dict(),
                "mean_healthy_b1": float(np.mean(b1_tr))
            },
            s_models / "tda_models.pt"
        )
        summary[sys_name] = {"mean_healthy_betti1": round(float(np.mean(b1_tr)), 4)}
        print(f"  [{sys_name:35s}] Trained Marginal-AE & Topological-Sentinel (Healthy Betti-1 = {np.mean(b1_tr):.4f})")

    (models_dir / "prop19_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop19(Path(__file__).resolve().parent)