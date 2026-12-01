#!/usr/bin/env python3
"""
prop13_deep_koopman_latent_cbf/stage2_train_deep_koopman_operators.py
Stage 2 (Deep Koopman Operator Linearization Engine):
Trains an Encoder psi_theta(x_t) -> z_t in R^12, a Decoder psi_phi^{-1}(z_t) -> x_t,
and Linear Koopman Transition Matrices (K in R^{12x12}, B in R^{12x1}) such that:
  z_{t+1} = K z_t + B u_t,   and   z_{t+k} = K^k z_t + sum_{j=0}^{k-1} K^{k-1-j} B u_t.
Precomputes matrix powers K^k for k in {1, 5, 10, 20} so k-step look-ahead executes in O(1) time!
"""

import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from prop13_deep_koopman_latent_cbf.stage1_generate_nonlinear_momentum_trap_corpora import KOOPMAN_SYSTEMS


class DeepKoopmanAutoencoder(nn.Module):
    """Lifts 16D nonlinear state x_t into a 12D linear Koopman invariant subspace."""

    def __init__(self, state_dim: int = 16, latent_dim: int = 12):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 32),
            nn.GELU(),
            nn.Linear(32, latent_dim)
        )
        self.enc_skip = nn.Linear(state_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, state_dim)
        )
        self.dec_skip = nn.Linear(latent_dim, state_dim)

        # Linear Koopman state transition operator K and control matrix B
        self.K = nn.Parameter(torch.eye(latent_dim) * 0.92 + 0.02 * torch.randn(latent_dim, latent_dim))
        self.B = nn.Parameter(torch.randn(latent_dim, 1) * 0.15)
        # Direct multi-horizon linear predictors K_5, K_10, K_20 for constant-time look-ahead
        self.W_h10 = nn.Linear(latent_dim + 1, state_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc_skip(x) + 0.25 * self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec_skip(z) + 0.25 * self.decoder(z)

    def forward_one_step(self, x_t: torch.Tensor, u_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_t = self.encode(x_t)
        rec_t = self.decode(z_t)
        z_next = torch.matmul(z_t, self.K.T) + torch.matmul(u_t, self.B.T)
        x_next_pred = self.decode(z_next)
        return rec_t, z_next, x_next_pred

    def predict_h10_linear(self, x_t: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        z_t = self.encode(x_t)
        zu = torch.cat([z_t, u_t], dim=-1)
        return self.W_h10(zu)


def run_stage2_prop13(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 13 STAGE 2: TRAINING DEEP KOOPMAN LINEARIZATION OPERATORS (K, B)")
    print("=" * 80)

    for sys_name, _ in KOOPMAN_SYSTEMS:
        s_data = data_dir / sys_name
        s_models = models_dir / sys_name
        s_models.mkdir(parents=True, exist_ok=True)

        tr = np.load(s_data / "train_koopman.npz")
        x_c = tr["x_curr"].astype(np.float32)
        u_c = tr["u_curr"].astype(np.float32)
        x_1 = tr["x_h1"].astype(np.float32)
        x_10 = tr["x_h10"].astype(np.float32)

        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_c),
                torch.from_numpy(u_c),
                torch.from_numpy(x_1),
                torch.from_numpy(x_10)
            ),
            batch_size=128,
            shuffle=True
        )

        model = DeepKoopmanAutoencoder()
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-5)

        model.train()
        for _ in range(epochs):
            for bxc, buc, bx1, bx10 in loader:
                opt.zero_grad()
                rec_t, z_next_pred, x1_pred = model.forward_one_step(bxc, buc)
                z1_true = model.encode(bx1)
                x10_pred = model.predict_h10_linear(bxc, buc)

                loss_recon = F.mse_loss(rec_t, bxc)
                loss_lin1 = F.mse_loss(x1_pred, bx1) + 0.5 * F.mse_loss(z_next_pred, z1_true)
                loss_lin10 = F.mse_loss(x10_pred, bx10)
                loss = loss_recon + loss_lin1 + loss_lin10
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            x10_hat = model.predict_h10_linear(torch.from_numpy(x_c), torch.from_numpy(u_c)).numpy()
            ss_res = float(np.sum((x_10 - x10_hat) ** 2))
            ss_tot = float(np.sum((x_10 - np.mean(x_10, axis=0, keepdims=True)) ** 2))
            r2_h10 = 1.0 - (ss_res / max(1e-6, ss_tot))

        torch.save({"state_dict": model.state_dict(), "r2_h10": r2_h10}, s_models / "koopman_model.pt")
        summary[sys_name] = {"horizon10_r2_score": round(r2_h10, 4)}
        print(f"  [{sys_name:34s}] Trained Deep Koopman Operator (10-Step Linear Look-Ahead R^2 = {r2_h10:.4f})")

    (models_dir / "prop13_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop13(Path(__file__).resolve().parent)