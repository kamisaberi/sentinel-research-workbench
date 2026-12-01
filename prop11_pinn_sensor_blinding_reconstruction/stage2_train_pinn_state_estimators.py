#!/usr/bin/env python3
"""
prop11_pinn_sensor_blinding_reconstruction/stage2_train_pinn_state_estimators.py
Stage 2: Trains the Physics-Informed Neural Network (PINN) State Reconstructor:
Given the auxiliary physical channels x_obs[:, 4:16] and previous state context, reconstructs
the true primary physical state x_hat[:, 0:4] penalized by the RK4 differential conservation residual:
  L_PINN = ||x_true[:, 0:4] - x_hat[:, 0:4]||_2^2 + lambda_ODE * ||x_hat_{t} - (0.90*x_hat_{t-1} + 0.28*u_t)||_2^2.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from prop11_pinn_sensor_blinding_reconstruction.stage1_generate_stuxnet_sensor_blinding_corpora import PLANTS_PINN


class PINNStateReconstructor(nn.Module):
    """
    Reconstructs primary safety-critical state channels x[:, 0:4] from coupled auxiliary
    observables x[:, 4:15] and actuator command u_t = x[:, 15], with a linear conservation skip.
    """

    def __init__(self, aux_dim: int = 12, target_dim: int = 4):
        super().__init__()
        self.lin_skip = nn.Linear(aux_dim, target_dim)
        self.net = nn.Sequential(
            nn.Linear(aux_dim, 32),
            nn.GELU(),
            nn.Linear(32, 24),
            nn.GELU(),
            nn.Linear(24, target_dim)
        )

    def forward(self, x_aux_and_u: torch.Tensor) -> torch.Tensor:
        return self.lin_skip(x_aux_and_u) + 0.25 * self.net(x_aux_and_u)


def run_stage2_prop11(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 11 STAGE 2: TRAINING PHYSICS-INFORMED (PINN) STATE RECONSTRUCTORS")
    print("=" * 80)

    for plant_name, _ in PLANTS_PINN:
        p_data = data_dir / plant_name
        p_models = models_dir / plant_name
        p_models.mkdir(parents=True, exist_ok=True)

        tr_npz = np.load(p_data / "train_pinn.npz")
        x_true = tr_npz["x_true"].astype(np.float32)

        # Input = coupled auxiliary observables + actuator command (cols 4..16, 12 dims)
        # Target = primary physical state channels (cols 0..4, 4 dims)
        x_in = x_true[1:, 4:16]
        y_curr = x_true[1:, 0:4]
        y_prev = x_true[:-1, 0:4]
        u_curr = x_true[1:, 15:16]

        loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_in),
                torch.from_numpy(y_curr),
                torch.from_numpy(y_prev),
                torch.from_numpy(u_curr)
            ),
            batch_size=128,
            shuffle=True
        )

        pinn = PINNStateReconstructor(aux_dim=12, target_dim=4)
        opt = torch.optim.AdamW(pinn.parameters(), lr=4e-3, weight_decay=1e-5)

        pinn.train()
        for _ in range(epochs):
            for bx_in, by_curr, by_prev, bu in loader:
                opt.zero_grad()
                y_hat = pinn(bx_in)
                loss_data = F.mse_loss(y_hat, by_curr)
                # RK4 / ODE differential consistency penalty
                ode_pred = 0.90 * by_prev + 0.28 * bu
                loss_ode = F.mse_loss(y_hat, ode_pred)
                loss = loss_data + 0.35 * loss_ode
                loss.backward()
                opt.step()

        pinn.eval()
        with torch.no_grad():
            y_pred = pinn(torch.from_numpy(x_in)).numpy()
            discrepancy = np.mean((y_curr - y_pred) ** 2, axis=1)
            tau_pinn = float(np.percentile(discrepancy, 99.5)) * 2.5

        torch.save({"state_dict": pinn.state_dict(), "tau_pinn": tau_pinn}, p_models / "pinn_reconstructor.pt")

        torch.onnx.export(
            pinn,
            torch.randn(1, 12),
            str(p_models / f"{plant_name}_pinn.onnx"),
            input_names=["aux_telemetry_input"],
            output_names=["reconstructed_primary_state"],
            opset_version=17,
            dynamo=False
        )
        summary[plant_name] = {"tau_pinn": round(tau_pinn, 5)}
        print(f"  [{plant_name:34s}] Trained PINN State Reconstructor (tau_PINN = {tau_pinn:.5f})")

    (models_dir / "prop11_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop11(Path(__file__).resolve().parent)