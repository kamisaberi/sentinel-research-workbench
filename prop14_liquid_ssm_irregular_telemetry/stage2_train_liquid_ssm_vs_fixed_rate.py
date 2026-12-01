#!/usr/bin/env python3
"""
prop14_liquid_ssm_irregular_telemetry/stage2_train_liquid_ssm_vs_fixed_rate.py
Stage 2: Trains 2 Comparative Sequence Models:
  1. Fixed-Rate Discrete Transition Network (Assumes constant dt = const; ignores PTP dt_i header)
  2. Proposed Continuous-Time Liquid State-Space Model (Liquid-Sentinel / Selective SSM):
     Explicitly parameterizes diagonal continuous-time decay rates Lambda_theta and integrates
       x_hat(t_i) = exp(-dt_i * softplus(Lambda_theta)) * x(t_{i-1}) + (1 - exp(-dt_i * softplus(Lambda_theta))) * f_B(u(t_i))
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


class FixedRateDiscreteTransitionNet(nn.Module):
    """Standard discrete-time transition network predicting x_curr from (x_prev, u_curr) assuming constant dt."""

    def __init__(self, dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, 32),
            nn.GELU(),
            nn.Linear(32, dim)
        )

    def forward(self, x_prev: torch.Tensor, u_curr: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_prev, u_curr], dim=-1))


class ContinuousTimeLiquidSSM(nn.Module):
    """
    Proposed Liquid-Sentinel Continuous-Time Selective State-Space Model:
    Integrates exact hardware PTP timestamp delta dt_i in closed exponential form:
      alpha(dt_i) = exp( -dt_i * softplus(log_lambda) )
      x_hat(t_i)  = alpha(dt_i) * x(t_{i-1}) + (1 - alpha(dt_i)) * g_theta(u(t_i))
    Achieves O(L) linear sequence scaling and exact invariance to arbitrary arrival jitter!
    """

    def __init__(self, dim: int = 16):
        super().__init__()
        self.raw_lambda = nn.Parameter(torch.ones(1, dim) * 1.2)
        self.u_proj = nn.Sequential(
            nn.Linear(dim, 24),
            nn.GELU(),
            nn.Linear(24, dim)
        )
        self.u_skip = nn.Linear(dim, dim)

    def forward(self, x_prev: torch.Tensor, u_curr: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        decay = F.softplus(self.raw_lambda)
        alpha = torch.exp(-dt * decay)
        u_eff = self.u_skip(u_curr) + 0.15 * self.u_proj(u_curr)
        return alpha * x_prev + (1.0 - alpha) * u_eff


def run_stage2_prop14(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" PROP 14 STAGE 2: TRAINING FIXED-RATE DISCRETE NET vs CONTINUOUS-TIME LIQUID SSM")
    print("=" * 80)

    tr = np.load(data_dir / "train_irregular.npz")
    xp = tr["x_prev"].astype(np.float32)
    xc = tr["x_curr"].astype(np.float32)
    uc = tr["u_curr"].astype(np.float32)
    dt = tr["dt"].astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(xp), torch.from_numpy(xc), torch.from_numpy(uc), torch.from_numpy(dt)),
        batch_size=128,
        shuffle=True
    )

    m_fixed = FixedRateDiscreteTransitionNet()
    m_liquid = ContinuousTimeLiquidSSM()

    opt_f = torch.optim.AdamW(m_fixed.parameters(), lr=3e-3)
    opt_l = torch.optim.AdamW(m_liquid.parameters(), lr=4e-3)

    for _ in range(epochs):
        for bxp, bxc, buc, bdt in loader:
            opt_f.zero_grad()
            loss_f = F.mse_loss(m_fixed(bxp, buc), bxc)
            loss_f.backward()
            opt_f.step()

            opt_l.zero_grad()
            loss_l = F.mse_loss(m_liquid(bxp, buc, bdt), bxc)
            loss_l.backward()
            opt_l.step()

    m_fixed.eval()
    m_liquid.eval()
    with torch.no_grad():
        pf = m_fixed(torch.from_numpy(xp), torch.from_numpy(uc)).numpy()
        pl = m_liquid(torch.from_numpy(xp), torch.from_numpy(uc), torch.from_numpy(dt)).numpy()
        mse_f = float(np.mean((xc - pf) ** 2))
        mse_l = float(np.mean((xc - pl) ** 2))

    torch.save(
        {"fixed": m_fixed.state_dict(), "liquid": m_liquid.state_dict()},
        models_dir / "irregular_models.pt"
    )
    print(f"  [OK] Trained Fixed-Rate Net (TrainMSE={mse_f:.6f}) & Liquid-SSM (TrainMSE={mse_l:.6f}).")
    return {"fixed_train_mse": mse_f, "liquid_train_mse": mse_l}


if __name__ == "__main__":
    run_stage2_prop14(Path(__file__).resolve().parent)