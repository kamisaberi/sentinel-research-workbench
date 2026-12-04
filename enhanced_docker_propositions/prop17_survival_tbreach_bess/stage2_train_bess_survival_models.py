#!/usr/bin/env python3
"""
prop17_survival_tbreach_bess/stage2_train_bess_survival_models.py
Derived from: Proposition 17 (Track 54: Deep Survival Analysis & TTB Hazard Forecasting)
Stage 2: Trains 3 survival/hazard architectures on live-anchored BESS temporal windows:
  1. CoxPH_Linear_Survival (Censoring-aware linear survival baseline)
  2. Causal_GRU_Survival (Sequence GRU over W=8 causal frames)
  3. Proposed_PhysicsGuided_TCN_Survival (Causal 1D-CNN + Nagumo/Arrhenius residual skip)
Trained with censoring-aware Smooth-L1 + pairwise survival ranking margin loss; exports ONNX.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from core.terminal_logger import ExecutiveLogger


class CoxPHLinearSurvival(nn.Module):
    """Classical linear survival baseline operating on the instantaneous 16-ch frame."""

    def __init__(self, in_dim: int = 16):
        super().__init__()
        self.proj = nn.Linear(in_dim, 1)

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        x_last = x_win[:, -1, :]
        return F.relu(self.proj(x_last)).squeeze(-1)


class CausalGRUSurvival(nn.Module):
    """Recurrent GRU survival forecaster over W=8 temporal frames."""

    def __init__(self, in_dim: int = 16, hidden_dim: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_win)
        return F.relu(self.head(out[:, -1, :])).squeeze(-1)


class PhysicsGuidedTCNSurvival(nn.Module):
    """
    Proposed Lightweight Physics-Guided Causal 1D-CNN Survival Forecaster:
    Combines multi-step causal temporal convolutions over W=8 frames with a direct
    Nagumo-barrier & Arrhenius precursor residual skip connection.
    """

    def __init__(self, in_dim: int = 16):
        super().__init__()
        self.physics_skip = nn.Linear(in_dim, 1)
        self.tcn = nn.Sequential(
            nn.Conv1d(in_dim, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(24, 24, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(24 + in_dim, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, 1)
        )

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        # x_win: (B, W, 16)
        x_last = x_win[:, -1, :]
        h_seq = self.tcn(x_win.transpose(1, 2))  # (B, 24, W)
        h_pool = torch.mean(h_seq, dim=-1)       # (B, 24)
        fused = torch.cat([h_pool, x_last], dim=-1)
        out = self.physics_skip(x_last) + 0.65 * self.head(fused)
        return F.relu(out).squeeze(-1)


def _censoring_aware_survival_loss(
    pred_ttb: torch.Tensor,
    true_ttb: torch.Tensor,
    event_obs: torch.Tensor
) -> torch.Tensor:
    """
    Combines:
      1) Exact Smooth-L1 loss on uncensored breach events (event_obs == 1)
      2) Hinge survival penalty on right-censored safe episodes (pred must be >= observed safe time)
      3) Pairwise concordance ranking loss for survival ordering
    """
    uncens_mask = event_obs > 0.5
    cens_mask = ~uncens_mask

    loss_uncens = torch.tensor(0.0, device=pred_ttb.device)
    if torch.any(uncens_mask):
        loss_uncens = F.smooth_l1_loss(pred_ttb[uncens_mask], true_ttb[uncens_mask], beta=15.0)

    loss_cens = torch.tensor(0.0, device=pred_ttb.device)
    if torch.any(cens_mask):
        # Right-censored: penalize if predicted TTB falls below observed safe follow-up
        shortfall = F.relu(true_ttb[cens_mask] - pred_ttb[cens_mask])
        loss_cens = 0.5 * torch.mean(shortfall)

    # Pairwise ranking margin loss (random half-batch pairing)
    half = len(pred_ttb) // 2
    if half > 2:
        t1, t2 = true_ttb[:half], true_ttb[half : 2 * half]
        p1, p2 = pred_ttb[:half], pred_ttb[half : 2 * half]
        e1 = event_obs[:half]
        valid = (e1 > 0.5) & (t2 > t1 + 10.0)
        rank_loss = torch.mean(F.relu(15.0 - (p2[valid] - p1[valid]))) if torch.any(valid) else torch.tensor(0.0)
    else:
        rank_loss = torch.tensor(0.0)

    return loss_uncens + loss_cens + 0.15 * rank_loss


def run_stage2_train_survival_models(base_dir: Path, epochs: int = 40) -> Dict:
    logger = ExecutiveLogger(
        "PROPOSITION 17 (LIVE TWIN): SURVIVAL & HAZARD MODEL SUITE",
        "Training CoxPH-Linear, Causal-GRU, and Proposed Physics-Guided TCN (Censoring-Aware)"
    )
    logger.stage(2, "SURVIVAL MODEL TRAINING & ONNX EXPORT", f"Training 3 survival models for {epochs} epochs")
    t0 = time.perf_counter()

    torch.manual_seed(59)
    np.random.seed(59)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    tr = np.load(data_dir / "train_bess_survival.npz")
    x_win = tr["windows"].astype(np.float32)  # (N, 8, 16)
    y_ttb = tr["true_ttb_ms"].astype(np.float32)
    e_obs = tr["event_observed"].astype(np.float32)

    mean = np.mean(x_win, axis=(0, 1), keepdims=True)
    std = np.std(x_win, axis=(0, 1), keepdims=True) + 1e-5
    x_norm = (x_win - mean) / std

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_ttb), torch.from_numpy(e_obs)),
        batch_size=128,
        shuffle=True
    )

    specs = [
        ("coxph_linear", CoxPHLinearSurvival(in_dim=16), 8e-3),
        ("causal_gru", CausalGRUSurvival(in_dim=16, hidden_dim=32), 4e-3),
        ("physics_tcn", PhysicsGuidedTCNSurvival(in_dim=16), 4e-3),
    ]

    summary = {}
    for name, model, lr in specs:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        model.train()
        for _ in range(epochs):
            for bx, by, be in loader:
                opt.zero_grad()
                pred = model(bx)
                loss = _censoring_aware_survival_loss(pred, by, be)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            pred_tr = model(torch.from_numpy(x_norm)).numpy()
            unc_mask = e_obs > 0.5
            tr_mae = float(np.mean(np.abs(y_ttb[unc_mask] - pred_tr[unc_mask])))

        pt_path = models_dir / f"{name}_survival.pt"
        torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "train_mae_ms": tr_mae}, pt_path)

        onnx_path = models_dir / f"{name}_survival.onnx"
        torch.onnx.export(
            model,
            torch.randn(1, 8, 16),
            str(onnx_path),
            input_names=["telemetry_window_8x16"],
            output_names=["predicted_ttb_ms"],
            opset_version=18,
            dynamo=False
        )
        n_params = sum(p.numel() for p in model.parameters())
        summary[name] = {"params": n_params, "train_uncensored_mae_ms": round(tr_mae, 2), "onnx_bytes": onnx_path.stat().st_size}
        logger.step("ok", f"[{name:13s}] Params={n_params:5d} | Train MAE={tr_mae:6.2f}ms | ONNX={onnx_path.stat().st_size}B")

    (models_dir / "prop17_live_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", "Stage 2 Complete: All 3 survival architectures trained & exported to ONNX", elapsed_ms=elapsed)
    return summary


if __name__ == "__main__":
    run_stage2_train_survival_models(Path(__file__).resolve().parent)