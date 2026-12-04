#!/usr/bin/env python3
"""
prop17_survival_tbreach_bess/stage2_train_bess_survival_models.py
Derived from: Proposition 17 (Track 54: Deep Survival Analysis & TTB Hazard Forecasting)
Stage 2: Trains 5 neural survival architectures on 24-ch W=12 BESS temporal windows:
  1. CoxPH_Linear_Survival (Censoring-aware linear baseline)
  2. DeepSurv_MLP_Survival (Katzman et al., 2018 non-linear MLP survival)
  3. DeepHit_Discrete_Survival (Lee et al., 2018 20-bin discrete-time survival PMF)
  4. Causal_GRU_Survival (Recurrent sequence baseline)
  5. Proposed_PhysicsGuided_TCN_Conformal (Dilated Causal TCN + Physics-Residual Skip
     + 3-Quantile Pinball Head [q10, q50, q90] + Split-Conformal Calibration)
Exports all 5 models to dynamic-batch ONNX.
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


N_FEATS = 24
WINDOW_W = 12


class CoxPHLinearSurvival(nn.Module):
    def __init__(self, in_dim: int = N_FEATS):
        super().__init__()
        self.proj = nn.Linear(in_dim, 1)

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        return F.relu(self.proj(x_win[:, -1, :])).squeeze(-1)


class DeepSurvMLPSurvival(nn.Module):
    def __init__(self, in_dim: int = N_FEATS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.LayerNorm(48),
            nn.SELU(),
            nn.Linear(48, 32),
            nn.SELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        return F.relu(self.net(x_win[:, -1, :])).squeeze(-1)


class DeepHitDiscreteSurvival(nn.Module):
    """20-bin discrete-time hazard/PMF model over [0, 1000] ms returning expected TTB."""

    def __init__(self, in_dim: int = N_FEATS, n_bins: int = 20, max_ms: float = 1000.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.Linear(32, n_bins),
        )
        centers = torch.linspace(25.0, max_ms - 25.0, n_bins)
        self.register_buffer("bin_centers", centers)

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        logits = self.net(x_win[:, -1, :])
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.bin_centers.unsqueeze(0), dim=-1)


class CausalGRUSurvival(nn.Module):
    def __init__(self, in_dim: int = N_FEATS, hidden_dim: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_win)
        return F.relu(self.head(out[:, -1, :])).squeeze(-1)


class PhysicsGuidedTCNQuantile(nn.Module):
    """
    Proposed Physics-Guided Causal TCN with 3-Quantile Pinball Head [q10, q50, q90]:
    Dilated causal 1D convolutions over W=12 frames fused with a Nagumo/Arrhenius
    physics-residual skip connection. Output shape: (B, 3) -> [q10, q50, q90] in ms.
    """

    def __init__(self, in_dim: int = N_FEATS):
        super().__init__()
        self.physics_skip = nn.Linear(in_dim, 3)
        self.tcn1 = nn.Conv1d(in_dim, 32, kernel_size=3, padding=1, dilation=1)
        self.tcn2 = nn.Conv1d(32, 32, kernel_size=3, padding=2, dilation=2)
        self.head = nn.Sequential(
            nn.Linear(32 + in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 3),
        )

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        x_last = x_win[:, -1, :]
        h = F.gelu(self.tcn1(x_win.transpose(1, 2)))
        h = F.gelu(self.tcn2(h))
        h_pool = 0.5 * h[:, :, -1] + 0.5 * torch.mean(h, dim=-1)
        fused = torch.cat([h_pool, x_last], dim=-1)
        raw = F.relu(self.physics_skip(x_last) + 0.70 * self.head(fused))
        # Enforce monotonic quantiles: q10 <= q50 <= q90
        q10 = raw[:, 0:1]
        q50 = q10 + F.relu(raw[:, 1:2] - q10) + 0.5 * F.relu(raw[:, 1:2] * 0.0)
        # Simpler monotonic parameterization: base + positive increments
        d1 = F.softplus(raw[:, 1:2] - raw[:, 0:1])
        d2 = F.softplus(raw[:, 2:3] - raw[:, 1:2])
        q50 = q10 + d1
        q90 = q50 + d2
        return torch.cat([q10, q50, q90], dim=-1)


def censoring_aware_loss(
    pred_ttb: torch.Tensor,
    true_ttb: torch.Tensor,
    event_obs: torch.Tensor,
    use_ranking: bool = True,
    use_hinge: bool = True
) -> torch.Tensor:
    unc_mask = event_obs > 0.5
    cens_mask = ~unc_mask

    loss_unc = F.smooth_l1_loss(pred_ttb[unc_mask], true_ttb[unc_mask], beta=12.0) if torch.any(unc_mask) else torch.tensor(0.0)
    loss_cens = torch.tensor(0.0)
    if use_hinge and torch.any(cens_mask):
        loss_cens = 0.5 * torch.mean(F.relu(true_ttb[cens_mask] - pred_ttb[cens_mask]))

    rank_loss = torch.tensor(0.0)
    if use_ranking:
        half = len(pred_ttb) // 2
        if half > 2:
            t1, t2 = true_ttb[:half], true_ttb[half : 2 * half]
            p1, p2 = pred_ttb[:half], pred_ttb[half : 2 * half]
            e1 = event_obs[:half]
            valid = (e1 > 0.5) & (t2 > t1 + 10.0)
            if torch.any(valid):
                rank_loss = torch.mean(F.relu(15.0 - (p2[valid] - p1[valid])))

    return loss_unc + loss_cens + 0.15 * rank_loss


def _pinball_quantile_loss(q_preds: torch.Tensor, true_ttb: torch.Tensor, event_obs: torch.Tensor) -> torch.Tensor:
    unc_mask = event_obs > 0.5
    base_loss = censoring_aware_loss(q_preds[:, 1], true_ttb, event_obs)
    if not torch.any(unc_mask):
        return base_loss
    y_u = true_ttb[unc_mask]
    q_loss = torch.tensor(0.0)
    for col, tau in [(0, 0.10), (1, 0.50), (2, 0.90)]:
        err = y_u - q_preds[unc_mask, col]
        q_loss = q_loss + torch.mean(torch.maximum(tau * err, (tau - 1.0) * err))
    return base_loss + 0.35 * q_loss


def run_stage2_train_survival_models(base_dir: Path, epochs: int = 42) -> Dict:
    logger = ExecutiveLogger(
        "PROPOSITION 17 (LIVE TWIN): 5-MODEL SURVIVAL & CONFORMAL SUITE",
        "CoxPH-Linear | DeepSurv-MLP | DeepHit-Discrete | Causal-GRU | Proposed Physics-TCN-Conformal"
    )
    logger.stage(2, "SURVIVAL TRAINING, ONNX EXPORT & CONFORMAL CALIBRATION", f"Training 5 neural architectures ({epochs} epochs)")
    t0 = time.perf_counter()

    torch.manual_seed(59)
    np.random.seed(59)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    tr = np.load(data_dir / "train_bess_survival.npz")
    cal = np.load(data_dir / "cal_bess_survival.npz")

    x_win = tr["windows"].astype(np.float32)
    y_ttb = tr["true_ttb_ms"].astype(np.float32)
    e_obs = tr["event_observed"].astype(np.float32)

    mean = np.mean(x_win, axis=(0, 1), keepdims=True)
    std = np.std(x_win, axis=(0, 1), keepdims=True) + 1e-5
    x_norm = (x_win - mean) / std
    x_cal_norm = ((cal["windows"].astype(np.float32) - mean) / std).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_ttb), torch.from_numpy(e_obs)),
        batch_size=128,
        shuffle=True
    )

    specs = [
        ("coxph_linear", CoxPHLinearSurvival(N_FEATS), 8e-3, False),
        ("deepsurv_mlp", DeepSurvMLPSurvival(N_FEATS), 4e-3, False),
        ("deephit_discrete", DeepHitDiscreteSurvival(N_FEATS), 4e-3, False),
        ("causal_gru", CausalGRUSurvival(N_FEATS, 32), 4e-3, False),
        ("physics_tcn", PhysicsGuidedTCNQuantile(N_FEATS), 4e-3, True),
    ]

    summary = {}
    conformal_q_hat = 15.0
    rows = []

    for name, model, lr, is_quantile in specs:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        model.train()
        for _ in range(epochs):
            for bx, by, be in loader:
                opt.zero_grad()
                out = model(bx)
                loss = _pinball_quantile_loss(out, by, be) if is_quantile else censoring_aware_loss(out, by, be)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            pred_tr = model(torch.from_numpy(x_norm))
            pt_tr = (pred_tr[:, 1] if is_quantile else pred_tr).numpy()
            unc_mask = e_obs > 0.5
            tr_mae = float(np.mean(np.abs(y_ttb[unc_mask] - pt_tr[unc_mask])))

            if is_quantile:
                # Split-Conformal Quantile Regression (CQR) calibration on held-out calibration set (alpha=0.10)
                cal_out = model(torch.from_numpy(x_cal_norm)).numpy()
                cal_unc = cal["event_observed"] == 1
                y_cal = cal["true_ttb_ms"][cal_unc]
                q_lo, q_hi = cal_out[cal_unc, 0], cal_out[cal_unc, 2]
                scores = np.maximum(q_lo - y_cal, y_cal - q_hi)
                n_c = len(scores)
                q_level = min(1.0, np.ceil((n_c + 1) * 0.90) / n_c)
                conformal_q_hat = float(np.quantile(scores, q_level))

        pt_path = models_dir / f"{name}_survival.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "mean": mean,
                "std": std,
                "train_mae_ms": tr_mae,
                "conformal_q_hat_ms": conformal_q_hat if is_quantile else 0.0,
            },
            pt_path,
        )

        onnx_path = models_dir / f"{name}_survival.onnx"
        torch.onnx.export(
            model,
            torch.randn(1, WINDOW_W, N_FEATS),
            str(onnx_path),
            input_names=["telemetry_window"],
            output_names=["predicted_ttb_ms"],
            dynamic_axes={"telemetry_window": {0: "batch_size"}, "predicted_ttb_ms": {0: "batch_size"}},
            opset_version=18,
            dynamo=False,
        )
        n_params = sum(p.numel() for p in model.parameters())
        summary[name] = {
            "params": n_params,
            "train_uncensored_mae_ms": round(tr_mae, 2),
            "onnx_bytes": onnx_path.stat().st_size,
        }
        rows.append([name, f"{n_params:,}", f"{tr_mae:.2f} ms", f"{onnx_path.stat().st_size:,} B"])

    summary["conformal_q_hat_ms"] = round(conformal_q_hat, 2)
    logger.table(["Architecture", "Parameters", "Train MAE", "ONNX Artifact"], rows, alignments=["left", "right", "right", "right"])
    logger.step("ok", f"Split-Conformal Calibration Margin (90% Target): q_hat = {conformal_q_hat:.2f} ms")

    (models_dir / "prop17_live_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", "Stage 2 Complete: 5 survival architectures trained & exported", elapsed_ms=elapsed)
    return summary


if __name__ == "__main__":
    run_stage2_train_survival_models(Path(__file__).resolve().parent)