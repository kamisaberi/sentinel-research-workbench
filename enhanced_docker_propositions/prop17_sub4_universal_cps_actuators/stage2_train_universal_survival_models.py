#!/usr/bin/env python3
"""
prop17_sub4_universal_cps_actuators/stage2_train_universal_survival_models.py
Subject #4 (Proposition 17 / Track 54): Universal Multi-Domain Heavy-Machinery & CPS Actuator Guard
Stage 2: Trains 5 neural survival architectures on 24-ch W=12 universal RK4 windows and exports ONNX.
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
        self.net = nn.Sequential(nn.Linear(in_dim, 48), nn.LayerNorm(48), nn.SELU(), nn.Linear(48, 32), nn.SELU(), nn.Linear(32, 1))

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        return F.relu(self.net(x_win[:, -1, :])).squeeze(-1)


class DeepHitDiscreteSurvival(nn.Module):
    def __init__(self, in_dim: int = N_FEATS, n_bins: int = 20, max_ms: float = 1000.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 32), nn.GELU(), nn.Linear(32, n_bins))
        self.register_buffer("bin_centers", torch.linspace(25.0, max_ms - 25.0, n_bins))

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.net(x_win[:, -1, :]), dim=-1)
        return torch.sum(probs * self.bin_centers.unsqueeze(0), dim=-1)


class CausalGRUSurvival(nn.Module):
    def __init__(self, in_dim: int = N_FEATS, hidden_dim: int = 32):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_win)
        return F.relu(self.head(out[:, -1, :])).squeeze(-1)


class PhysicsGuidedTCNQuantile(nn.Module):
    def __init__(self, in_dim: int = N_FEATS):
        super().__init__()
        self.physics_skip = nn.Linear(in_dim, 3)
        self.tcn1 = nn.Conv1d(in_dim, 32, kernel_size=3, padding=1, dilation=1)
        self.tcn2 = nn.Conv1d(32, 32, kernel_size=3, padding=2, dilation=2)
        self.head = nn.Sequential(nn.Linear(32 + in_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 3))

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        x_last = x_win[:, -1, :]
        h = F.gelu(self.tcn2(F.gelu(self.tcn1(x_win.transpose(1, 2)))))
        h_pool = 0.5 * h[:, :, -1] + 0.5 * torch.mean(h, dim=-1)
        raw = F.relu(self.physics_skip(x_last) + 0.70 * self.head(torch.cat([h_pool, x_last], dim=-1)))
        q10 = raw[:, 0:1]
        d1 = F.softplus(raw[:, 1:2] - raw[:, 0:1])
        d2 = F.softplus(raw[:, 2:3] - raw[:, 1:2])
        return torch.cat([q10, q10 + d1, q10 + d1 + d2], dim=-1)


def censoring_aware_loss(pred_ttb, true_ttb, event_obs, use_ranking=True, use_hinge=True):
    unc_mask = event_obs > 0.5
    cens_mask = ~unc_mask
    loss_unc = F.smooth_l1_loss(pred_ttb[unc_mask], true_ttb[unc_mask], beta=12.0) if torch.any(unc_mask) else torch.tensor(0.0)
    loss_cens = 0.5 * torch.mean(F.relu(true_ttb[cens_mask] - pred_ttb[cens_mask])) if (use_hinge and torch.any(cens_mask)) else torch.tensor(0.0)
    rank_loss = torch.tensor(0.0)
    if use_ranking and len(pred_ttb) // 2 > 2:
        half = len(pred_ttb) // 2
        t1, t2 = true_ttb[:half], true_ttb[half : 2 * half]
        p1, p2 = pred_ttb[:half], pred_ttb[half : 2 * half]
        valid = (event_obs[:half] > 0.5) & (t2 > t1 + 10.0)
        if torch.any(valid):
            rank_loss = torch.mean(F.relu(15.0 - (p2[valid] - p1[valid])))
    return loss_unc + loss_cens + 0.15 * rank_loss


def _pinball_quantile_loss(q_preds, true_ttb, event_obs):
    unc_mask = event_obs > 0.5
    base_loss = censoring_aware_loss(q_preds[:, 1], true_ttb, event_obs)
    if not torch.any(unc_mask):
        return base_loss
    y_u = true_ttb[unc_mask]
    q_loss = sum(
        torch.mean(torch.maximum(tau * (y_u - q_preds[unc_mask, col]), (tau - 1.0) * (y_u - q_preds[unc_mask, col])))
        for col, tau in [(0, 0.10), (1, 0.50), (2, 0.90)]
    )
    return base_loss + 0.35 * q_loss


def run_stage2_train_universal_models(base_dir: Path, epochs: int = 42) -> Dict:
    logger = ExecutiveLogger(
        "PROP 17 SUBJECT #4: UNIVERSAL CPS SURVIVAL & CONFORMAL SUITE",
        "CoxPH | DeepSurv | DeepHit | Causal-GRU | Proposed Universal RK4-TCN"
    )
    logger.stage(2, "SURVIVAL TRAINING, ONNX EXPORT & CQR CALIBRATION", f"Training 5 neural models ({epochs} epochs)")
    t0 = time.perf_counter()

    torch.manual_seed(63)
    np.random.seed(63)

    data_dir, models_dir = base_dir / "data", base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    tr = np.load(data_dir / "train_universal_survival.npz")
    cal = np.load(data_dir / "cal_universal_survival.npz")
    x_win, y_ttb, e_obs = tr["windows"].astype(np.float32), tr["true_ttb_ms"].astype(np.float32), tr["event_observed"].astype(np.float32)

    mean = np.mean(x_win, axis=(0, 1), keepdims=True)
    std = np.std(x_win, axis=(0, 1), keepdims=True) + 1e-5
    x_norm = (x_win - mean) / std
    x_cal_norm = ((cal["windows"].astype(np.float32) - mean) / std).astype(np.float32)

    loader = DataLoader(TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_ttb), torch.from_numpy(e_obs)), batch_size=128, shuffle=True)
    specs = [
        ("coxph_linear", CoxPHLinearSurvival(N_FEATS), 8e-3, False),
        ("deepsurv_mlp", DeepSurvMLPSurvival(N_FEATS), 4e-3, False),
        ("deephit_discrete", DeepHitDiscreteSurvival(N_FEATS), 4e-3, False),
        ("causal_gru", CausalGRUSurvival(N_FEATS, 32), 4e-3, False),
        ("physics_tcn", PhysicsGuidedTCNQuantile(N_FEATS), 4e-3, True),
    ]

    summary, rows, conformal_q_hat = {}, [], 15.0
    for name, model, lr, is_q in specs:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        model.train()
        for _ in range(epochs):
            for bx, by, be in loader:
                opt.zero_grad()
                out = model(bx)
                loss = _pinball_quantile_loss(out, by, be) if is_q else censoring_aware_loss(out, by, be)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            pred_tr = model(torch.from_numpy(x_norm))
            pt_tr = (pred_tr[:, 1] if is_q else pred_tr).numpy()
            unc_mask = e_obs > 0.5
            tr_mae = float(np.mean(np.abs(y_ttb[unc_mask] - pt_tr[unc_mask])))
            if is_q:
                cal_out = model(torch.from_numpy(x_cal_norm)).numpy()
                cal_unc = cal["event_observed"] == 1
                y_cal = cal["true_ttb_ms"][cal_unc]
                scores = np.maximum(cal_out[cal_unc, 0] - y_cal, y_cal - cal_out[cal_unc, 2])
                conformal_q_hat = float(np.quantile(scores, min(1.0, np.ceil((len(scores) + 1) * 0.90) / len(scores))))

        torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "train_mae_ms": tr_mae, "conformal_q_hat_ms": conformal_q_hat if is_q else 0.0}, models_dir / f"{name}_survival.pt")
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
        summary[name] = {"params": n_params, "train_uncensored_mae_ms": round(tr_mae, 2), "onnx_bytes": onnx_path.stat().st_size}
        rows.append([name, f"{n_params:,}", f"{tr_mae:.2f} ms", f"{onnx_path.stat().st_size:,} B"])

    summary["conformal_q_hat_ms"] = round(conformal_q_hat, 2)
    logger.table(["Architecture", "Parameters", "Train MAE", "ONNX Artifact"], rows, alignments=["left", "right", "right", "right"])
    (models_dir / "prop17_sub4_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.step("ok", f"Stage 2 Complete: CQR q_hat = {conformal_q_hat:.2f} ms", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    return summary


if __name__ == "__main__":
    run_stage2_train_universal_models(Path(__file__).resolve().parent)