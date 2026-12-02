#!/usr/bin/env python3
"""
prop17_deep_survival_ttb_hazard/stage2_train_deep_survival_hazard_nets.py
Stage 2: Trains the Deep Cyber-Physical Survival & Time-to-Barrier-Breach (TTB) Forecaster
and exports ONNX models across all 5 domains.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from prop17_deep_survival_ttb_hazard.stage1_generate_ttb_ramp_trajectories import DOMAINS


class DeepSurvivalTTBForecaster(nn.Module):
    """Deep Hazard & Time-to-Barrier-Breach Forecaster predicting TTB(x_t) in milliseconds."""

    def __init__(self, in_dim: int = 16):
        super().__init__()
        self.lin_skip = nn.Linear(in_dim, 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 24),
            nn.GELU(),
            nn.Linear(24, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.lin_skip(x) + 0.35 * self.net(x)
        return F.relu(out).squeeze(-1)


def run_stage2_prop17(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 17 STAGE 2: TRAINING DEEP SURVIVAL & TTB HAZARD FORECASTERS (5 DOMAINS)")
    print("=" * 80)

    for dom in DOMAINS:
        d_data = data_dir / dom
        d_models = models_dir / dom
        d_models.mkdir(parents=True, exist_ok=True)

        tr = np.load(d_data / "train_ttb.npz")
        x_tr = tr["features"].astype(np.float32)
        y_ttb = tr["true_ttb_ms"].astype(np.float32)

        mean = np.mean(x_tr, axis=0, keepdims=True)
        std = np.std(x_tr, axis=0, keepdims=True) + 1e-5
        x_norm = (x_tr - mean) / std

        loader = DataLoader(
            TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_ttb)),
            batch_size=128,
            shuffle=True
        )

        model = DeepSurvivalTTBForecaster(in_dim=16)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-5)

        model.train()
        for _ in range(epochs):
            for bx, by in loader:
                opt.zero_grad()
                pred = model(bx)
                loss = F.smooth_l1_loss(pred, by)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            pred_tr = model(torch.from_numpy(x_norm)).numpy()
            mae_ms = float(np.mean(np.abs(y_ttb - pred_tr)))

        torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "train_mae_ms": mae_ms}, d_models / "ttb_net.pt")
        torch.onnx.export(
            model,
            torch.randn(1, 16),
            str(d_models / f"{dom}_ttb_hazard.onnx"),
            input_names=["telemetry_input"],
            output_names=["predicted_ttb_ms"],
            opset_version=17,
            dynamo=False
        )
        summary[dom] = {"train_mae_ms": round(mae_ms, 2)}
        print(f"  [{dom.upper():9s}] Trained Deep Survival TTB Forecaster (Train MAE = {mae_ms:.2f} ms)")

    (models_dir / "prop17_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop17(Path(__file__).resolve().parent)