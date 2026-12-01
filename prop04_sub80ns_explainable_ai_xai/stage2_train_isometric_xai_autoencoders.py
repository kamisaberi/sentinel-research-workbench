#!/usr/bin/env python3
"""
prop04_sub80ns_explainable_ai_xai/stage2_train_isometric_xai_autoencoders.py
Stage 2: Trains Isometric Feature-Preserving Deep Autoencoders across all 5 domains
and calibrates per-channel baseline residual standard deviations sigma_baseline for <80 ns XAI.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


def run_stage2_prop04(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 04 STAGE 2: TRAINING ISOMETRIC XAI AUTOENCODERS & RESIDUAL CALIBRATION")
    print("=" * 80)

    for dom in DOMAINS:
        train_npz = np.load(data_dir / dom / "train_clean.npz")
        x_raw = train_npz["features"].astype(np.float32)
        mean = np.mean(x_raw, axis=0, keepdims=True)
        std = np.std(x_raw, axis=0, keepdims=True) + 1e-5
        x_norm = (x_raw - mean) / std

        model = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=8)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.from_numpy(x_norm)), batch_size=128, shuffle=True)

        model.train()
        for _ in range(epochs):
            for (bx,) in loader:
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(bx), bx)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            rec = model(torch.from_numpy(x_norm)).numpy()
            raw_residuals = np.abs(x_norm - rec)
            sigma_res = np.std(raw_residuals, axis=0, keepdims=True) + 1e-4

        dom_m = models_dir / dom
        dom_m.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": model.state_dict(), "mean": mean, "std": std, "sigma_res": sigma_res},
            dom_m / "xai_ae.pt"
        )
        summary[dom] = {"mean_residual_sigma": round(float(np.mean(sigma_res)), 5)}
        print(f"  [{dom.upper():9s}] Isometric XAI Autoencoder Trained (Mean Residual Sigma = {np.mean(sigma_res):.5f})")

    (models_dir / "prop04_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop04(Path(__file__).resolve().parent)