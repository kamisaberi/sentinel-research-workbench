#!/usr/bin/env python3
"""
prop16_cbf_gated_test_time_training/stage2_train_base_regime_autoencoders.py
Stage 2: Trains the Base Deep Autoencoder on Regime 1 (Cold Startup) for each domain.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop16_cbf_gated_test_time_training.stage1_generate_multiregime_plant_streams import DOMAINS
from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder


def run_stage2_prop16(base_dir: Path, epochs: int = 30) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 16 STAGE 2: TRAINING BASE REGIME-1 DEEP AUTOENCODERS (5 DOMAINS)")
    print("=" * 80)

    for dom in DOMAINS:
        d_data = data_dir / dom
        d_models = models_dir / dom
        d_models.mkdir(parents=True, exist_ok=True)

        x_tr = np.load(d_data / "multiregime_streams.npz")["x_train"].astype(np.float32)
        mean = np.mean(x_tr, axis=0, keepdims=True)
        std = np.std(x_tr, axis=0, keepdims=True) + 1e-5
        x_norm = (x_tr - mean) / std

        model = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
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
            mse = np.mean((x_norm - rec) ** 2, axis=1)
        tau_base = float(np.percentile(mse, 99.5)) * 2.2

        torch.save(
            {"state_dict": model.state_dict(), "mean": mean, "std": std, "tau_base": tau_base},
            d_models / "ttt_base_ae.pt"
        )
        summary[dom] = {"tau_base": round(tau_base, 5)}
        print(f"  [{dom.upper():9s}] Trained Base Regime-1 Autoencoder (tau_base = {tau_base:.5f})")

    (models_dir / "prop16_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop16(Path(__file__).resolve().parent)