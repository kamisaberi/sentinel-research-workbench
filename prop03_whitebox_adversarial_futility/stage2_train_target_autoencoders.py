#!/usr/bin/env python3
"""
prop03_whitebox_adversarial_futility/stage2_train_target_autoencoders.py
Stage 2: Trains differentiable PyTorch Deep Autoencoders across all 5 domains
and exports both PyTorch weights (.pt for white-box gradient readout) and ONNX (.onnx).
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


def run_stage2_prop03(base_dir: Path, epochs: int = 30) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 03 STAGE 2: TRAINING WHITE-BOX TARGET AUTOENCODERS (5 DOMAINS)")
    print("=" * 80)

    for dom in DOMAINS:
        train_npz = np.load(data_dir / dom / "train_clean.npz")
        x_raw = train_npz["features"].astype(np.float32)
        mean = np.mean(x_raw, axis=0, keepdims=True)
        std = np.std(x_raw, axis=0, keepdims=True) + 1e-5
        x_norm = (x_raw - mean) / std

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
        tau_ae = float(np.percentile(mse, 98.8))

        dom_m = models_dir / dom
        dom_m.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "tau_ae": tau_ae}, dom_m / "target_ae.pt")

        torch.onnx.export(
            model,
            torch.randn(1, 16),
            str(dom_m / f"{dom}_target.onnx"),
            input_names=["telemetry_input"],
            output_names=["reconstructed_output"],
            opset_version=17,
            dynamo=False
        )
        summary[dom] = {"tau_ae": round(tau_ae, 5)}
        print(f"  [{dom.upper():9s}] White-Box Target Autoencoder Trained (tau_AE = {tau_ae:.5f})")

    (models_dir / "prop03_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop03(Path(__file__).resolve().parent)