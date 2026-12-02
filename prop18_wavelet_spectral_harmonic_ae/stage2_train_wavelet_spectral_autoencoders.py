#!/usr/bin/env python3
"""
prop18_wavelet_spectral_harmonic_ae/stage2_train_wavelet_spectral_autoencoders.py
Stage 2: Trains 2 Comparative Architectures:
  1. Pure Time-Domain Waveform MLP Autoencoder
  2. Proposed Wavelet-Sentinel (Dual-Branch Multi-Resolution Haar Wavelet + FFT Spectral Autoencoder)
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder


def run_stage2_prop18(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" PROP 18 STAGE 2: TRAINING TIME-DOMAIN AE vs WAVELET-SENTINEL SPECTRAL AE")
    print("=" * 80)

    tr = np.load(data_dir / "train_wavelet.npz")
    x_time = tr["waveforms"].astype(np.float32)
    x_spec = tr["spectral_features"].astype(np.float32)

    mean_t = np.mean(x_time, axis=0, keepdims=True)
    std_t = np.std(x_time, axis=0, keepdims=True) + 1e-5
    x_time_n = (x_time - mean_t) / std_t

    mean_s = np.mean(x_spec, axis=0, keepdims=True)
    std_s = np.std(x_spec, axis=0, keepdims=True) + 1e-5
    x_spec_n = (x_spec - mean_s) / std_s

    ae_time = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=4)
    ae_spec = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)

    for model, data_n in [(ae_time, x_time_n), (ae_spec, x_spec_n)]:
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(torch.from_numpy(data_n)), batch_size=128, shuffle=True)
        model.train()
        for _ in range(epochs):
            for (bx,) in loader:
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(bx), bx)
                loss.backward()
                opt.step()

    torch.save(
        {
            "ae_time": ae_time.state_dict(),
            "ae_spec": ae_spec.state_dict(),
            "mean_t": mean_t, "std_t": std_t,
            "mean_s": mean_s, "std_s": std_s
        },
        models_dir / "wavelet_models.pt"
    )
    print("  [OK] Trained Time-Domain Autoencoder & Wavelet-Sentinel Spectral Autoencoder.")
    return {"status": "trained"}


if __name__ == "__main__":
    run_stage2_prop18(Path(__file__).resolve().parent)