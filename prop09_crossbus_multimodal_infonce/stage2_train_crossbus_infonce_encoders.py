#!/usr/bin/env python3
"""
prop09_crossbus_multimodal_infonce/stage2_train_crossbus_infonce_encoders.py
Stage 2: Trains 3 Comparative Multimodal Architectures across all 4 Cyber-Physical Scenarios:
  1. Unimodal Bus-A Network Autoencoder (Inspects only Ethernet Bus A cols 0..3)
  2. Early-Concatenation 16-Channel Autoencoder (Standard MSE without contrastive alignment)
  3. Proposed 4-Bus Cross-Modal InfoNCE Hyperspherical Alignment Network (xinfer-forge)
"""

import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from prop09_crossbus_multimodal_infonce.stage1_generate_4bus_synchronized_corpora import SCENARIOS_4BUS
from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder


class UnimodalBusAAutoencoder(nn.Module):
    """Inspects only Bus A (Network telecontrol channels 0..3)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 12),
            nn.GELU(),
            nn.Linear(12, 3),
            nn.GELU(),
            nn.Linear(3, 12),
            nn.GELU(),
            nn.Linear(12, 4)
        )

    def forward(self, x_bus_a: torch.Tensor) -> torch.Tensor:
        return self.net(x_bus_a)


class CrossBusInfoNCENetwork(nn.Module):
    """
    Proposed 4-Bus Cross-Modal InfoNCE Network:
    Projects Bus A (Ethernet), Bus B (CAN-FD), Bus C (ShmRing), and Bus D (Optical V4L2)
    onto a shared 8D unit hypersphere (||z_b||_2 = 1) and maximizes pairwise cosine similarity
    between synchronized physical buses.
    """

    def __init__(self, bus_dim: int = 4, embed_dim: int = 8):
        super().__init__()
        self.enc_a = nn.Sequential(nn.Linear(bus_dim, 24), nn.GELU(), nn.Linear(24, embed_dim))
        self.enc_b = nn.Sequential(nn.Linear(bus_dim, 24), nn.GELU(), nn.Linear(24, embed_dim))
        self.enc_c = nn.Sequential(nn.Linear(bus_dim, 24), nn.GELU(), nn.Linear(24, embed_dim))
        self.enc_d = nn.Sequential(nn.Linear(bus_dim, 24), nn.GELU(), nn.Linear(24, embed_dim))

    def forward(self, x_16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        za = F.normalize(self.enc_a(x_16[:, 0:4]), dim=-1)
        zb = F.normalize(self.enc_b(x_16[:, 4:8]), dim=-1)
        zc = F.normalize(self.enc_c(x_16[:, 8:12]), dim=-1)
        zd = F.normalize(self.enc_d(x_16[:, 12:16]), dim=-1)
        return za, zb, zc, zd


def _pairwise_infonce_loss(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.12) -> torch.Tensor:
    logits = torch.matmul(z1, z2.T) / temp
    labels = torch.arange(len(z1), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def run_stage2_prop09(base_dir: Path, epochs: int = 30) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 09 STAGE 2: TRAINING UNIMODAL BUS-A, CONCAT-AE & 4-BUS INFONCE NETWORKS")
    print("=" * 80)

    for scen_name, _ in SCENARIOS_4BUS:
        s_data = data_dir / scen_name
        s_models = models_dir / scen_name
        s_models.mkdir(parents=True, exist_ok=True)

        x_raw = np.load(s_data / "train_4bus.npz")["features"].astype(np.float32)
        mean = np.mean(x_raw, axis=0, keepdims=True)
        std = np.std(x_raw, axis=0, keepdims=True) + 1e-5
        x_norm = (x_raw - mean) / std

        loader = DataLoader(TensorDataset(torch.from_numpy(x_norm)), batch_size=128, shuffle=True)

        m_uni = UnimodalBusAAutoencoder()
        m_cat = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
        m_nce = CrossBusInfoNCENetwork()

        # 1. Train Unimodal Bus-A Autoencoder
        opt_u = torch.optim.AdamW(m_uni.parameters(), lr=3e-3)
        m_uni.train()
        for _ in range(epochs):
            for (bx,) in loader:
                opt_u.zero_grad()
                loss_u = F.mse_loss(m_uni(bx[:, 0:4]), bx[:, 0:4])
                loss_u.backward()
                opt_u.step()

        # 2. Train Early-Concatenation 16D Autoencoder
        opt_c = torch.optim.AdamW(m_cat.parameters(), lr=3e-3)
        m_cat.train()
        for _ in range(epochs):
            for (bx,) in loader:
                opt_c.zero_grad()
                loss_c = F.mse_loss(m_cat(bx), bx)
                loss_c.backward()
                opt_c.step()

        # 3. Train Proposed 4-Bus Cross-Modal InfoNCE Network
        opt_n = torch.optim.AdamW(m_nce.parameters(), lr=3e-3, weight_decay=1e-4)
        m_nce.train()
        for _ in range(epochs):
            for (bx,) in loader:
                opt_n.zero_grad()
                za, zb, zc, zd = m_nce(bx)
                loss_nce = (
                    _pairwise_infonce_loss(za, zb)
                    + _pairwise_infonce_loss(za, zc)
                    + _pairwise_infonce_loss(za, zd)
                    + _pairwise_infonce_loss(zb, zc)
                )
                loss_nce.backward()
                opt_n.step()

        torch.save(
            {
                "unimodal": m_uni.state_dict(),
                "concat_ae": m_cat.state_dict(),
                "infonce": m_nce.state_dict(),
                "mean": mean,
                "std": std
            },
            s_models / "multimodal_models.pt"
        )
        summary[scen_name] = {"status": "trained"}
        print(f"  [{scen_name:32s}] Trained Unimodal-BusA, Concat-AE & 4-Bus InfoNCE.")

    (models_dir / "prop09_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop09(Path(__file__).resolve().parent)