#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop09_crossbus_surgical_vision/stage2_train_4bus_infonce.py
Derived from: Proposition 09 (Track 71)
Stage 2: Trains Unimodal Bus-A Autoencoder, Early-Concat 16D Autoencoder, and Proposed
4-Bus Cross-Modal InfoNCE Hyperspherical Alignment Network on live Scenario 55 telemetry.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from prop09_crossbus_multimodal_infonce.stage2_train_crossbus_infonce_encoders import (
    UnimodalBusAAutoencoder,
    CrossBusInfoNCENetwork,
    _pairwise_infonce_loss
)
from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder
from core.terminal_logger import ExecutiveLogger


def run_stage2_train_4bus(base_dir: Path, epochs: int = 30) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 09 (ENHANCED): 4-BUS INFONCE TRAINING", "Unimodal Bus-A vs Concat-AE vs 4-Bus InfoNCE")
    logger.stage(2, "MULTIMODAL CONTRASTIVE TRAINING", "Training 3 multimodal encoders on live Scenario 55 telemetry")
    t0 = time.perf_counter()

    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    x_raw = np.load(data_dir / "train_4bus_live.npz")["features"].astype(np.float32)
    mean = np.mean(x_raw, axis=0, keepdims=True)
    std = np.std(x_raw, axis=0, keepdims=True) + 1e-5
    x_norm = (x_raw - mean) / std

    loader = DataLoader(TensorDataset(torch.from_numpy(x_norm)), batch_size=128, shuffle=True)

    m_uni = UnimodalBusAAutoencoder()
    m_cat = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
    m_nce = CrossBusInfoNCENetwork(bus_dim=4, embed_dim=8)

    opt_u = torch.optim.AdamW(m_uni.parameters(), lr=3e-3)
    m_uni.train()
    for _ in range(epochs):
        for (bx,) in loader:
            opt_u.zero_grad()
            F.mse_loss(m_uni(bx[:, 0:4]), bx[:, 0:4]).backward()
            opt_u.step()
    logger.step("ok", "Trained Unimodal Bus-A Autoencoder (TSN Ethernet Only)")

    opt_c = torch.optim.AdamW(m_cat.parameters(), lr=3e-3)
    m_cat.train()
    for _ in range(epochs):
        for (bx,) in loader:
            opt_c.zero_grad()
            F.mse_loss(m_cat(bx), bx).backward()
            opt_c.step()
    logger.step("ok", "Trained Early-Concatenation 16D Autoencoder")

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
    logger.step("ok", "Trained Proposed 4-Bus Cross-Modal InfoNCE Hypersphere Network")

    torch.save(
        {
            "unimodal": m_uni.state_dict(),
            "concat_ae": m_cat.state_dict(),
            "infonce": m_nce.state_dict(),
            "mean": mean,
            "std": std
        },
        models_dir / "live_4bus_models.pt"
    )

    onnx_path = models_dir / "crossbus_infonce_surgical.onnx"
    m_nce.eval()
    torch.onnx.export(
        m_nce,
        torch.randn(1, 16),
        str(onnx_path),
        input_names=["telemetry_4bus"],
        output_names=["z_a", "z_b", "z_c", "z_d"],
        dynamic_axes={"telemetry_4bus": {0: "batch_size"}, "z_a": {0: "batch_size"}, "z_b": {0: "batch_size"}, "z_c": {0: "batch_size"}, "z_d": {0: "batch_size"}},
        opset_version=17,
        dynamo=False
    )
    logger.step("ok", f"Exported 4-Bus InfoNCE ONNX graph ({onnx_path.stat().st_size / 1024:.1f} KB)")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", "Stage 2 Complete", elapsed_ms=elapsed)
    return {"onnx_path": str(onnx_path)}


if __name__ == "__main__":
    run_stage2_train_4bus(Path(__file__).resolve().parent)