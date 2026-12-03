#!/usr/bin/env python3
"""
prop22_live_twin_continual_tabular_mae/stage2_train_base_tabular_mae.py
Derived from: Proposition 02 (Track 08)
Stage 2: Trains the self-supervised Tabular MAE + Hyperspherical InfoNCE network on live-harvested
Epoch-0 telemetry, establishing the baseline model and Golden Vault recall threshold.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from prop02_continual_tabular_mae_infonce.stage2_train_tabular_mae_infonce import (
    TabularMAEContrastiveNet,
    info_nce_contrastive_loss
)
from core.terminal_logger import ExecutiveLogger


def run_stage2_base_train(base_dir: Path, epochs: int = 35) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 22: BASE MODEL TRAINING", "Tabular MAE + Contrastive InfoNCE")
    logger.stage(2, "SELF-SUPERVISED PRE-TRAINING", "Training base dual-head network on live Epoch-0 baseline")
    t0 = time.perf_counter()

    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    tr_npz = np.load(data_dir / "epoch0_base_train.npz")
    x_raw = tr_npz["features"].astype(np.float32)
    mean = np.mean(x_raw, axis=0, keepdims=True)
    std = np.std(x_raw, axis=0, keepdims=True) + 1e-5
    x_norm = (x_raw - mean) / std
    np.savez(models_dir / "base_scaler.npz", mean=mean, std=std)
    logger.step("ok", "Calibrated baseline telemetry normalization moments")

    model = TabularMAEContrastiveNet(in_dim=16, latent_dim=8, proj_dim=8)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_norm)), batch_size=128, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (bx,) in loader:
            opt.zero_grad()
            m1 = (torch.rand_like(bx) > 0.25).float()
            m2 = (torch.rand_like(bx) > 0.25).float()
            r1, _, p1 = model(bx * m1)
            r2, _, p2 = model(bx * m2)
            loss = 0.5 * (F.mse_loss(r1, bx) + F.mse_loss(r2, bx)) + 0.25 * info_nce_contrastive_loss(p1, p2, temperature=0.15)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        rec_all, _, _ = model(torch.from_numpy(x_norm))
        errs = np.mean((x_norm - rec_all.numpy()) ** 2, axis=1)
        tau_base = float(np.percentile(errs, 98.8))

    pt_path = models_dir / "base_tabular_mae_infonce.pt"
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "tau_base": tau_base}, pt_path)
    logger.step("ok", f"Saved PyTorch weights: {pt_path.name} (tau_base={tau_base:.5f})")

    onnx_path = models_dir / "base_tabular_mae_infonce.onnx"
    torch.onnx.export(
        model,
        torch.randn(1, 16),
        str(onnx_path),
        input_names=["telemetry_input"],
        output_names=["recon_out", "latent_z", "proj_z"],
        opset_version=17,
        dynamo=False
    )
    logger.step("ok", f"Exported ONNX computation graph: {onnx_path.name}")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", "Stage 2 Complete", elapsed_ms=elapsed)
    return {"tau_base": tau_base, "onnx_path": str(onnx_path)}


if __name__ == "__main__":
    run_stage2_base_train(Path(__file__).resolve().parent)