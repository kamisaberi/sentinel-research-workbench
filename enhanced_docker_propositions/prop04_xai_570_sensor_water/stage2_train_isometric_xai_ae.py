#!/usr/bin/env python3
"""
prop04_xai_570_sensor_water/stage2_train_isometric_xai_ae.py
Derived from: Proposition 04 (Track 17: Sub-80 ns Isometric Residual XAI)
Stage 2: Trains the Isometric Feature-Preserving Deep Autoencoder on live-anchored water-dosing
telemetry, calibrates per-channel residual standard deviations (sigma_res), and exports ONNX.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder
from core.terminal_logger import ExecutiveLogger


def run_stage2_train_xai_ae(base_dir: Path, epochs: int = 40) -> Dict:
    logger = ExecutiveLogger(
        "CANDIDATE E (PROP 04 LIVE TWIN): ISOMETRIC XAI AUTOENCODER TRAINING",
        "16-Channel Water-Utility Isometric AE + Per-Channel Residual Sigma Calibration"
    )
    logger.stage(2, "ISOMETRIC AE TRAINING & ONNX EXPORT", f"Training for {epochs} epochs on live-anchored telemetry")
    t0 = time.perf_counter()

    torch.manual_seed(57)
    np.random.seed(57)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_npz = np.load(data_dir / "train_clean_live.npz")
    x_raw = train_npz["features"].astype(np.float32)
    mean = np.mean(x_raw, axis=0, keepdims=True)
    std = np.std(x_raw, axis=0, keepdims=True) + 1e-5
    x_norm = (x_raw - mean) / std

    model = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_norm)), batch_size=128, shuffle=True)

    model.train()
    final_loss = 0.0
    for _ in range(epochs):
        ep_loss = 0.0
        for (bx,) in loader:
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(bx), bx)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(bx)
        final_loss = ep_loss / float(len(x_norm))

    model.eval()
    with torch.no_grad():
        rec = model(torch.from_numpy(x_norm)).numpy()
        raw_residuals = np.abs(x_norm - rec)
        sigma_res = np.std(raw_residuals, axis=0, keepdims=True) + 1e-4

    ckpt_path = models_dir / "xai_ae_live.pt"
    torch.save(
        {"state_dict": model.state_dict(), "mean": mean, "std": std, "sigma_res": sigma_res},
        ckpt_path
    )
    logger.step("ok", f"Saved calibrated PyTorch checkpoint: {ckpt_path.name} (MSE={final_loss:.6f})")

    onnx_path = models_dir / "water_xai_ae.onnx"
    onnx_ok = False
    try:
        dummy = torch.randn(1, 16, dtype=torch.float32)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["telemetry_16ch"],
            output_names=["reconstructed_16ch"],
            opset_version=13
        )
        onnx_ok = onnx_path.exists()
        logger.step("ok", f"Exported ONNX artifact: {onnx_path.name} ({onnx_path.stat().st_size}B)")
    except Exception as exc:
        logger.step("info", f"ONNX export skipped cleanly ({exc}); PyTorch checkpoint ready")

    elapsed = (time.perf_counter() - t0) * 1000.0
    summary = {
        "epochs": epochs,
        "final_mse_loss": round(final_loss, 6),
        "mean_residual_sigma": round(float(np.mean(sigma_res)), 5),
        "min_residual_sigma": round(float(np.min(sigma_res)), 5),
        "max_residual_sigma": round(float(np.max(sigma_res)), 5),
        "onnx_exported": onnx_ok,
    }
    (models_dir / "prop04_live_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.step(
        "ok",
        f"Stage 2 Complete: Mean Residual Sigma = {summary['mean_residual_sigma']:.5f}",
        elapsed_ms=elapsed
    )
    return summary


if __name__ == "__main__":
    run_stage2_train_xai_ae(Path(__file__).resolve().parent)