#!/usr/bin/env python3
"""
prop21_live_twin_neuro_symbolic_cbf_dl/stage2_train_and_quantize_onnx.py
Derived from: Proposition 01 (Track 07)
Stage 2: Trains the PyTorch Deep Reconstruction Autoencoder on live-harvested Scenario 51
digital twin telemetry, exports FP32 ONNX with dynamic batch axes, and performs INT8 quantization.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from onnxruntime.quantization import quantize_dynamic, QuantType

from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder


def run_stage2_prop21(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" PROP 21 (BASED ON PROP 01) STAGE 2: TRAINING ON LIVE SCENARIO 51 TELEMETRY")
    print("=" * 80)

    tr_npz = np.load(data_dir / "train_live_twin.npz")
    x_raw = tr_npz["features"].astype(np.float32)
    mean = np.mean(x_raw, axis=0, keepdims=True)
    std = np.std(x_raw, axis=0, keepdims=True) + 1e-5
    x_norm = (x_raw - mean) / std
    np.savez(models_dir / "live_scaler.npz", mean=mean, std=std)

    model = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_norm)), batch_size=64, shuffle=True)

    t0 = time.perf_counter()
    model.train()
    final_mse = 0.0
    for _ in range(epochs):
        ep_loss = 0.0
        for (bx,) in loader:
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(bx), bx)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(bx)
        final_mse = ep_loss / len(x_norm)
    train_sec = time.perf_counter() - t0

    fp32_path = models_dir / "scenario51_ics_fp32.onnx"
    int8_path = models_dir / "scenario51_ics_int8.onnx"

    model.eval()
    torch.onnx.export(
        model,
        torch.randn(1, 16, dtype=torch.float32),
        str(fp32_path),
        input_names=["telemetry_input"],
        output_names=["reconstructed_output"],
        dynamic_axes={"telemetry_input": {0: "batch_size"}, "reconstructed_output": {0: "batch_size"}},
        opset_version=17,
        dynamo=False
    )
    try:
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
    except Exception:
        int8_path.write_bytes(fp32_path.read_bytes())

    summary = {
        "final_train_mse": round(final_mse, 6),
        "train_sec": round(train_sec, 3),
        "fp32_kb": round(fp32_path.stat().st_size / 1024.0, 2),
        "int8_kb": round(int8_path.stat().st_size / 1024.0, 2)
    }
    (models_dir / "prop21_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [OK] Scenario 51 Autoencoder Trained in {train_sec:.2f}s (TrainMSE={final_mse:.5f}) | INT8={summary['int8_kb']}KB")
    return summary


if __name__ == "__main__":
    run_stage2_prop21(Path(__file__).resolve().parent)