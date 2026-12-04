#!/usr/bin/env python3
"""
prop05_shannon_ood_honeynet_scada/stage2_train_dual_entropy_net.py
Derived from: Proposition 05 (Track 23: Normalized Shannon Entropy OOD Zero-Day Triage)
Stage 2: Trains DualEntropyClassifierAutoencoder on the 4 live-anchored In-Distribution
SCADA classes {0, 1, 2, 3} and exports PyTorch (.pt) and ONNX (.onnx) artifacts.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop05_shannon_entropy_ood_triage.stage2_train_calibrated_entropy_classifiers import DualEntropyClassifierAutoencoder
from core.terminal_logger import ExecutiveLogger


def run_stage2_train_entropy_net(base_dir: Path, epochs: int = 40) -> Dict:
    logger = ExecutiveLogger(
        "CANDIDATE F (PROP 05 LIVE TWIN): DUAL ENTROPY CLASSIFIER-AE TRAINING",
        "4-Class In-Distribution SCADA Classifier + Reconstruction Autoencoder"
    )
    logger.stage(2, "DUAL ENTROPY NET TRAINING & ONNX EXPORT", f"Training for {epochs} epochs on 4 known ID classes")
    t0 = time.perf_counter()

    torch.manual_seed(58)
    np.random.seed(58)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_npz = np.load(data_dir / "id_train_live.npz")
    x_raw = train_npz["features"].astype(np.float32)
    y_id = train_npz["labels"].astype(np.int64)

    mean = np.mean(x_raw, axis=0, keepdims=True)
    std = np.std(x_raw, axis=0, keepdims=True) + 1e-5
    x_norm = (x_raw - mean) / std

    counts = np.bincount(y_id, minlength=4).astype(np.float32)
    cls_weights = torch.from_numpy((np.sum(counts) / (4.0 * np.maximum(1.0, counts))).astype(np.float32))

    model = DualEntropyClassifierAutoencoder(in_dim=16, n_classes=4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    ce_loss_fn = nn.CrossEntropyLoss(weight=cls_weights)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_id)), batch_size=128, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            logits, recon = model(bx)
            loss = ce_loss_fn(logits, by) + 0.5 * nn.functional.mse_loss(recon, bx)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(x_norm))
        preds = torch.argmax(logits, dim=1).numpy()
        id_acc = float(np.mean(preds == y_id)) * 100.0

    ckpt_path = models_dir / "entropy_net_live.pt"
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "id_acc": id_acc}, ckpt_path)
    logger.step("ok", f"Saved checkpoint: {ckpt_path.name} (4-Class ID Accuracy = {id_acc:.2f}%)")

    onnx_path = models_dir / "scada_entropy_net.onnx"
    torch.onnx.export(
        model,
        torch.randn(1, 16),
        str(onnx_path),
        input_names=["telemetry_input"],
        output_names=["class_logits", "reconstructed_output"],
        opset_version=17,
        dynamo=False
    )
    logger.step("ok", f"Exported ONNX artifact: {onnx_path.name} ({onnx_path.stat().st_size}B)")

    elapsed = (time.perf_counter() - t0) * 1000.0
    summary = {"epochs": epochs, "id_train_acc_pct": round(id_acc, 2), "onnx_bytes": onnx_path.stat().st_size}
    (models_dir / "prop05_live_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.step("ok", f"Stage 2 Complete: 4-Class ID Accuracy = {id_acc:.2f}%", elapsed_ms=elapsed)
    return summary


if __name__ == "__main__":
    run_stage2_train_entropy_net(Path(__file__).resolve().parent)