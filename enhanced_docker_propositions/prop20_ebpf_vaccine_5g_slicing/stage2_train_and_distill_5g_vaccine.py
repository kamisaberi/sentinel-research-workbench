#!/usr/bin/env python3
"""
enhanced_docker_propositions/prop20_ebpf_vaccine_5g_slicing/stage2_train_and_distill_5g_vaccine.py
Derived from: Proposition 20 (Track 40)
Stage 2: Trains the Tier-2 Deep Autoencoder on clean 5G UPF telemetry, exports to ONNX,
extracts Packet #1's <80 ns isometric residual vector, and synthesizes an Ed25519-signed
.spkg vaccine + verifier-safe eBPF XDP filter rule in < 5 ms.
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
from prop20_neural_to_ebpf_jit_distillation.stage2_train_and_distill_ebpf_vaccines import _synthesize_real_spkg_and_ebpf_rule
from core.terminal_logger import ExecutiveLogger


def run_stage2_5g_distill(base_dir: Path, epochs: int = 30) -> Dict:
    logger = ExecutiveLogger("PROPOSITION 20 (ENHANCED): NEURAL-TO-eBPF DISTILLATION", "Extracting <80ns Residual -> .spkg & xdp_drop.o")
    logger.stage(2, "AUTOENCODER TRAINING & VACCINE SYNTHESIS", "Training 5G UPF autoencoder & distilling Packet #1 predicate")
    t0 = time.perf_counter()

    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    x_tr = np.load(data_dir / "train_clean_5g.npz")["features"].astype(np.float32)
    mean = np.mean(x_tr, axis=0, keepdims=True)
    std = np.std(x_tr, axis=0, keepdims=True) + 1e-5
    x_norm = (x_tr - mean) / std

    model = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_norm)), batch_size=128, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (bx,) in loader:
            opt.zero_grad()
            nn.functional.mse_loss(model(bx), bx).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        rec_tr = model(torch.from_numpy(x_norm)).numpy()
        res_tr = np.abs(x_norm - rec_tr)
        sigma_res = np.std(res_tr, axis=0) + 1e-4
        tau_ae = float(np.percentile(np.mean(res_tr ** 2, axis=1), 99.5))

    te = np.load(data_dir / "test_flood_5g.npz")
    x_te = te["features"].astype(np.float32)
    y_te = te["labels"]
    first_atk_idx = int(np.where(y_te == 1)[0][0])

    x_pkt1_raw = x_te[first_atk_idx]
    x_pkt1_norm = (x_pkt1_raw - mean.squeeze(0)) / std.squeeze(0)
    with torch.no_grad():
        rec_pkt1 = model(torch.from_numpy(x_pkt1_norm).unsqueeze(0)).squeeze(0).numpy()

    r_vec = np.abs(x_pkt1_norm - rec_pkt1) / sigma_res
    distilled_cols = np.argsort(-r_vec)[:3].tolist()
    distilled_bounds = [(float(x_pkt1_raw[c] - 0.55), float(x_pkt1_raw[c] + 0.55)) for c in distilled_cols]

    vac_info = _synthesize_real_spkg_and_ebpf_rule("net_5g", distilled_cols, distilled_bounds, models_dir)
    logger.step("ok", f"Distilled Top-3 Residual Channels: {sorted(distilled_cols)} (Ground Truth: {sorted(te['sig_cols'].tolist())})")
    logger.step("ok", f"Synthesized Ed25519 .spkg Vaccine ({vac_info['spkg_bytes']}B) & eBPF C Rule in {vac_info['synthesis_latency_ms']:.2f}ms")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": mean, "std": std, "tau_ae": tau_ae,
            "distilled_cols": distilled_cols,
            "distilled_bounds": distilled_bounds,
            "vaccine_info": vac_info
        },
        models_dir / "distilled_5g_ebpf.pt"
    )

    onnx_path = models_dir / "net_5g_ae.onnx"
    torch.onnx.export(
        model,
        torch.randn(1, 16),
        str(onnx_path),
        input_names=["telemetry_input"],
        output_names=["reconstructed_output"],
        dynamic_axes={"telemetry_input": {0: "batch_size"}, "reconstructed_output": {0: "batch_size"}},
        opset_version=17,
        dynamo=False
    )
    logger.step("ok", f"Exported 5G Autoencoder ONNX graph ({onnx_path.stat().st_size / 1024:.1f} KB)")

    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", "Stage 2 Complete", elapsed_ms=elapsed)
    return vac_info


if __name__ == "__main__":
    run_stage2_5g_distill(Path(__file__).resolve().parent)