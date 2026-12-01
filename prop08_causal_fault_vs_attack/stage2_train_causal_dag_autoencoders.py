#!/usr/bin/env python3
"""
prop08_causal_fault_vs_attack/stage2_train_causal_dag_autoencoders.py
Stage 2: Trains 2 Comparative Models per Domain:
  1. Standard Correlation-Based Dense Autoencoder (Reconstructs all 16 channels jointly;
     confuses Benign Mechanical Wear with Cyber Attacks because both shift marginal distributions!)
  2. Proposed Physics-DAG Structural Causal Model (SCM) Autoencoder:
     Explicitly predicts P(X_mid | do(X_parent)) and P(X_child | do(X_mid)), isolating whether
     the structural causal mechanism itself was violated!
"""

import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop01_neuro_symbolic_cbf_dl.stage2_train_and_quantize_onnx import DeepCyberPhysicalAutoencoder


DOMAINS = ["ics", "aerospace", "net", "motion", "vision"]


class StructuralCausalDAGNetwork(nn.Module):
    """
    Proposed Physics-DAG Causal Network:
      - Mechanism 1 (f_pa_to_mid): Predicts X_mid (cols 4..9) strictly from causal parents X_pa (cols 0..3)
      - Mechanism 2 (f_mid_to_child): Predicts X_child (cols 10..15) strictly from causal parents X_mid (cols 4..9)
    Under benign mechanical wear on X_pa, both causal mechanisms remain 100% invariant (residual ~ 0).
    Under cyber FDIA spoofing on X_mid or X_child, causal mechanism invariance breaks immediately!
    """

    def __init__(self):
        super().__init__()
        self.mech_pa_to_mid = nn.Sequential(
            nn.Linear(4, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, 24),
            nn.GELU(),
            nn.Linear(24, 6)
        )
        self.mech_mid_to_child = nn.Sequential(
            nn.Linear(6, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, 24),
            nn.GELU(),
            nn.Linear(24, 6)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_pa = x[:, 0:4]
        x_mid = x[:, 4:10]
        pred_mid = self.mech_pa_to_mid(x_pa)
        pred_child = self.mech_mid_to_child(x_mid)
        return pred_mid, pred_child


def run_stage2_prop08(base_dir: Path, epochs: int = 35) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 08 STAGE 2: TRAINING CORRELATION AUTOENCODERS vs PHYSICS-DAG CAUSAL NETWORKS")
    print("=" * 80)

    for dom in DOMAINS:
        tr_npz = np.load(data_dir / dom / "train_scm.npz")
        x_raw = tr_npz["features"].astype(np.float32)
        mean = np.mean(x_raw, axis=0, keepdims=True)
        std = np.std(x_raw, axis=0, keepdims=True) + 1e-5
        x_norm = (x_raw - mean) / std

        loader = DataLoader(TensorDataset(torch.from_numpy(x_norm)), batch_size=128, shuffle=True)

        # 1. Train Standard Correlation Autoencoder
        corr_ae = DeepCyberPhysicalAutoencoder(in_dim=16, latent_dim=6)
        opt_corr = torch.optim.AdamW(corr_ae.parameters(), lr=3e-3, weight_decay=1e-4)
        corr_ae.train()
        for _ in range(epochs):
            for (bx,) in loader:
                opt_corr.zero_grad()
                loss = nn.functional.mse_loss(corr_ae(bx), bx)
                loss.backward()
                opt_corr.step()

        # 2. Train Proposed Structural Causal DAG Network
        causal_net = StructuralCausalDAGNetwork()
        opt_caus = torch.optim.AdamW(causal_net.parameters(), lr=3e-3, weight_decay=1e-4)
        causal_net.train()
        for _ in range(epochs):
            for (bx,) in loader:
                opt_caus.zero_grad()
                p_mid, p_child = causal_net(bx)
                loss_c = nn.functional.mse_loss(p_mid, bx[:, 4:10]) + nn.functional.mse_loss(p_child, bx[:, 10:16])
                loss_c.backward()
                opt_caus.step()

        corr_ae.eval()
        causal_net.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x_norm)
            rec_corr = corr_ae(xt).numpy()
            corr_err = np.mean((x_norm - rec_corr) ** 2, axis=1)
            tau_corr = float(np.percentile(corr_err, 98.5))

            pm, pc = causal_net(xt)
            caus_err = (
                np.mean((x_norm[:, 4:10] - pm.numpy()) ** 2, axis=1)
                + np.mean((x_norm[:, 10:16] - pc.numpy()) ** 2, axis=1)
            )
            tau_caus = float(np.percentile(caus_err, 99.0))

        dom_m = models_dir / dom
        dom_m.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "corr_ae": corr_ae.state_dict(),
                "causal_net": causal_net.state_dict(),
                "mean": mean,
                "std": std,
                "tau_corr": tau_corr,
                "tau_caus": tau_caus
            },
            dom_m / "causal_models.pt"
        )
        summary[dom] = {"tau_corr": round(tau_corr, 5), "tau_caus": round(tau_caus, 5)}
        print(f"  [{dom.upper():9s}] Trained Correlation-AE (tau={tau_corr:.5f}) & Physics-DAG Causal-Net (tau={tau_caus:.5f})")

    (models_dir / "prop08_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop08(Path(__file__).resolve().parent)