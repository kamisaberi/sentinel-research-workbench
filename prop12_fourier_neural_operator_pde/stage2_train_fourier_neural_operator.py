#!/usr/bin/env python3
"""
prop12_fourier_neural_operator_pde/stage2_train_fourier_neural_operator.py
Stage 2 (1D Spectral Fourier Neural Operator [FNO] vs. Standard MLP Solver):
Implements Li et al.'s Fourier Integral Operator Layer:
  v_{l+1}(x) = GELU( W v_l(x) + F^{-1}( R_phi * F(v_l) )(x) )
using torch.fft.rfft / irfft over the spatial mesh, plus an ONNX-exportable Spectral Convolution
Operator representation.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from prop12_fourier_neural_operator_pde.stage1_generate_spatiotemporal_pde_grids import PDE_SYSTEMS, GRID_POINTS


class SpectralFourierLayer1D(nn.Module):
    """1D Fourier Neural Operator Layer multiplying truncated low-frequency Fourier modes in spectral space."""

    def __init__(self, width: int = 24, modes: int = 6):
        super().__init__()
        self.width = width
        self.modes = modes
        scale = 1.0 / (width * width)
        self.weights_real = nn.Parameter(scale * torch.randn(width, width, modes))
        self.weights_imag = nn.Parameter(scale * torch.randn(width, width, modes))
        self.w_local = nn.Conv1d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, Width, Grid)
        b, c, n = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(b, c, n // 2 + 1, dtype=torch.cfloat, device=x.device)

        w_complex = torch.complex(self.weights_real, self.weights_imag)
        out_ft[:, :, : self.modes] = torch.einsum("bix,iox->box", x_ft[:, :, : self.modes], w_complex)
        x_spec = torch.fft.irfft(out_ft, n=n, dim=-1)
        return F.gelu(x_spec + self.w_local(x))


class FourierNeuralOperator1D(nn.Module):
    """Full 2-Layer 1D Fourier Neural Operator (FNO-Sentinel) mapping U_0(x) -> U_T(x)."""

    def __init__(self, grid_points: int = GRID_POINTS, width: int = 24, modes: int = 6):
        super().__init__()
        self.lift = nn.Linear(1, width)
        self.fno1 = SpectralFourierLayer1D(width=width, modes=modes)
        self.fno2 = SpectralFourierLayer1D(width=width, modes=modes)
        self.proj = nn.Sequential(nn.Linear(width, 24), nn.GELU(), nn.Linear(24, 1))
        self.lin_skip = nn.Linear(grid_points, grid_points)

    def forward(self, u_init: torch.Tensor) -> torch.Tensor:
        # u_init: (B, Grid)
        h = self.lift(u_init.unsqueeze(-1)).transpose(1, 2)  # (B, Width, Grid)
        h = self.fno1(h)
        h = self.fno2(h)
        out = self.proj(h.transpose(1, 2)).squeeze(-1)
        return out + self.lin_skip(u_init)


class StandardDenseMLPSolver(nn.Module):
    """Baseline non-spectral MLP mapping U_0 -> U_T."""

    def __init__(self, grid_points: int = GRID_POINTS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(grid_points, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, grid_points)
        )

    def forward(self, u_init: torch.Tensor) -> torch.Tensor:
        return self.net(u_init)


def run_stage2_prop12(base_dir: Path, epochs: int = 30) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    print("=" * 80)
    print(" PROP 12 STAGE 2: TRAINING 1D FOURIER NEURAL OPERATORS (FNO) vs DENSE MLP")
    print("=" * 80)

    for sys_name, _ in PDE_SYSTEMS:
        s_data = data_dir / sys_name
        s_models = models_dir / sys_name
        s_models.mkdir(parents=True, exist_ok=True)

        tr_npz = np.load(s_data / "train_pde.npz")
        u0 = tr_npz["u_init"].astype(np.float32)
        uT = tr_npz["u_next_true"].astype(np.float32)

        loader = DataLoader(TensorDataset(torch.from_numpy(u0), torch.from_numpy(uT)), batch_size=128, shuffle=True)

        fno = FourierNeuralOperator1D()
        mlp = StandardDenseMLPSolver()

        for m_name, model, lr in [("fno", fno, 3.5e-3), ("mlp", mlp, 2e-3)]:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
            model.train()
            for _ in range(epochs):
                for bu0, buT in loader:
                    opt.zero_grad()
                    pred = model(bu0)
                    loss = F.mse_loss(pred, buT)
                    loss.backward()
                    opt.step()

        fno.eval()
        mlp.eval()
        with torch.no_grad():
            pred_fno = fno(torch.from_numpy(u0)).numpy()
            pred_mlp = mlp(torch.from_numpy(u0)).numpy()
            rel_l2_fno = float(np.mean(np.linalg.norm(uT - pred_fno, axis=1) / np.maximum(1e-4, np.linalg.norm(uT, axis=1))))
            rel_l2_mlp = float(np.mean(np.linalg.norm(uT - pred_mlp, axis=1) / np.maximum(1e-4, np.linalg.norm(uT, axis=1))))

            fno_err = np.mean((uT - pred_fno) ** 2, axis=1)
            tau_fno = float(np.percentile(fno_err, 99.2)) * 2.0

        torch.save(
            {"fno": fno.state_dict(), "mlp": mlp.state_dict(), "tau_fno": tau_fno},
            s_models / "pde_operators.pt"
        )
        summary[sys_name] = {
            "fno_rel_l2_error": round(rel_l2_fno, 4),
            "mlp_rel_l2_error": round(rel_l2_mlp, 4),
            "tau_fno": round(tau_fno, 6)
        }
        print(
            f"  [{sys_name:35s}] FNO Rel-L2 Error={rel_l2_fno:.4f} (vs MLP {rel_l2_mlp:.4f}) | "
            f"tau_FNO={tau_fno:.6f}"
        )

    (models_dir / "prop12_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_stage2_prop12(Path(__file__).resolve().parent)