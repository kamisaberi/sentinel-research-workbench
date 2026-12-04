#!/usr/bin/env python3
"""
prop17_survival_tbreach_bess/stage5_ablation_and_stress_tests.py
Derived from: Proposition 17 (Track 54: Deep Survival Analysis & TTB Hazard Forecasting)
Stage 5: Executes thesis-grade Component Ablation, SNR Noise & Sensor-Blinding Stress
Tests, and Split-Conformal Coverage Verification on the Physics-Guided TCN architecture.
"""

import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from prop17_survival_tbreach_bess.stage2_train_bess_survival_models import (
    N_FEATS,
    PhysicsGuidedTCNQuantile,
    censoring_aware_loss,
)
from prop17_survival_tbreach_bess.stage3_evaluate_ttb_cindex_and_jerk import censoring_aware_c_index
from core.terminal_logger import ExecutiveLogger


class _NoPhysicsSkipTCN(nn.Module):
    def __init__(self, in_dim: int = N_FEATS):
        super().__init__()
        self.tcn1 = nn.Conv1d(in_dim, 32, kernel_size=3, padding=1)
        self.tcn2 = nn.Conv1d(32, 32, kernel_size=3, padding=2, dilation=2)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.tcn1(x_win.transpose(1, 2)))
        h = F.gelu(self.tcn2(h))
        return F.relu(self.head(0.5 * h[:, :, -1] + 0.5 * torch.mean(h, dim=-1))).squeeze(-1)


class _NoWindowMLP(nn.Module):
    def __init__(self, in_dim: int = N_FEATS):
        super().__init__()
        self.physics_skip = nn.Linear(in_dim, 1)
        self.head = nn.Sequential(nn.Linear(in_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        x_last = x_win[:, -1, :]
        return F.relu(self.physics_skip(x_last) + 0.70 * self.head(x_last)).squeeze(-1)


def run_stage5_ablation_and_stress(base_dir: Path) -> Dict:
    logger = ExecutiveLogger(
        "PROPOSITION 17 (LIVE TWIN): ABLATION, STRESS & CONFORMAL AUDIT",
        "Component Ablation | 40->10 dB SNR & Sensor-Blinding | 90% Split-Conformal Coverage"
    )
    logger.stage(5, "ABLATION & ADVERSARIAL STRESS SUITE", "Running architectural ablation & noise/blinding stress tests")
    t0 = time.perf_counter()

    torch.manual_seed(59)
    np.random.seed(59)

    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"

    tr = np.load(data_dir / "train_bess_survival.npz")
    te = np.load(data_dir / "test_bess_survival.npz")
    ckpt = torch.load(models_dir / "physics_tcn_survival.pt", weights_only=False)
    mean, std = ckpt["mean"], ckpt["std"]
    q_hat = float(ckpt["conformal_q_hat_ms"])

    x_tr = ((tr["windows"].astype(np.float32) - mean) / std).astype(np.float32)
    y_tr = tr["true_ttb_ms"].astype(np.float32)
    e_tr = tr["event_observed"].astype(np.float32)

    x_te = ((te["windows"].astype(np.float32) - mean) / std).astype(np.float32)
    y_te = te["true_ttb_ms"].astype(np.float32)
    e_te = te["event_observed"].astype(np.int64)
    unc_te = e_te == 1

    # Load full proposed model
    full_model = PhysicsGuidedTCNQuantile(N_FEATS)
    full_model.load_state_dict(ckpt["state_dict"])
    full_model.eval()
    with torch.no_grad():
        full_q = full_model(torch.from_numpy(x_te)).numpy()
    full_pt = full_q[:, 1]
    full_mae = float(np.mean(np.abs(y_te[unc_te] - full_pt[unc_te])))
    full_cidx = censoring_aware_c_index(y_te, full_pt, e_te)

    # 1. Component Ablations (25 epochs each on train set)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(e_tr)), batch_size=128, shuffle=True)
    ablation_results = {
        "Full_PhysicsGuided_TCN": {"mae_ms": round(full_mae, 2), "c_index": round(full_cidx, 4)}
    }
    ablation_specs = [
        ("wo_Physics_Residual_Skip", _NoPhysicsSkipTCN(N_FEATS), True, True),
        ("wo_Temporal_Window_W1", _NoWindowMLP(N_FEATS), True, True),
        ("wo_Pairwise_Ranking_Loss", _NoWindowMLP(N_FEATS), False, True),
        ("wo_Censoring_Hinge_Loss", _NoWindowMLP(N_FEATS), True, False),
    ]
    # Use full TCN without skip for ranking/hinge ablations for clean comparison
    ablation_specs[2] = ("wo_Pairwise_Ranking_Loss", _NoPhysicsSkipTCN(N_FEATS), False, True)
    ablation_specs[3] = ("wo_Censoring_Hinge_Loss", _NoPhysicsSkipTCN(N_FEATS), True, False)

    abl_rows = [["Full_PhysicsGuided_TCN (Proposed)", f"{full_mae:.2f} ms", f"{full_cidx:.4f}", "0.00 ms"]]
    for a_name, a_mod, u_rank, u_hinge in ablation_specs:
        opt = torch.optim.AdamW(a_mod.parameters(), lr=4e-3, weight_decay=1e-4)
        a_mod.train()
        for _ in range(25):
            for bx, by, be in loader:
                opt.zero_grad()
                loss = censoring_aware_loss(a_mod(bx), by, be, use_ranking=u_rank, use_hinge=u_hinge)
                loss.backward()
                opt.step()
        a_mod.eval()
        with torch.no_grad():
            p_a = a_mod(torch.from_numpy(x_te)).numpy()
        m_a = float(np.mean(np.abs(y_te[unc_te] - p_a[unc_te])))
        c_a = censoring_aware_c_index(y_te, p_a, e_te)
        ablation_results[a_name] = {"mae_ms": round(m_a, 2), "c_index": round(c_a, 4)}
        abl_rows.append([a_name, f"{m_a:.2f} ms", f"{c_a:.4f}", f"{m_a - full_mae:+.2f} ms"])

    # 2. SNR Noise & Sensor-Blinding Stress Tests
    rng = np.random.default_rng(5959)
    stress_results = {}
    stress_rows = []
    for label, snr_db, blind_cols in [
        ("Clean_Nominal", None, []),
        ("AWGN_30dB_SNR", 30.0, []),
        ("AWGN_20dB_SNR", 20.0, []),
        ("AWGN_10dB_SNR", 10.0, []),
        ("FLIR_Surface_Blinded", None, [1, 10, 13]),
        ("Pack_Current_Blinded", None, [3, 11, 19]),
    ]:
        x_pert = x_te.copy()
        if snr_db is not None:
            sigma_n = 10.0 ** (-snr_db / 20.0)
            x_pert = x_pert + rng.normal(0.0, sigma_n, size=x_pert.shape).astype(np.float32)
        for col in blind_cols:
            x_pert[:, :, col] = 0.0
        with torch.no_grad():
            p_s = full_model(torch.from_numpy(x_pert)).numpy()[:, 1]
        m_s = float(np.mean(np.abs(y_te[unc_te] - p_s[unc_te])))
        c_s = censoring_aware_c_index(y_te, p_s, e_te)
        stress_results[label] = {"mae_ms": round(m_s, 2), "c_index": round(c_s, 4)}
        stress_rows.append([label, f"{m_s:.2f} ms", f"{c_s:.4f}", f"{m_s - full_mae:+.2f} ms"])

    # 3. Split-Conformal Coverage Audit (Target = 90.0%)
    q_lo_conf = np.maximum(0.0, full_q[:, 0] - q_hat)
    q_hi_conf = full_q[:, 2] + q_hat
    covered = (y_te[unc_te] >= q_lo_conf[unc_te]) & (y_te[unc_te] <= q_hi_conf[unc_te])
    emp_coverage = float(np.mean(covered) * 100.0)
    mean_width = float(np.mean(q_hi_conf[unc_te] - q_lo_conf[unc_te]))
    conformal_audit = {
        "target_coverage_pct": 90.0,
        "empirical_coverage_pct": round(emp_coverage, 2),
        "conformal_q_hat_ms": round(q_hat, 2),
        "mean_interval_width_ms": round(mean_width, 2),
    }

    logger.table(["Ablation Variant", "TTB MAE", "C-Index", "Delta MAE"], abl_rows, alignments=["left", "right", "right", "right"])
    logger.table(["Stress / Blinding Condition", "TTB MAE", "C-Index", "Delta MAE"], stress_rows, alignments=["left", "right", "right", "right"])
    logger.step(
        "ok",
        f"Conformal Audit: Target=90.0% | Empirical Coverage={emp_coverage:.2f}% | Mean Width={mean_width:.2f}ms"
    )

    out = {"ablation": ablation_results, "stress_tests": stress_results, "conformal_audit": conformal_audit}
    (results_dir / "prop17_ablation_stress.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    elapsed = (time.perf_counter() - t0) * 1000.0
    logger.step("ok", "Stage 5 Complete: Ablation, Noise/Blinding & Conformal Audit saved", elapsed_ms=elapsed)
    return out


if __name__ == "__main__":
    run_stage5_ablation_and_stress(Path(__file__).resolve().parent)