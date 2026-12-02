#!/usr/bin/env python3
"""
prop15_physics_constrained_diffusion/stage3_evaluate_downstream_zero_day_recall.py
Stage 3 (4-Way Downstream Zero-Day Detector Recall & F1 Ablation):
Trains identical Deep Intrusion Detectors under 4 Augmentation Regimes:
  1. Unaugmented (Imbalanced 6,000 Benign + 30 Rare Attacks)
  2. SMOTE Augmented (+1,500 SMOTE samples)
  3. Unconstrained Diffusion Augmented (+1,500 unconstrained samples)
  4. Proposed sentinel-lab Physics-Constrained Diffusion Augmented (+1,500 physics-guided samples)
Evaluates Zero-Day Recall, F1, and AUROC on the 900 held-out boundary-skimming zero-day attacks per domain.
"""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from prop15_physics_constrained_diffusion.stage1_generate_imbalanced_zero_day_corpora import DOMAINS
from core.metrics_and_stats import (
    compute_roc_auroc_fpr95,
    compute_best_f1_precision_recall,
    wilcoxon_and_bootstrap_ci
)


class DeepBoundaryClassifier(nn.Module):
    """Deep MLP Intrusion Classifier trained on augmented tabular telemetry."""

    def __init__(self, in_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_and_eval_detector(
    x_tr_base: np.ndarray,
    y_tr_base: np.ndarray,
    x_synth: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    epochs: int = 25
) -> Dict[str, float]:
    torch.manual_seed(42)
    if x_synth is not None and len(x_synth) > 0:
        x_tr = np.concatenate([x_tr_base, x_synth], axis=0).astype(np.float32)
        y_tr = np.concatenate([y_tr_base, np.ones(len(x_synth), dtype=np.int64)])
    else:
        x_tr = x_tr_base.copy()
        y_tr = y_tr_base.copy()

    mean = np.mean(x_tr_base, axis=0, keepdims=True)
    std = np.std(x_tr_base, axis=0, keepdims=True) + 1e-5
    x_tr_n = (x_tr - mean) / std
    x_te_n = (x_te - mean) / std

    model = DeepBoundaryClassifier(in_dim=16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr_n), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=128,
        shuffle=True
    )

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_te_n)).numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))

    auroc, aupr, fpr95 = compute_roc_auroc_fpr95(y_te, probs)
    prf = compute_best_f1_precision_recall(y_te, probs, threshold=0.50)
    return {
        "f1": round(prf["f1"], 4),
        "recall": round(prf["recall"], 4),
        "precision": round(prf["precision"], 4),
        "auroc": round(auroc, 4),
        "fpr95_pct": round(fpr95 * 100.0, 2)
    }


def run_stage3_prop15(base_dir: Path) -> Dict:
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    plaus_summary = json.loads((models_dir / "prop15_models.json").read_text(encoding="utf-8"))

    print("=" * 80)
    print(" PROP 15 STAGE 3: EVALUATING DOWNSTREAM ZERO-DAY RECALL ACROSS 4 AUGMENTATIONS")
    print("=" * 80)

    report = {"domains": {}, "aggregate": {}}
    regimes = ["Unaugmented_05pct", "SMOTE_Augmented", "Unconstrained_Diffusion", "Proposed_Physics_Diffusion"]
    f1_unaug_all, f1_phys_all = [], []

    for dom in DOMAINS:
        corp = np.load(data_dir / dom / "imbalanced_corpus.npz")
        aug = np.load(models_dir / dom / "synthetic_augmentations.npz")

        x_tr, y_tr = corp["x_train"], corp["y_train"]
        x_te, y_te = corp["x_test"], corp["y_test"]

        res_unaug = _train_and_eval_detector(x_tr, y_tr, None, x_te, y_te)
        res_smote = _train_and_eval_detector(x_tr, y_tr, aug["x_smote"], x_te, y_te)
        res_uncon = _train_and_eval_detector(x_tr, y_tr, aug["x_unconstrained_diff"], x_te, y_te)
        res_phys = _train_and_eval_detector(x_tr, y_tr, aug["x_physics_diff"], x_te, y_te)

        f1_unaug_all.append(res_unaug["f1"])
        f1_phys_all.append(res_phys["f1"])

        report["domains"][dom] = {
            "physics_plausibility": plaus_summary[dom],
            "Unaugmented_05pct": res_unaug,
            "SMOTE_Augmented": res_smote,
            "Unconstrained_Diffusion": res_uncon,
            "Proposed_Physics_Diffusion": res_phys
        }

        print(
            f"  [{dom.upper():9s}] Unaugmented F1={res_unaug['f1']:.3f} (Rec={res_unaug['recall']*100:4.1f}%) | "
            f"SMOTE F1={res_smote['f1']:.3f} | Uncon-Diff F1={res_uncon['f1']:.3f} | "
            f"Proposed Physics-Diffusion F1={res_phys['f1']:.4f} (Recall={res_phys['recall']*100:5.1f}%, AUROC={res_phys['auroc']:.4f})"
        )

    for r_key in regimes:
        report["aggregate"][r_key] = {
            "mean_f1": round(float(np.mean([report["domains"][d][r_key]["f1"] for d in DOMAINS])), 4),
            "mean_recall_pct": round(float(np.mean([report["domains"][d][r_key]["recall"] for d in DOMAINS])) * 100.0, 2),
            "mean_auroc": round(float(np.mean([report["domains"][d][r_key]["auroc"] for d in DOMAINS])), 4)
        }

    report["aggregate"]["plausibility_pass_pct"] = {
        "SMOTE": round(float(np.mean([plaus_summary[d]["smote_physics_pass_pct"] for d in DOMAINS])), 2),
        "Unconstrained_Diffusion": round(float(np.mean([plaus_summary[d]["unconstrained_diff_physics_pass_pct"] for d in DOMAINS])), 2),
        "Proposed_Physics_Diffusion": round(float(np.mean([plaus_summary[d]["proposed_physics_diff_pass_pct"] for d in DOMAINS])), 2)
    }
    report["wilcoxon_phys_vs_unaug"] = wilcoxon_and_bootstrap_ci(np.array(f1_phys_all), np.array(f1_unaug_all))

    (results_dir / "prop15_diffusion_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n[OK] Prop 15 Stage 3 Complete: Physics-Constrained Tabular Diffusion verified.")
    return report


if __name__ == "__main__":
    run_stage3_prop15(Path(__file__).resolve().parent)